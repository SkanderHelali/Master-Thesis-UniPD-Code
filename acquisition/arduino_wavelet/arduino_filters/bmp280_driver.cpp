/*
 * bmp280_driver.cpp — BMP280 I2C driver implementation
 *
 * Compensation formulas from Bosch BMP280 datasheet (BST-BMP280-DS001-26).
 * Uses 32-bit integer math for temperature and 64-bit for pressure
 * to maintain accuracy on ATmega328P (8-bit AVR, no FPU).
 *
 * Configuration:
 *   - Oversampling: x4 temp, x4 pressure (good noise/speed balance)
 *   - Mode: Normal (continuous measurement)
 *   - Standby: 125 ms (~8 Hz output rate)
 *   - IIR filter: OFF (we apply our own anti-fingerprint filters)
 */

#include "bmp280_driver.h"

BMP280::BMP280(uint8_t addr) : _addr(addr), _t_fine(0) {
    memset(&_calib, 0, sizeof(_calib));
}

bool BMP280::begin() {
    /* Verify chip ID */
    uint8_t id = readReg8(BMP280_REG_CHIPID);
    if (id != BMP280_CHIPID) {
        return false;
    }

    /* Soft reset */
    writeReg8(BMP280_REG_RESET, BMP280_RESET_CMD);
    delay(10);

    /* Wait for NVM copy to complete */
    uint8_t status;
    do {
        status = readReg8(BMP280_REG_STATUS);
        delay(1);
    } while (status & 0x01);

    /* Read factory calibration data */
    readCalibration();

    /* Config register (0xF5):
     *   t_sb[7:5]    = 010 (125 ms standby)
     *   filter[4:2]  = 000 (IIR filter OFF — we do our own filtering)
     *   spi3w_en[0]  = 0
     *   Value: 0b01000000 = 0x40 */
    writeReg8(BMP280_REG_CONFIG, 0x40);

    /* Control register (0xF4):
     *   osrs_t[7:5]  = 011 (x4 oversampling)
     *   osrs_p[4:2]  = 011 (x4 oversampling)
     *   mode[1:0]    = 11  (normal mode)
     *   Value: 0b01101111 = 0x6F */
    writeReg8(BMP280_REG_CTRL_MEAS, 0x6F);

    delay(50); /* Wait for first measurement */
    return true;
}

void BMP280::readCalibration() {
    uint8_t buf[24];
    readRegs(BMP280_REG_CALIB_START, buf, 24);

    _calib.dig_T1 = ((uint16_t)buf[1]  << 8) | buf[0];
    _calib.dig_T2 = (int16_t)(((uint16_t)buf[3]  << 8) | buf[2]);
    _calib.dig_T3 = (int16_t)(((uint16_t)buf[5]  << 8) | buf[4]);
    _calib.dig_P1 = ((uint16_t)buf[7]  << 8) | buf[6];
    _calib.dig_P2 = (int16_t)(((uint16_t)buf[9]  << 8) | buf[8]);
    _calib.dig_P3 = (int16_t)(((uint16_t)buf[11] << 8) | buf[10]);
    _calib.dig_P4 = (int16_t)(((uint16_t)buf[13] << 8) | buf[12]);
    _calib.dig_P5 = (int16_t)(((uint16_t)buf[15] << 8) | buf[14]);
    _calib.dig_P6 = (int16_t)(((uint16_t)buf[17] << 8) | buf[16]);
    _calib.dig_P7 = (int16_t)(((uint16_t)buf[19] << 8) | buf[18]);
    _calib.dig_P8 = (int16_t)(((uint16_t)buf[21] << 8) | buf[20]);
    _calib.dig_P9 = (int16_t)(((uint16_t)buf[23] << 8) | buf[22]);
}

bool BMP280::readRaw(int32_t *rawTemp, int32_t *rawPress) {
    uint8_t buf[6];
    readRegs(BMP280_REG_PRESS_MSB, buf, 6);

    /* 20-bit unsigned values */
    *rawPress = ((int32_t)buf[0] << 12) | ((int32_t)buf[1] << 4) | (buf[2] >> 4);
    *rawTemp  = ((int32_t)buf[3] << 12) | ((int32_t)buf[4] << 4) | (buf[5] >> 4);

    /* Check for uninitialized readings */
    if (*rawTemp == 0x80000 || *rawPress == 0x80000) {
        return false;
    }
    return true;
}

bool BMP280::readSensor(float *temperature, float *pressure) {
    int32_t rawT, rawP;
    if (!readRaw(&rawT, &rawP)) return false;

    /* Temperature must be computed first (sets _t_fine for pressure) */
    *temperature = compensateTemp(rawT);
    *pressure    = compensatePress(rawP);
    return true;
}

/*
 * Temperature compensation (32-bit integer).
 * From Bosch datasheet §4.2.3, returns temperature in °C.
 */
float BMP280::compensateTemp(int32_t adc_T) {
    int32_t var1 = ((((adc_T >> 3) - ((int32_t)_calib.dig_T1 << 1))) *
                    ((int32_t)_calib.dig_T2)) >> 11;
    int32_t var2 = (((((adc_T >> 4) - ((int32_t)_calib.dig_T1)) *
                      ((adc_T >> 4) - ((int32_t)_calib.dig_T1))) >> 12) *
                    ((int32_t)_calib.dig_T3)) >> 14;

    _t_fine = var1 + var2;

    /* Result in 0.01 °C units */
    int32_t T = (_t_fine * 5 + 128) >> 8;
    return (float)T / 100.0f;
}

/*
 * Pressure compensation (64-bit integer).
 * From Bosch datasheet §4.2.3, returns pressure in Pa.
 */
float BMP280::compensatePress(int32_t adc_P) {
    int64_t var1 = (int64_t)_t_fine - 128000;
    int64_t var2 = var1 * var1 * (int64_t)_calib.dig_P6;
    var2 = var2 + ((var1 * (int64_t)_calib.dig_P5) << 17);
    var2 = var2 + (((int64_t)_calib.dig_P4) << 35);
    var1 = ((var1 * var1 * (int64_t)_calib.dig_P3) >> 8) +
           ((var1 * (int64_t)_calib.dig_P2) << 12);
    var1 = (((((int64_t)1) << 47) + var1) * ((int64_t)_calib.dig_P1)) >> 33;

    if (var1 == 0) return 0.0f; /* Avoid division by zero */

    int64_t p = 1048576 - adc_P;
    p = (((p << 31) - var2) * 3125) / var1;
    var1 = (((int64_t)_calib.dig_P9) * (p >> 13) * (p >> 13)) >> 25;
    var2 = (((int64_t)_calib.dig_P8) * p) >> 19;
    p = ((p + var1 + var2) >> 8) + (((int64_t)_calib.dig_P7) << 4);

    /* Result in Pa (Q24.8 fixed-point, divide by 256) */
    return (float)((uint32_t)p) / 256.0f;
}

/* Low-level I2C helpers */

uint8_t BMP280::readReg8(uint8_t reg) {
    Wire.beginTransmission(_addr);
    Wire.write(reg);
    Wire.endTransmission();
    Wire.requestFrom(_addr, (uint8_t)1);
    return Wire.read();
}

void BMP280::writeReg8(uint8_t reg, uint8_t val) {
    Wire.beginTransmission(_addr);
    Wire.write(reg);
    Wire.write(val);
    Wire.endTransmission();
}

void BMP280::readRegs(uint8_t reg, uint8_t *buf, uint8_t len) {
    Wire.beginTransmission(_addr);
    Wire.write(reg);
    Wire.endTransmission();
    Wire.requestFrom(_addr, len);
    for (uint8_t i = 0; i < len && Wire.available(); i++) {
        buf[i] = Wire.read();
    }
}
