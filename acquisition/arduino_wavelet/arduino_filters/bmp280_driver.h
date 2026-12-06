/*
 * bmp280_driver.h — Minimal BMP280 I2C driver for Arduino UNO R3
 *
 * Supports two BMP280 sensors at different I2C addresses:
 *   - 0x76 (SDO → GND)
 *   - 0x77 (SDO → VCC)
 *
 * Implements Bosch's integer compensation formulas for temperature
 * and pressure. Returns calibrated values as float:
 *   - Temperature in °C  (e.g. 25.32)
 *   - Pressure in Pa     (e.g. 101325.0)
 *
 * Reference: Bosch BMP280 Datasheet BST-BMP280-DS001-26, §4.2
 */

#ifndef BMP280_DRIVER_H
#define BMP280_DRIVER_H

#include <Arduino.h>
#include <Wire.h>

/* BMP280 Register Map */
#define BMP280_REG_CHIPID     0xD0
#define BMP280_REG_RESET      0xE0
#define BMP280_REG_STATUS     0xF3
#define BMP280_REG_CTRL_MEAS  0xF4
#define BMP280_REG_CONFIG     0xF5
#define BMP280_REG_PRESS_MSB  0xF7
#define BMP280_REG_TEMP_MSB   0xFA
#define BMP280_REG_CALIB_START 0x88

#define BMP280_CHIPID         0x58
#define BMP280_RESET_CMD      0xB6

/* Calibration data structure */
/* 26 bytes: T1..T3 (6 bytes), P1..P9 (18 bytes) = 24 bytes total */
typedef struct {
    uint16_t dig_T1;
    int16_t  dig_T2;
    int16_t  dig_T3;
    uint16_t dig_P1;
    int16_t  dig_P2;
    int16_t  dig_P3;
    int16_t  dig_P4;
    int16_t  dig_P5;
    int16_t  dig_P6;
    int16_t  dig_P7;
    int16_t  dig_P8;
    int16_t  dig_P9;
} BMP280_Calib;

/* BMP280 Driver Class */
class BMP280 {
public:
    BMP280(uint8_t addr);

    /* Initialize sensor: reads chip ID, loads calibration, sets config.
     * Returns true on success. */
    bool begin();

    /* Read compensated temperature (°C) and pressure (Pa).
     * Returns true on success. */
    bool readSensor(float *temperature, float *pressure);

    /* Get raw ADC readings (20-bit) for diagnostics */
    bool readRaw(int32_t *rawTemp, int32_t *rawPress);

private:
    uint8_t      _addr;
    BMP280_Calib _calib;
    int32_t      _t_fine; /* Shared between temp and pressure compensation */

    void    readCalibration();
    float   compensateTemp(int32_t adc_T);
    float   compensatePress(int32_t adc_P);
    uint8_t readReg8(uint8_t reg);
    void    writeReg8(uint8_t reg, uint8_t val);
    void    readRegs(uint8_t reg, uint8_t *buf, uint8_t len);
};

#endif /* BMP280_DRIVER_H */
