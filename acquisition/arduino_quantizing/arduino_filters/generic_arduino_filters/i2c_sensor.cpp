/*
 * i2c_sensor.cpp — Generic I2C sensor driver implementation
 *
 * Implements a sensor-agnostic I2C driver that:
 *   1. Probes the I2C address to confirm device presence
 *   2. Optionally verifies a chip-ID register
 *   3. Writes a user-supplied init register sequence
 *   4. Reads 1–4 byte values from configurable registers
 *   5. Applies linear scaling: output = (raw >> shift) * scale + offset
 *
 * No sensor-specific compensation (Bosch formulas, polynomial
 * correction, etc.) is performed.  For sensors that require such
 * processing, either:
 *   a) Pre-calibrate the scale/offset to approximate the output, or
 *   b) Subclass / extend this driver with sensor-specific math.
 *
 * The raw-to-float path is intentionally simple to keep code size
 * minimal on the ATmega328P and to remain sensor-agnostic.
 */

#include "i2c_sensor.h"

I2CSensor::I2CSensor() : _cfg(nullptr), _configured(false) {}

void I2CSensor::configure(const I2C_SensorConfig *cfg) {
    _cfg = cfg;
    _configured = true;
}

bool I2CSensor::begin() {
    if (!_configured || !_cfg) return false;

    /* Probe: check if device ACKs at configured address */
    Wire.beginTransmission(_cfg->addr);
    uint8_t err = Wire.endTransmission();
    if (err != 0) {
        /* Device did not acknowledge */
        return false;
    }

    /* Optional chip-ID verification */
    if (_cfg->id_reg != 0x00) {
        uint8_t id = readReg8(_cfg->id_reg);
        if (id != _cfg->id_expected) {
            return false;
        }
    }

    /* Write init sequence */
    for (uint8_t i = 0; i < _cfg->init_count; i++) {
        uint8_t reg = _cfg->init_seq[i * 2];
        uint8_t val = _cfg->init_seq[i * 2 + 1];
        writeReg8(reg, val);
        delay(2); /* Brief settle time between writes */
    }

    /* Allow sensor to stabilize after configuration */
    if (_cfg->init_count > 0) {
        delay(50);
    }

    return true;
}

bool I2CSensor::readChannel(const I2C_ChannelConfig *ch, float *value) {
    if (ch->len == 0 || ch->len > 4) return false;

    uint8_t buf[4] = {0};
    readRegs(ch->reg, buf, ch->len);

    /* Assemble raw integer from bytes */
    int32_t raw = assembleRaw(buf, ch->len, ch->big_endian, ch->is_signed);

    /* Apply right shift (e.g. for 20-bit values stored in 3 bytes) */
    raw >>= ch->right_shift;

    /* Linear scaling */
    *value = (float)raw * ch->scale + ch->offset;

    return true;
}

bool I2CSensor::readSensor(float *value_a, float *value_b) {
    bool ok_a = readChannel(&_cfg->ch_a, value_a);
    bool ok_b = readChannel(&_cfg->ch_b, value_b);
    return ok_a && ok_b;
}

/* Raw byte assembly */
int32_t I2CSensor::assembleRaw(const uint8_t *buf, uint8_t len,
                                bool big_endian, bool is_signed) {
    uint32_t raw = 0;

    if (big_endian) {
        /* MSB first (most sensors: BMP280, SHT31, MPU6050, ...) */
        for (uint8_t i = 0; i < len; i++) {
            raw = (raw << 8) | buf[i];
        }
    } else {
        /* LSB first (some sensors, e.g. LIS3DH, some ADCs) */
        for (int8_t i = len - 1; i >= 0; i--) {
            raw = (raw << 8) | buf[i];
        }
    }

    /* Sign-extend if needed */
    if (is_signed) {
        uint8_t total_bits = len * 8;
        if (total_bits < 32 && (raw & ((uint32_t)1 << (total_bits - 1)))) {
            /* Set all upper bits to 1 for negative value */
            raw |= ~(((uint32_t)1 << total_bits) - 1);
        }
    }

    return (int32_t)raw;
}

/* Low-level I2C helpers */

uint8_t I2CSensor::readReg8(uint8_t reg) {
    Wire.beginTransmission(_cfg->addr);
    Wire.write(reg);
    Wire.endTransmission();
    Wire.requestFrom(_cfg->addr, (uint8_t)1);
    return Wire.read();
}

void I2CSensor::writeReg8(uint8_t reg, uint8_t val) {
    Wire.beginTransmission(_cfg->addr);
    Wire.write(reg);
    Wire.write(val);
    Wire.endTransmission();
}

void I2CSensor::readRegs(uint8_t reg, uint8_t *buf, uint8_t len) {
    Wire.beginTransmission(_cfg->addr);
    Wire.write(reg);
    Wire.endTransmission();
    Wire.requestFrom(_cfg->addr, len);
    for (uint8_t i = 0; i < len && Wire.available(); i++) {
        buf[i] = Wire.read();
    }
}
