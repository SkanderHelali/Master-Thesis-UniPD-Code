/*
 * i2c_sensor.h — Generic I2C sensor driver for Arduino UNO R3
 *
 * Provides a sensor-agnostic I2C interface that reads two data
 * channels (value_a, value_b) from any I2C device.  The caller
 * configures register addresses, data widths, byte ordering,
 * and scaling factors at construction time.
 *
 * It lets the same filter pipeline be used with any I2C sensor (BMP280, BME680,
 * SHT31, ADS1115, MPU6050, etc.) by simply changing the
 * configuration constants.
 *
 * Design decisions:
 *   - No calibration / compensation logic — that is sensor-specific.
 *     The driver returns raw register values scaled by a linear
 *     factor: output = (raw_integer >> right_shift) * scale + offset.
 *   - If a sensor requires complex compensation (e.g. BMP280), the
 *     user should pre-calibrate externally or extend this class.
 *   - Supports 1–4 byte big-endian or little-endian register reads.
 *   - A simple "probe" check verifies that the device ACKs on I2C;
 *     optionally, a chip-ID register can be checked.
 *
 * Author:  Skander Helali
 * LLM Assistance Disclosure: Claude Opus 4.6 on Antigravity
 * Date:    April 23, 2026
 * Thesis:  Anti-Fingerprinting Filters for IoT Sensor Data: Implementation, Privacy–Utility Trade-offs, and Adversarial Evaluation
 */

#ifndef I2C_SENSOR_H
#define I2C_SENSOR_H

#include <Arduino.h>
#include <Wire.h>

/* Channel data format */
/* Describes how to read one measurement channel from the sensor. */
typedef struct {
    uint8_t  reg;          /* Start register address                       */
    uint8_t  len;          /* Number of bytes to read (1–4)                */
    bool     big_endian;   /* true = MSB first (most sensors), false = LSB */
    uint8_t  right_shift;  /* Right-shift raw value (e.g. 4 for 20-bit)   */
    bool     is_signed;    /* true = interpret raw as signed int           */
    float    scale;        /* output = (raw >> shift) * scale + offset     */
    float    offset;       /* additive offset after scaling                */
} I2C_ChannelConfig;

/* Sensor configuration */
typedef struct {
    uint8_t          addr;            /* 7-bit I2C address                 */

    /* Optional chip-ID verification (set id_reg to 0 to skip) */
    uint8_t          id_reg;          /* Chip-ID register address          */
    uint8_t          id_expected;     /* Expected chip-ID value            */

    /* Optional init sequence: register/value pairs written at begin().
     * Terminated by a {0x00, 0x00} sentinel.  Max 8 entries.             */
    uint8_t          init_seq[16];    /* {reg0, val0, reg1, val1, ...}     */
    uint8_t          init_count;      /* Number of reg/val pairs           */

    /* Channel A and B configurations */
    I2C_ChannelConfig ch_a;           /* First measurement channel         */
    I2C_ChannelConfig ch_b;           /* Second measurement channel        */
} I2C_SensorConfig;

/* Generic I2C sensor class */
class I2CSensor {
public:
    I2CSensor();

    /* Configure the sensor before calling begin(). */
    void configure(const I2C_SensorConfig *cfg);

    /* Initialize: probe device, optionally check chip-ID,
     * write init sequence.  Returns true on success. */
    bool begin();

    /* Read both channels.  Returns true on success. */
    bool readSensor(float *value_a, float *value_b);

    /* Read a single channel.  Returns true on success. */
    bool readChannel(const I2C_ChannelConfig *ch, float *value);

private:
    const I2C_SensorConfig *_cfg;
    bool _configured;

    uint8_t readReg8(uint8_t reg);
    void    writeReg8(uint8_t reg, uint8_t val);
    void    readRegs(uint8_t reg, uint8_t *buf, uint8_t len);
    int32_t assembleRaw(const uint8_t *buf, uint8_t len,
                        bool big_endian, bool is_signed);
};

#endif /* I2C_SENSOR_H */
