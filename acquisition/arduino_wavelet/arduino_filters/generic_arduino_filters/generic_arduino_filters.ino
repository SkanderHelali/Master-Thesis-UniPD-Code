/*
 * generic_arduino_filters.ino — Generic I2C Sensor Anti-Fingerprinting Filter
 *
 * Sensor-agnostic version of the anti-fingerprinting filter pipeline.
 * Reads two data channels from up to two I2C sensors (any type),
 * applies a selectable anti-fingerprinting filter, and transmits
 * filtered data over Serial to a Raspberry Pi.
 *
 * Unlike the BMP280-specific version, this sketch uses a configurable
 * I2C driver that works with any sensor by specifying:
 *   - I2C address
 *   - Register addresses and data widths for each channel
 *   - Byte ordering (big/little endian)
 *   - Linear scaling (scale * raw + offset)
 *   - Optional chip-ID verification
 *   - Optional init register writes
 *
 * Configuration:
 *   Edit the SENSOR_1_CONFIG and SENSOR_2_CONFIG sections below to
 *   match your I2C sensor(s).  Several example presets are provided
 *   as comments.
 *
 * Hardware Setup:
 *   - Sensor #1: any I2C device at SENSOR1_ADDR
 *   - Sensor #2: any I2C device at SENSOR2_ADDR (or same type, different addr)
 *   - Both share SDA (A4) and SCL (A5) on Arduino UNO R3
 *   - Serial to Pi: 115200 baud (USB or TX/RX pins)
 *
 * Filters (runtime-selectable from Pi):
 *   PT  — Passthrough (identity / no filtering)
 *   GN  — Gaussian noise injection (sigma=0.5 default)
 *   WD  — Wavelet denoise (db4, 3-level, soft threshold)
 *   WN1 — Wavelet notch d1 (db4, 3-level, zero finest detail only)
 *   WNN — Wavelet notch naive (db4, 3-level, zero ALL detail bands)
 *
 * Serial Protocol:
 *   Arduino -> Pi:
 *     $INIT,S1=OK|FAIL,S2=OK|FAIL\n         (on boot)
 *     $DATA,<sid>,<filt>,<chA>,<chB>,<ms>\n  (each reading)
 *     $ACK,<message>\n                       (command acknowledgement)
 *
 *   Pi -> Arduino:
 *     $CMD,FILTER,<type>\n    type = PT|GN|WD|WN1|WNN
 *     $CMD,SIGMA,<float>\n    gaussian sigma (default 0.5)
 *     $CMD,RATE,<int>\n       sample interval in ms (default 200)
 *
 * Memory Budget (ATmega328P: 2048 bytes SRAM):
 *   Wire + Serial:       ~192 bytes
 *   Core/stack:          ~400 bytes
 *   Sensor configs x2:   ~120 bytes
 *   Wavelet bufs (4x32):  512 bytes
 *   Wavelet coeffs+work: ~608 bytes
 *   Cmd + globals + RNG:  ~42 bytes
 *   -----------------------------
 *   Total:              ~1874 bytes (~174 bytes free for stack)
 *
 * Author:  Skander Helali
 * LLM Assistance Disclosure: Claude Opus 4.6 on Antigravity
 * Date:    April 23, 2026
 * Thesis:  Anti-Fingerprinting Filters for IoT Sensor Data: Implementation, Privacy–Utility Trade-offs, and Adversarial Evaluation
 */

#include <Wire.h>
#include "i2c_sensor.h"
#include "filters.h"

/* Configuration */
#define SERIAL_BAUD     115200
#define DEFAULT_RATE_MS 200     /* ms between sensor reads */
#define DEFAULT_SIGMA   0.5f
#define CMD_BUF_SIZE    42

/* Filter types */
enum FilterType : uint8_t {
    FILT_PASSTHROUGH = 0,
    FILT_GAUSSIAN    = 1,
    FILT_WAV_DENOISE = 2,
    FILT_WAV_NOTCH1  = 3,
    FILT_WAV_NOTCH_N = 4
};

/* SENSOR CONFIGURATION — EDIT THIS SECTION */
/*
 * Configure your I2C sensors here.  Each sensor needs:
 *   - addr:         7-bit I2C address
 *   - id_reg:       chip-ID register (0x00 to skip verification)
 *   - id_expected:  expected chip-ID value
 *   - init_seq:     register/value pairs for initialization
 *   - init_count:   number of init pairs
 *   - ch_a / ch_b:  channel configs {reg, len, big_endian,
 *                   right_shift, is_signed, scale, offset}
 *
 * Example presets (uncomment the one matching your sensor):
 *
 * BMP280 (Temperature + Pressure, raw uncompensated):
 *   .addr = 0x76,
 *   .id_reg = 0xD0, .id_expected = 0x58,
 *   .init_seq = {0xF5, 0x40, 0xF4, 0x6F}, .init_count = 2,
 *   .ch_a = {0xFA, 3, true, 4, false, 0.0001f, 0.0f},  // temp raw
 *   .ch_b = {0xF7, 3, true, 4, false, 0.01f,   0.0f},  // press raw
 *
 * SHT31 (Temperature + Humidity, single-shot):
 *   .addr = 0x44,
 *   .id_reg = 0x00, .id_expected = 0x00,  // no chip-ID check
 *   .init_seq = {}, .init_count = 0,       // clock-stretch mode
 *   .ch_a = {0x24, 2, true, 0, false, 0.00267f, -45.0f}, // T=−45+175*(raw/65535)
 *   .ch_b = {0x26, 2, true, 0, false, 0.00153f,   0.0f}, // RH=100*(raw/65535)
 *
 * MPU6050 (Accel X + Accel Y):
 *   .addr = 0x68,
 *   .id_reg = 0x75, .id_expected = 0x68,
 *   .init_seq = {0x6B, 0x00}, .init_count = 1,  // wake up
 *   .ch_a = {0x3B, 2, true, 0, true, 0.000061f, 0.0f},  // accel_x ±2g
 *   .ch_b = {0x3D, 2, true, 0, true, 0.000061f, 0.0f},  // accel_y ±2g
 *
 * ADS1115 (ADC channel 0 + channel 1):
 *   .addr = 0x48,
 *   .id_reg = 0x00, .id_expected = 0x00,  // no chip-ID
 *   .init_seq = {0x01, 0xC3, 0x01, 0x83}, .init_count = 2,
 *   .ch_a = {0x00, 2, true, 0, true, 0.0001875f, 0.0f}, // ±6.144V
 *   .ch_b = {0x00, 2, true, 0, true, 0.0001875f, 0.0f}, // (mux switch needed)
 */

/* Default: BMP280-style raw configuration */
/* Change these to match your actual sensors.                 */

static const I2C_SensorConfig SENSOR_1_CONFIG = {
    .addr        = 0x76,
    .id_reg      = 0xD0,
    .id_expected = 0x58,
    .init_seq    = {0xF5, 0x40, 0xF4, 0x6F, 0x00, 0x00, 0x00, 0x00,
                    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00},
    .init_count  = 2,
    .ch_a = {
        .reg         = 0xFA,
        .len         = 3,
        .big_endian  = true,
        .right_shift = 4,
        .is_signed   = false,
        .scale       = 0.0001f,
        .offset      = 0.0f
    },
    .ch_b = {
        .reg         = 0xF7,
        .len         = 3,
        .big_endian  = true,
        .right_shift = 4,
        .is_signed   = false,
        .scale       = 0.01f,
        .offset      = 0.0f
    }
};

static const I2C_SensorConfig SENSOR_2_CONFIG = {
    .addr        = 0x77,
    .id_reg      = 0xD0,
    .id_expected = 0x58,
    .init_seq    = {0xF5, 0x40, 0xF4, 0x6F, 0x00, 0x00, 0x00, 0x00,
                    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00},
    .init_count  = 2,
    .ch_a = {
        .reg         = 0xFA,
        .len         = 3,
        .big_endian  = true,
        .right_shift = 4,
        .is_signed   = false,
        .scale       = 0.0001f,
        .offset      = 0.0f
    },
    .ch_b = {
        .reg         = 0xF7,
        .len         = 3,
        .big_endian  = true,
        .right_shift = 4,
        .is_signed   = false,
        .scale       = 0.01f,
        .offset      = 0.0f
    }
};

/* Sensor instances */
I2CSensor sensor1;
I2CSensor sensor2;
bool      s1_ok = false;
bool      s2_ok = false;

/* Runtime state */
FilterType activeFilter = FILT_PASSTHROUGH;
float      gaussSigma   = DEFAULT_SIGMA;
uint16_t   sampleRateMs = DEFAULT_RATE_MS;
uint32_t   lastSampleMs = 0;

/* RNG for Gaussian noise */
PCG32State rng;

/* Wavelet sample buffers (one per channel) */
/* Channels: 0=s1_chA, 1=s1_chB, 2=s2_chA, 3=s2_chB */
WaveletBuffer wavBuf[4];

/* Serial command parsing */
char    cmdBuf[CMD_BUF_SIZE];
uint8_t cmdIdx = 0;

/* Forward declarations */
void processCommand(const char *cmd);
void sampleAndSend(uint8_t sid, I2CSensor &sensor, uint32_t ts);
void sendData(uint8_t sid, const char *filt, float chA, float chB, uint32_t ts);
void sendAck(const char *msg);

/* SETUP */

void setup() {
    Serial.begin(SERIAL_BAUD);
    Wire.begin();

    /* Seed PRNG from analog noise on unconnected pin */
    uint32_t seed = 0;
    for (uint8_t i = 0; i < 4; i++) {
        seed = (seed << 8) | (analogRead(A0) & 0xFF);
        delay(2);
    }
    pcg32_seed(&rng, seed);

    /* Configure and initialize sensors */
    sensor1.configure(&SENSOR_1_CONFIG);
    sensor2.configure(&SENSOR_2_CONFIG);
    s1_ok = sensor1.begin();
    s2_ok = sensor2.begin();

    /* Initialize wavelet buffers */
    for (uint8_t i = 0; i < 4; i++) {
        wavelet_buf_init(&wavBuf[i]);
    }

    /* Report status */
    Serial.print(F("$INIT,S1="));
    Serial.print(s1_ok ? F("OK") : F("FAIL"));
    Serial.print(F(",S2="));
    Serial.println(s2_ok ? F("OK") : F("FAIL"));

    lastSampleMs = millis();
}

/* MAIN LOOP */

void loop() {
    /* Process incoming serial commands */
    while (Serial.available() > 0) {
        char c = (char)Serial.read();
        if (c == '\n' || c == '\r') {
            if (cmdIdx > 0) {
                cmdBuf[cmdIdx] = '\0';
                processCommand(cmdBuf);
                cmdIdx = 0;
            }
        } else if (cmdIdx < CMD_BUF_SIZE - 1) {
            cmdBuf[cmdIdx++] = c;
        }
    }

    /* Sample sensors at configured rate */
    uint32_t now = millis();
    if (now - lastSampleMs < sampleRateMs) return;
    lastSampleMs = now;

    if (s1_ok) sampleAndSend(1, sensor1, now);
    if (s2_ok) sampleAndSend(2, sensor2, now);
}

/* FILTER + TRANSMIT LOGIC */

void sampleAndSend(uint8_t sid, I2CSensor &sensor, uint32_t ts) {
    float rawA, rawB;
    if (!sensor.readSensor(&rawA, &rawB)) return;

    int bufBase = (sid - 1) * 2; /* 0,1 for sensor1; 2,3 for sensor2 */

    switch (activeFilter) {

        case FILT_PASSTHROUGH:
            sendData(sid, "PT", rawA, rawB, ts);
            break;

        case FILT_GAUSSIAN:
            sendData(sid, "GN",
                     filter_gaussian(rawA, gaussSigma, &rng),
                     filter_gaussian(rawB, gaussSigma, &rng),
                     ts);
            break;

        case FILT_WAV_DENOISE:
        case FILT_WAV_NOTCH1:
        case FILT_WAV_NOTCH_N: {
            /* Buffer samples until window is full */
            bool aReady = wavelet_buf_push(&wavBuf[bufBase],     rawA);
            bool bReady = wavelet_buf_push(&wavBuf[bufBase + 1], rawB);

            if (aReady && bReady) {
                const char *label;

                /* In-place filtering: wavedec_static copies input to its
                 * internal working buffer first, so writing output back
                 * into the same wavBuf[].buf is safe. */
                if (activeFilter == FILT_WAV_DENOISE) {
                    filter_wavelet_denoise(wavBuf[bufBase].buf,
                                           wavBuf[bufBase].buf, WAVELET_WINDOW);
                    filter_wavelet_denoise(wavBuf[bufBase + 1].buf,
                                           wavBuf[bufBase + 1].buf, WAVELET_WINDOW);
                    label = "WD";
                } else if (activeFilter == FILT_WAV_NOTCH1) {
                    filter_wavelet_notch_d1(wavBuf[bufBase].buf,
                                            wavBuf[bufBase].buf, WAVELET_WINDOW);
                    filter_wavelet_notch_d1(wavBuf[bufBase + 1].buf,
                                            wavBuf[bufBase + 1].buf, WAVELET_WINDOW);
                    label = "WN1";
                } else {
                    filter_wavelet_notch_naive(wavBuf[bufBase].buf,
                                               wavBuf[bufBase].buf, WAVELET_WINDOW);
                    filter_wavelet_notch_naive(wavBuf[bufBase + 1].buf,
                                               wavBuf[bufBase + 1].buf, WAVELET_WINDOW);
                    label = "WNN";
                }

                /* Emit filtered samples (now stored in-place in wavBuf) */
                for (uint8_t i = 0; i < WAVELET_WINDOW; i++) {
                    sendData(sid, label,
                             wavBuf[bufBase].buf[i],
                             wavBuf[bufBase + 1].buf[i], ts);
                }

                /* Reset buffers for next window */
                wavelet_buf_init(&wavBuf[bufBase]);
                wavelet_buf_init(&wavBuf[bufBase + 1]);
            }
            break;
        }
    }
}

/* Transmit a data line */
void sendData(uint8_t sid, const char *filt, float chA, float chB, uint32_t ts) {
    /* Format: $DATA,<sid>,<filter>,<chA>,<chB>,<millis> */
    Serial.print(F("$DATA,"));
    Serial.print(sid);
    Serial.print(',');
    Serial.print(filt);
    Serial.print(',');
    Serial.print(chA, 4);
    Serial.print(',');
    Serial.print(chB, 4);
    Serial.print(',');
    Serial.println(ts);
}

void sendAck(const char *msg) {
    Serial.print(F("$ACK,"));
    Serial.println(msg);
}

/* COMMAND PROCESSING */
/*
 * Expected formats:
 *   $CMD,FILTER,PT
 *   $CMD,SIGMA,0.5
 *   $CMD,RATE,200
 */

void processCommand(const char *cmd) {
    /* Must start with $CMD, */
    if (strncmp(cmd, "$CMD,", 5) != 0) return;
    const char *payload = cmd + 5;

    if (strncmp(payload, "FILTER,", 7) == 0) {
        const char *ftype = payload + 7;
        if      (strcmp(ftype, "PT")  == 0) { activeFilter = FILT_PASSTHROUGH; }
        else if (strcmp(ftype, "GN")  == 0) { activeFilter = FILT_GAUSSIAN;    }
        else if (strcmp(ftype, "WD")  == 0) { activeFilter = FILT_WAV_DENOISE; }
        else if (strcmp(ftype, "WN1") == 0) { activeFilter = FILT_WAV_NOTCH1;  }
        else if (strcmp(ftype, "WNN") == 0) { activeFilter = FILT_WAV_NOTCH_N; }
        else { sendAck("ERR:UNKNOWN_FILTER"); return; }

        /* Reset wavelet buffers on filter change */
        for (uint8_t i = 0; i < 4; i++) wavelet_buf_init(&wavBuf[i]);

        sendAck(ftype);
    }
    else if (strncmp(payload, "SIGMA,", 6) == 0) {
        float s = atof(payload + 6);
        if (s > 0.0f && s < 100.0f) {
            gaussSigma = s;
            sendAck("SIGMA_SET");
        } else {
            sendAck("ERR:BAD_SIGMA");
        }
    }
    else if (strncmp(payload, "RATE,", 5) == 0) {
        int r = atoi(payload + 5);
        if (r >= 50 && r <= 10000) {
            sampleRateMs = (uint16_t)r;
            sendAck("RATE_SET");
        } else {
            sendAck("ERR:BAD_RATE");
        }
    }
    else {
        sendAck("ERR:UNKNOWN_CMD");
    }
}
