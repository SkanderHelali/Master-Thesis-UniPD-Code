/*
 * arduino_filters.ino — Sensor Anti-Fingerprinting Filter for Arduino UNO R3
 *
 * Reads temperature and pressure from two BMP280 sensors via I2C,
 * applies a selectable anti-fingerprinting filter, and transmits
 * filtered data over Serial to a Raspberry Pi.
 *
 * Hardware Setup: 
 *   - BMP280 #1: I2C addr 0x76 (SDO → GND)
 *   - BMP280 #2: I2C addr 0x77 (SDO → VCC)
 *   - Both share SDA (A4) and SCL (A5) on Arduino UNO R3
 *   - Serial to Pi: 115200 baud (USB or TX/RX pins)
 *
 * Filters (runtime-selectable from Pi):
 *   PT  — Passthrough (identity / no filtering)
 *   GN  — Gaussian noise injection (σ=0.5 default, matches Pi benchmark)
 *   WD  — Wavelet denoise (db4, 3-level, soft threshold)
 *   WN1 — Wavelet notch d1 (db4, 3-level, zero finest detail only)
 *   WNN — Wavelet notch naive (db4, 3-level, zero ALL detail bands)
 *
 * Serial Protocol:
 *   Arduino → Pi:
 *     $INIT,S1=OK|FAIL,S2=OK|FAIL\n         (on boot)
 *     $DATA,<sid>,<filt>,<temp>,<press>,<ms>\n (each reading)
 *     $ACK,<message>\n                         (command acknowledgement)
 *
 *   Pi → Arduino:
 *     $CMD,FILTER,<type>\n    type = PT|GN|WD|WN1|WNN
 *     $CMD,SIGMA,<float>\n    gaussian sigma (default 0.5)
 *     $CMD,RATE,<int>\n        sample interval in ms (default 200)
 *
 * Memory Budget (ATmega328P: 2048 bytes SRAM):
 *   Wire + Serial:       ~192 bytes
 *   Core/stack:          ~400 bytes
 *   BMP280 calib ×2:      ~56 bytes
 *   Wavelet bufs (4×32):  512 bytes  (also used as in-place output)
 *   Wavelet coeffs+work: ~608 bytes
 *   Cmd + globals + RNG:  ~42 bytes
 *   -----------------------------
 *   Total:              ~1810 bytes (~238 bytes free for stack)
 *
 * Author:  Skander Helali
 * LLM Assistance Disclosure: Claude Opus 4.6 on Antigravity
 * Date:    April 16, 2026
 * Thesis:  Anti-Fingerprinting Filters for IoT Sensor Data: Implementation, Privacy–Utility Trade-offs, and Adversarial Evaluation
 */

#include <Wire.h>
#include "bmp280_driver.h"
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

/* Filter labels are inlined at each sendData() call site to
 * avoid storing an unused string pointer array in SRAM. */

/* Sensor instances */
BMP280 sensor1(0x76);
BMP280 sensor2(0x77);
bool   s1_ok = false;
bool   s2_ok = false;

/* Runtime state */
FilterType activeFilter = FILT_PASSTHROUGH;
float      gaussSigma   = DEFAULT_SIGMA;
uint16_t   sampleRateMs = DEFAULT_RATE_MS;
uint32_t   lastSampleMs = 0;

/* RNG for Gaussian noise */
PCG32State rng;

/* Wavelet sample buffers (one per channel) */
/* Channels: 0=s1_temp, 1=s1_press, 2=s2_temp, 3=s2_press */
WaveletBuffer wavBuf[4];

/* Serial command parsing */
char    cmdBuf[CMD_BUF_SIZE];
uint8_t cmdIdx = 0;

/* Forward declarations */
void processCommand(const char *cmd);
void sampleAndSend(uint8_t sid, BMP280 &sensor, uint32_t ts);
void sendData(uint8_t sid, const char *filt, float temp, float press, uint32_t ts);
void sendAck(const char *msg);

/* Setup */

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

    /* Initialize BMP280 sensors */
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

/* Main loop */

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

/* Filter and transmit logic */

void sampleAndSend(uint8_t sid, BMP280 &sensor, uint32_t ts) {
    float rawT, rawP;
    if (!sensor.readSensor(&rawT, &rawP)) return;

    int bufBase = (sid - 1) * 2; /* 0,1 for sensor1; 2,3 for sensor2 */

    switch (activeFilter) {

        case FILT_PASSTHROUGH:
            sendData(sid, "PT", rawT, rawP, ts);
            break;

        case FILT_GAUSSIAN:
            sendData(sid, "GN",
                     filter_gaussian(rawT,  gaussSigma, &rng),
                     filter_gaussian(rawP, gaussSigma, &rng),
                     ts);
            break;

        case FILT_WAV_DENOISE:
        case FILT_WAV_NOTCH1:
        case FILT_WAV_NOTCH_N: {
            /* Buffer samples until window is full */
            bool tReady = wavelet_buf_push(&wavBuf[bufBase],     rawT);
            bool pReady = wavelet_buf_push(&wavBuf[bufBase + 1], rawP);

            if (tReady && pReady) {
                const char *label;

                /* In-place filtering: wavedec_static copies input to its
                 * internal working buffer first, so writing output back
                 * into the same wavBuf[].buf is safe. This avoids
                 * allocating separate 256-byte output buffers. */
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
void sendData(uint8_t sid, const char *filt, float temp, float press, uint32_t ts) {
    /* Format: $DATA,<sid>,<filter>,<temp>,<press>,<millis> */
    Serial.print(F("$DATA,"));
    Serial.print(sid);
    Serial.print(',');
    Serial.print(filt);
    Serial.print(',');
    Serial.print(temp, 3);
    Serial.print(',');
    Serial.print(press, 2);
    Serial.print(',');
    Serial.println(ts);
}

void sendAck(const char *msg) {
    Serial.print(F("$ACK,"));
    Serial.println(msg);
}

/* Command processing */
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
