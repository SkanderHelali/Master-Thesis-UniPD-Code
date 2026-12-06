/*
 * generic_arduino_filters.ino — BMP280 Anti-Fingerprinting Filter
 *
 * Non-reversible filter build: Quantization (QT), Clamping/Binning (CB) and
 * Deterministic Rounding (DR) are information-destructive. There are no
 * wavelet filters, which saves ~1120 bytes SRAM. The serial protocol sends
 * both filtered and raw values so the Pi can compute utility loss (MSE/MAE)
 * in real time.
 *
 * Gaussian noise is zero-mean and can be averaged out by
 * an adversary. Non-reversible filters destroy information permanently —
 * multiple inputs map to the same output, making reversal impossible.
 *
 * Hardware Setup:
 *   - BMP280 #1: I2C addr 0x76 (SDO → GND)
 *   - BMP280 #2: I2C addr 0x77 (SDO → VCC)
 *   - Both share SDA (A4) and SCL (A5) on Arduino UNO R3
 *   - Serial to Pi: 115200 baud (USB or TX/RX pins)
 *
 * Filters (runtime-selectable from Pi):
 *   PT  — Passthrough (identity / no filtering)
 *   GN  — Gaussian noise injection (sigma configurable)
 *   QT  — Quantization (round to step multiples)
 *   CB  — Clamping/Binning (map to discrete bins)
 *   DR  — Deterministic Rounding (reduce precision)
 *
 * Serial Protocol:
 *   Arduino -> Pi:
 *     $INIT,S1=OK|FAIL,S2=OK|FAIL\n           (on boot)
 *     $DATA,<sid>,<filt>,<temp>,<press>,<rawT>,<rawP>,<ms>\n  (each reading)
 *     $ACK,<message>\n                         (command acknowledgement)
 *
 *   Pi -> Arduino:
 *     $CMD,FILTER,<type>\n    type = PT|GN|QT|CB|DR
 *     $CMD,SIGMA,<float>\n    Gaussian sigma (default 0.5)
 *     $CMD,QSTEP_T,<float>\n  Quantization step for temperature (default 0.01)
 *     $CMD,QSTEP_P,<float>\n  Quantization step for pressure (default 1.0)
 *     $CMD,QSTEP,<float>\n    Set BOTH qstep_t and qstep_p (convenience)
 *     $CMD,BINS,<int>\n       Number of bins for CB (default 50)
 *     $CMD,PREC_T,<float>\n   Rounding precision for temp (default 100)
 *     $CMD,PREC_P,<float>\n   Rounding precision for pressure (default 1)
 *     $CMD,PREC,<float>\n     Set BOTH prec_t and prec_p (convenience)
 *     $CMD,RATE,<int>\n       Sample interval in ms (default 200)
 *
 * Memory Budget (ATmega328P: 2048 bytes SRAM):
 *   Wire + Serial:       ~192 bytes
 *   Core/stack:          ~400 bytes
 *   BMP280 calib x2:     ~56 bytes
 *   PCG32 + Gaussian:    ~40 bytes
 *   Filter params:       ~20 bytes
 *   Cmd + globals:       ~50 bytes
 *   -----------------------------
 *   Total:              ~758 bytes (~1290 bytes free!)
 *
 * Author:  Skander Helali
 * LLM Assistance Disclosure: Claude Opus 4.6 on Antigravity
 * Date:    April 30, 2026
 * Thesis:  Anti-Fingerprinting Filters for IoT Sensor Data: Implementation, Privacy–Utility Trade-offs, and Adversarial Evaluation
 */

#include <Wire.h>
#include "bmp280_driver.h"
#include "filters.h"

/* Configuration */
#define SERIAL_BAUD     115200
#define DEFAULT_RATE_MS 200     /* ms between sensor reads */
#define DEFAULT_SIGMA   0.5f
/* Per-channel filter defaults — temp and pressure are on different scales!
 * Temperature: ~25°C,   natural noise σ ≈ 0.01°C
 * Pressure:    ~101kPa, natural noise σ ≈ 2 Pa
 * Each filter's step must be calibrated to its channel's scale. */
#define DEFAULT_QSTEP_T 0.01f   /* quantization step for temperature (°C) */
#define DEFAULT_QSTEP_P 1.0f    /* quantization step for pressure (Pa) */
#define DEFAULT_BINS    50      /* number of bins for CB (shared, dimensionless) */
#define DEFAULT_PREC_T  100.0f  /* rounding precision for temp (→ 0.01°C) */
#define DEFAULT_PREC_P  1.0f    /* rounding precision for pressure (→ 1 Pa) */
#define CMD_BUF_SIZE    42

/* Filter types */
enum FilterType : uint8_t {
    FILT_PASSTHROUGH = 0,
    FILT_GAUSSIAN    = 1,
    FILT_QUANTIZE    = 2,
    FILT_CLAMP_BIN   = 3,
    FILT_DET_ROUND   = 4
};

/* Sensor instances (BMP280 with Bosch compensation) */
BMP280 sensor1(0x76);
BMP280 sensor2(0x77);
bool   s1_ok = false;
bool   s2_ok = false;

/* Runtime state */
FilterType activeFilter = FILT_PASSTHROUGH;
float      gaussSigma   = DEFAULT_SIGMA;
float      quantStepT   = DEFAULT_QSTEP_T;  /* per-channel quantization */
float      quantStepP   = DEFAULT_QSTEP_P;
uint8_t    numBins      = DEFAULT_BINS;
float      roundPrecT   = DEFAULT_PREC_T;   /* per-channel rounding */
float      roundPrecP   = DEFAULT_PREC_P;
uint16_t   sampleRateMs = DEFAULT_RATE_MS;
uint32_t   lastSampleMs = 0;

/* Clamping bins: default ranges for BMP280 typical values */
float      binMinA      = 0.0f;
float      binMaxA      = 50.0f;     /* temperature °C range */
float      binMinB      = 90000.0f;
float      binMaxB      = 110000.0f; /* pressure Pa range */

/* RNG for Gaussian noise */
PCG32State rng;

/* Serial command parsing */
char    cmdBuf[CMD_BUF_SIZE];
uint8_t cmdIdx = 0;

/* Forward declarations */
void processCommand(const char *cmd);
void sampleAndSend(uint8_t sid, BMP280 &sensor, uint32_t ts);
void sendData(uint8_t sid, const char *filt, float chA, float chB,
              float rawA, float rawB, uint32_t ts);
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

    /* Initialize BMP280 sensors (reads calibration + sets config) */
    s1_ok = sensor1.begin();
    s2_ok = sensor2.begin();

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

    float filtT = rawT;
    float filtP = rawP;

    switch (activeFilter) {

        case FILT_PASSTHROUGH:
            /* filtT/filtP already == rawT/rawP */
            sendData(sid, "PT", filtT, filtP, rawT, rawP, ts);
            break;

        case FILT_GAUSSIAN:
            filtT = filter_gaussian(rawT, gaussSigma, &rng);
            filtP = filter_gaussian(rawP, gaussSigma, &rng);
            sendData(sid, "GN", filtT, filtP, rawT, rawP, ts);
            break;

        case FILT_QUANTIZE:
            filtT = filter_quantize(rawT, quantStepT);
            filtP = filter_quantize(rawP, quantStepP);
            sendData(sid, "QT", filtT, filtP, rawT, rawP, ts);
            break;

        case FILT_CLAMP_BIN:
            filtT = filter_clamp_bin(rawT, binMinA, binMaxA, numBins);
            filtP = filter_clamp_bin(rawP, binMinB, binMaxB, numBins);
            sendData(sid, "CB", filtT, filtP, rawT, rawP, ts);
            break;

        case FILT_DET_ROUND:
            filtT = filter_det_round(rawT, roundPrecT);
            filtP = filter_det_round(rawP, roundPrecP);
            sendData(sid, "DR", filtT, filtP, rawT, rawP, ts);
            break;
    }
}

/* Transmit a data line (with raw values for utility loss calc) */
void sendData(uint8_t sid, const char *filt, float chA, float chB,
              float rawA, float rawB, uint32_t ts) {
    /* Format: $DATA,<sid>,<filter>,<temp>,<press>,<rawT>,<rawP>,<millis> */
    Serial.print(F("$DATA,"));
    Serial.print(sid);
    Serial.print(',');
    Serial.print(filt);
    Serial.print(',');
    Serial.print(chA, 4);
    Serial.print(',');
    Serial.print(chB, 2);
    Serial.print(',');
    Serial.print(rawA, 4);
    Serial.print(',');
    Serial.print(rawB, 2);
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
 *   $CMD,FILTER,PT       — switch filter
 *   $CMD,SIGMA,0.5       — Gaussian sigma
 *   $CMD,QSTEP_T,0.01    — quantization step for temperature
 *   $CMD,QSTEP_P,1.0     — quantization step for pressure
 *   $CMD,QSTEP,0.1       — set BOTH qstep_t and qstep_p (convenience)
 *   $CMD,BINS,50          — number of bins for CB
 *   $CMD,PREC_T,100       — rounding precision for temperature
 *   $CMD,PREC_P,1         — rounding precision for pressure
 *   $CMD,PREC,10          — set BOTH prec_t and prec_p (convenience)
 *   $CMD,RATE,200         — sample interval (ms)
 *   $CMD,BMIN_A,20.0      — bin min for channel A (temp)
 *   $CMD,BMAX_A,30.0      — bin max for channel A (temp)
 *   $CMD,BMIN_B,90000     — bin min for channel B (pressure)
 *   $CMD,BMAX_B,110000    — bin max for channel B (pressure)
 */

void processCommand(const char *cmd) {
    /* Must start with $CMD, */
    if (strncmp(cmd, "$CMD,", 5) != 0) return;
    const char *payload = cmd + 5;

    if (strncmp(payload, "FILTER,", 7) == 0) {
        const char *ftype = payload + 7;
        if      (strcmp(ftype, "PT")  == 0) { activeFilter = FILT_PASSTHROUGH; }
        else if (strcmp(ftype, "GN")  == 0) { activeFilter = FILT_GAUSSIAN;    }
        else if (strcmp(ftype, "QT")  == 0) { activeFilter = FILT_QUANTIZE;    }
        else if (strcmp(ftype, "CB")  == 0) { activeFilter = FILT_CLAMP_BIN;   }
        else if (strcmp(ftype, "DR")  == 0) { activeFilter = FILT_DET_ROUND;   }
        else { sendAck("ERR:UNKNOWN_FILTER"); return; }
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
    else if (strncmp(payload, "QSTEP_T,", 8) == 0) {
        float s = atof(payload + 8);
        if (s > 0.0f && s < 10000.0f) {
            quantStepT = s;
            sendAck("QSTEP_T_SET");
        } else { sendAck("ERR:BAD_QSTEP"); }
    }
    else if (strncmp(payload, "QSTEP_P,", 8) == 0) {
        float s = atof(payload + 8);
        if (s > 0.0f && s < 10000.0f) {
            quantStepP = s;
            sendAck("QSTEP_P_SET");
        } else { sendAck("ERR:BAD_QSTEP"); }
    }
    else if (strncmp(payload, "QSTEP,", 6) == 0) {
        float s = atof(payload + 6);
        if (s > 0.0f && s < 10000.0f) {
            quantStepT = s; quantStepP = s;
            sendAck("QSTEP_BOTH_SET");
        } else { sendAck("ERR:BAD_QSTEP"); }
    }
    else if (strncmp(payload, "BINS,", 5) == 0) {
        int b = atoi(payload + 5);
        if (b >= 2 && b <= 255) {
            numBins = (uint8_t)b;
            sendAck("BINS_SET");
        } else { sendAck("ERR:BAD_BINS"); }
    }
    else if (strncmp(payload, "PREC_T,", 7) == 0) {
        float p = atof(payload + 7);
        if (p > 0.0f && p < 100000.0f) {
            roundPrecT = p;
            sendAck("PREC_T_SET");
        } else { sendAck("ERR:BAD_PREC"); }
    }
    else if (strncmp(payload, "PREC_P,", 7) == 0) {
        float p = atof(payload + 7);
        if (p > 0.0f && p < 100000.0f) {
            roundPrecP = p;
            sendAck("PREC_P_SET");
        } else { sendAck("ERR:BAD_PREC"); }
    }
    else if (strncmp(payload, "PREC,", 5) == 0) {
        float p = atof(payload + 5);
        if (p > 0.0f && p < 100000.0f) {
            roundPrecT = p; roundPrecP = p;
            sendAck("PREC_BOTH_SET");
        } else { sendAck("ERR:BAD_PREC"); }
    }
    else if (strncmp(payload, "BMIN_A,", 7) == 0) {
        binMinA = atof(payload + 7);
        sendAck("BMIN_A_SET");
    }
    else if (strncmp(payload, "BMAX_A,", 7) == 0) {
        binMaxA = atof(payload + 7);
        sendAck("BMAX_A_SET");
    }
    else if (strncmp(payload, "BMIN_B,", 7) == 0) {
        binMinB = atof(payload + 7);
        sendAck("BMIN_B_SET");
    }
    else if (strncmp(payload, "BMAX_B,", 7) == 0) {
        binMaxB = atof(payload + 7);
        sendAck("BMAX_B_SET");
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
