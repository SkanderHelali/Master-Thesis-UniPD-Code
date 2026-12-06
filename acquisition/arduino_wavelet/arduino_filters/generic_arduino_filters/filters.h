/*
 * filters.h — Anti-fingerprinting filter API for Arduino UNO R3
 *
 * Adapted from the Pi benchmark C filter library (benchmarks/c_filters/src/).
 *
 * Parameter matching with Pi benchmark suite:
 *   Pi benchmark                  Arduino (this)
 *   ----------------------------- -----------------------------
 *   Gaussian sigma = 0.5         sigma = 0.5 (default, configurable)
 *   PCG32 seed = 42              PCG32 seed = analog noise
 *   db4 wavelet                  db4 wavelet
 *   Wavelet level = 4            Wavelet level = 3 (SRAM limit)
 *   Signal N = 64–1024           Window N = 32 (SRAM limit)
 *   double (64-bit)              float (32-bit, AVR constraint)
 *
 * ATmega328P constraints (2 KB SRAM, 32 KB Flash):
 *   - float only (double == float on AVR)
 *   - No dynamic allocation — all buffers are static
 *   - 32-sample wavelet window, 3-level decomposition
 *   - db4 coefficients stored in PROGMEM
 *
 * Filters implemented:
 *   1. Passthrough (identity)
 *   2. Gaussian noise injection (PCG32 + Box-Muller)
 *   3. Wavelet denoise (db4, 3-level, soft thresholding)
 *   4. Wavelet notch d1 (db4, 3-level, zero finest detail)
 *   5. Wavelet notch naive (db4, 3-level, zero ALL details)
 */

#ifndef FILTERS_H
#define FILTERS_H

#include <stdint.h>

/* Wavelet parameters (matched to Pi benchmark where possible) */

/* Window size: number of samples buffered before wavelet processing.
 * Pi benchmark uses N=64–1024. We use 32 (max feasible on UNO).
 * Must be >= 2^WAVELET_LEVELS * db4_len for meaningful decomposition. */
#define WAVELET_WINDOW   32

/* Decomposition levels. Pi benchmark uses level=4.
 * With N=32 and db4 (len=8), level 3 is the maximum where all
 * coefficient arrays remain >= filter length:
 *   L1: (32+7)/2 = 19,  L2: (19+7)/2 = 13,  L3: (13+7)/2 = 10
 * Level 4 would give (10+7)/2 = 8, which equals the filter length
 * and relies entirely on boundary extension — not meaningful. */
#define WAVELET_LEVELS   3

/* db4 filter length */
#define DB4_LEN          8

/* Max single-level coefficient length: (32 + 7) / 2 = 19, round up */
#define MAX_COEFF_LEN    20

/* PCG32 PRNG state */
typedef struct {
    uint64_t state;
    uint64_t inc;
} PCG32State;

void     pcg32_seed(PCG32State *s, uint32_t seed);
uint32_t pcg32_next(PCG32State *s);
float    pcg32_uniform(PCG32State *s);
float    pcg32_gaussian(PCG32State *s, float *cached, uint8_t *has_cached);

/* Wavelet circular buffer */
typedef struct {
    float    buf[WAVELET_WINDOW];
    uint8_t  count;
} WaveletBuffer;

void wavelet_buf_init(WaveletBuffer *wb);
bool wavelet_buf_push(WaveletBuffer *wb, float sample);

/* Sample-by-sample filters */
float filter_passthrough(float input);
float filter_gaussian(float input, float sigma, PCG32State *rng);

/* Windowed filters (operate on WAVELET_WINDOW samples) */
void filter_wavelet_denoise(const float *input, float *output, uint8_t len);
void filter_wavelet_notch_d1(const float *input, float *output, uint8_t len);
void filter_wavelet_notch_naive(const float *input, float *output, uint8_t len);

#endif /* FILTERS_H */
