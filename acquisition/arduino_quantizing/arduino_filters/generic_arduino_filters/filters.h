/*
 * filters.h — Anti-fingerprinting filter API for Arduino UNO R3
 *
 * This build has no wavelet code (it needs ~1120 bytes more SRAM).
 *
 * Non-reversible filters destroy information irreversibly — multiple
 * distinct inputs map to the same output, making it impossible for
 * an adversary to recover the original signal (unlike Gaussian noise,
 * which can be averaged out over time).
 *
 * Filters implemented:
 *   1. PT  — Passthrough (identity / no filtering)
 *   2. GN  — Gaussian noise injection (PCG32 + Box-Muller)
 *   3. QT  — Quantization (round to nearest step)
 *   4. CB  — Clamping/Binning (map to discrete bin centers)
 *   5. DR  — Deterministic Rounding (reduce precision)
 *
 * ATmega328P constraints (2 KB SRAM, 32 KB Flash):
 *   - float only (double == float on AVR)
 *   - No dynamic allocation — all buffers are static
 *   - Without wavelet buffers, ~1346 bytes SRAM free
 *
 * Author:  Skander Helali
 * LLM Assistance Disclosure: Claude Opus 4.6 on Antigravity
 * Date:    April 30, 2026
 * Thesis:  Anti-Fingerprinting Filters for IoT Sensor Data: Implementation, Privacy–Utility Trade-offs, and Adversarial Evaluation
 */

#ifndef FILTERS_H
#define FILTERS_H

#include <stdint.h>

/* PCG32 PRNG state */
typedef struct {
    uint64_t state;
    uint64_t inc;
} PCG32State;

void     pcg32_seed(PCG32State *s, uint32_t seed);
uint32_t pcg32_next(PCG32State *s);
float    pcg32_uniform(PCG32State *s);
float    pcg32_gaussian(PCG32State *s, float *cached, uint8_t *has_cached);

/* Sample-by-sample filters */

/* Passthrough: returns input unchanged */
float filter_passthrough(float input);

/* Gaussian noise: adds N(0, sigma) noise to input */
float filter_gaussian(float input, float sigma, PCG32State *rng);

/* Quantization: rounds input to nearest multiple of step.
 * output = round(input / step) * step
 * NON-REVERSIBLE: fractional information within each quantum is lost. */
float filter_quantize(float input, float step);

/* Clamping/Binning: maps input into one of num_bins discrete bins
 * spanning [bin_min, bin_max], outputs the bin center value.
 * Values outside [bin_min, bin_max] are clamped to edge bins.
 * NON-REVERSIBLE: continuous values collapse to discrete set. */
float filter_clamp_bin(float input, float bin_min, float bin_max, uint8_t num_bins);

/* Deterministic Rounding: reduces precision by rounding.
 * output = round(input * precision) / precision
 * e.g., precision=10 → round to 0.1, precision=1 → round to 1.0
 * NON-REVERSIBLE: sub-precision information is discarded. */
float filter_det_round(float input, float precision);

#endif /* FILTERS_H */
