/*
 * filters.cpp — Anti-fingerprinting filter implementations for Arduino UNO R3
 *
 * Non-reversible filters: Quantization, Clamping/Binning, Deterministic
 * Rounding, plus the PCG32 PRNG and Gaussian noise injection. The
 * non-reversible filters are 2-5 lines each and use negligible SRAM.
 */

#include <Arduino.h>
#include <math.h>
#include "filters.h"

/* PCG32 PRNG */

void pcg32_seed(PCG32State *s, uint32_t seed) {
    s->state = 0;
    s->inc   = ((uint64_t)seed << 1u) | 1u;
    pcg32_next(s);
    s->state += seed;
    pcg32_next(s);
}

uint32_t pcg32_next(PCG32State *s) {
    uint64_t old = s->state;
    s->state = old * 6364136223846793005ULL + s->inc;
    uint32_t xorshifted = (uint32_t)(((old >> 18u) ^ old) >> 27u);
    uint32_t rot = (uint32_t)(old >> 59u);
    return (xorshifted >> rot) | (xorshifted << ((-rot) & 31));
}

float pcg32_uniform(PCG32State *s) {
    return (float)pcg32_next(s) / 4294967296.0f;
}

float pcg32_gaussian(PCG32State *s, float *cached, uint8_t *has_cached) {
    if (*has_cached) {
        *has_cached = 0;
        return *cached;
    }
    float u1, u2;
    do { u1 = pcg32_uniform(s); } while (u1 == 0.0f);
    u2 = pcg32_uniform(s);

    float r     = sqrtf(-2.0f * logf(u1));
    float theta = 2.0f * (float)M_PI * u2;

    *cached     = r * sinf(theta);
    *has_cached = 1;
    return r * cosf(theta);
}


/* Sample-by-sample filters */

float filter_passthrough(float input) {
    return input;
}

/*
 * Gaussian noise injection.
 * The Box-Muller cache is per-channel (4 channels × 5 bytes = 20 bytes).
 */
static float gauss_cached[4] = {0};
static uint8_t gauss_has[4]  = {0};

float filter_gaussian(float input, float sigma, PCG32State *rng) {
    static uint8_t ch = 0;
    float noise = pcg32_gaussian(rng, &gauss_cached[ch], &gauss_has[ch]) * sigma;
    ch = (ch + 1) & 0x03; /* cycle 0→1→2→3→0 */
    return input + noise;
}


/* Non-reversible filters */

/*
 * Quantization (QT):
 *   Rounds the input to the nearest multiple of `step`.
 *   Example: step=0.1 → 25.37 becomes 25.4
 *            step=10  → 101193 becomes 101190
 *
 *   Non-reversible because any value in [25.35, 25.45) maps to 25.4;
 *   the adversary cannot know the original value within the quantum.
 */
float filter_quantize(float input, float step) {
    if (step <= 0.0f) return input;  /* guard: step must be positive */
    return roundf(input / step) * step;
}

/*
 * Clamping / Value Binning (CB):
 *   Maps the input into one of `num_bins` discrete bins spanning
 *   [bin_min, bin_max].  Returns the center value of the matching bin.
 *   Values outside the range are clamped to the nearest edge bin.
 *
 *   Example: bin_min=20, bin_max=30, num_bins=10
 *            → bin_width=1.0, input=25.37 → bin 5 → output=25.5
 *
 *   Non-reversible: many-to-one mapping within each bin.
 */
float filter_clamp_bin(float input, float bin_min, float bin_max, uint8_t num_bins) {
    if (num_bins == 0 || bin_max <= bin_min) return input;

    float bin_width = (bin_max - bin_min) / (float)num_bins;

    /* Clamp input to [bin_min, bin_max) */
    float clamped = input;
    if (clamped < bin_min) clamped = bin_min;
    if (clamped >= bin_max) clamped = bin_max - 0.001f;

    /* Compute bin index */
    int bin_idx = (int)((clamped - bin_min) / bin_width);
    if (bin_idx < 0) bin_idx = 0;
    if (bin_idx >= (int)num_bins) bin_idx = num_bins - 1;

    /* Return bin center */
    return bin_min + ((float)bin_idx + 0.5f) * bin_width;
}

/*
 * Deterministic Rounding (DR):
 *   Reduces precision by rounding to a specified number of decimal
 *   places (expressed as a precision multiplier).
 *
 *   precision=10   → round to 0.1   (25.374 → 25.4)
 *   precision=1    → round to 1.0   (25.374 → 25.0)
 *   precision=100  → round to 0.01  (25.374 → 25.37)
 *   precision=0.1  → round to 10    (101193 → 101190)
 *
 *   Non-reversible: sub-precision information is irretrievably lost.
 */
float filter_det_round(float input, float precision) {
    if (precision <= 0.0f) return input;
    return roundf(input * precision) / precision;
}
