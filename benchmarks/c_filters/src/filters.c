/*
 * Simple filters: moving average, gaussian noise,
 * quantization, identity (no-op).
 */

#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "../include/filters.h"
#include "utils.h"


/* Identity (no-op) */

int filter_identity(const Signal *in, SignalOut *out) {
    if (!in || !out || !in->data || !out->data) return FILTER_ERR_NULL;
    if (out->length < in->length) return FILTER_ERR_LENGTH;
    memcpy(out->data, in->data, (size_t)in->length * sizeof(double));
    return FILTER_OK;
}


/* Moving Average */
/*
 * Centered moving average with min_periods=1 behaviour
 * (matches pandas rolling(center=True, min_periods=1).mean()).
 *
 * Uses a cumulative-sum approach for O(N) complexity.
 */

int filter_moving_average(const Signal *in, SignalOut *out, int window_size) {
    if (!in || !out || !in->data || !out->data) return FILTER_ERR_NULL;
    if (out->length < in->length) return FILTER_ERR_LENGTH;
    if (window_size < 1) return FILTER_ERR_PARAM;

    int N = in->length;
    int half = window_size / 2;

    /* Build prefix sum */
    double *prefix = safe_malloc_doubles(N + 1);
    if (!prefix) return FILTER_ERR_ALLOC;

    prefix[0] = 0.0;
    for (int i = 0; i < N; i++) {
        prefix[i + 1] = prefix[i] + in->data[i];
    }

    /* Compute centered average with min_periods=1 */
    for (int i = 0; i < N; i++) {
        /* pandas rolling(center=True) centering:
         *   left_offset  = W // 2
         *   right_offset = (W - 1) // 2
         * For W=5:  lo = i-2, hi = i+2 (symmetric)
         * For W=10: lo = i-5, hi = i+4
         */
        int lo = i - window_size / 2;
        int hi = i + (window_size - 1) / 2;

        /* Clamp to valid range (min_periods=1) */
        if (lo < 0) lo = 0;
        if (hi >= N) hi = N - 1;

        int count = hi - lo + 1;
        out->data[i] = (prefix[hi + 1] - prefix[lo]) / (double)count;
    }

    free(prefix);
    return FILTER_OK;
}


/* Gaussian Noise */

int filter_gaussian_noise(const Signal *in, SignalOut *out,
                          double sigma, uint64_t seed) {
    if (!in || !out || !in->data || !out->data) return FILTER_ERR_NULL;
    if (out->length < in->length) return FILTER_ERR_LENGTH;

    pcg32_state rng;
    pcg32_seed(&rng, seed);

    double cached = 0.0;
    int has_cached = 0;

    for (int i = 0; i < in->length; i++) {
        double noise = pcg32_gaussian(&rng, &cached, &has_cached) * sigma;
        out->data[i] = in->data[i] + noise;
    }

    return FILTER_OK;
}


/* Quantization */

int filter_quantize(const Signal *in, SignalOut *out, int precision) {
    if (!in || !out || !in->data || !out->data) return FILTER_ERR_NULL;
    if (out->length < in->length) return FILTER_ERR_LENGTH;
    if (precision < 0) return FILTER_ERR_PARAM;

    double scale = 1.0;
    for (int i = 0; i < precision; i++) scale *= 10.0;

    for (int i = 0; i < in->length; i++) {
        out->data[i] = round(in->data[i] * scale) / scale;
    }

    return FILTER_OK;
}
