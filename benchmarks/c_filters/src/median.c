/*
 * Running median filter.
 *
 * Matches scipy.signal.medfilt, which uses zero-padding at boundaries:
 * out-of-bounds values are 0.0, not clamped or reflected values.
 */

#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "../include/filters.h"
#include "utils.h"


int filter_median(const Signal *in, SignalOut *out, int kernel_size) {
    if (!in || !out || !in->data || !out->data) return FILTER_ERR_NULL;
    if (out->length < in->length) return FILTER_ERR_LENGTH;
    if (kernel_size < 1) return FILTER_ERR_PARAM;

    /* Ensure odd kernel size */
    if (kernel_size % 2 == 0) kernel_size++;

    int N = in->length;
    int half = kernel_size / 2;

    /* Working buffer for the sliding window */
    double *window = safe_malloc_doubles(kernel_size);
    if (!window) return FILTER_ERR_ALLOC;

    for (int i = 0; i < N; i++) {
        /* Fill window with ZERO-PADDING at edges (matching SciPy medfilt) */
        for (int j = 0; j < kernel_size; j++) {
            int idx = i - half + j;
            if (idx < 0 || idx >= N)
                window[j] = 0.0;  /* zero-pad */
            else
                window[j] = in->data[idx];
        }

        /* Sort and take median */
        insertion_sort(window, kernel_size);
        out->data[i] = window[kernel_size / 2];
    }

    free(window);
    return FILTER_OK;
}
