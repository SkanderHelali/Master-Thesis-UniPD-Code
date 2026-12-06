/*
 * Local-mean Wiener filter.
 *
 * Matches scipy.signal.wiener exactly by using:
 *   1. correlate(im, ones(mysize), 'same') / mysize for local mean
 *      (correlation with zero-padding, not uniform_filter1d)
 *   2. Same for local mean-square
 *   3. lVar = lMeanSq - lMean^2
 *   4. noise = mean(lVar)  [global noise estimate]
 *   5. out = where(lVar < noise, lMean, lMean + (1 - noise/lVar)*(x - lMean))
 */

#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "../include/filters.h"
#include "utils.h"


/*
 * scipy.signal.correlate(x, ones(K), 'same') with 'full' computation
 * trimmed to 'same' size — uses ZERO-PADDING at boundaries.
 *
 * For a kernel of all-ones of size K, this is a sliding sum.
 * With 'same' mode, the output has the same length as input.
 * The centering is: output[i] = sum of x[i - K//2 .. i + (K-1)//2],
 * but out-of-bounds values are 0.
 */
static void correlate_ones_same(const double *in, double *out, int N, int K) {
    int half = K / 2;
    for (int i = 0; i < N; i++) {
        double sum = 0.0;
        for (int j = 0; j < K; j++) {
            int idx = i + j - half;
            if (idx >= 0 && idx < N) {
                sum += in[idx];
            }
            /* else: zero-pad (implicit: sum += 0) */
        }
        out[i] = sum;
    }
}


int filter_wiener(const Signal *in, SignalOut *out, int mysize) {
    if (!in || !out || !in->data || !out->data) return FILTER_ERR_NULL;
    if (out->length < in->length) return FILTER_ERR_LENGTH;
    if (mysize < 1) return FILTER_ERR_PARAM;

    int N = in->length;
    double lsize = (double)mysize;

    double *lMean   = safe_malloc_doubles(N);
    double *lVar    = safe_malloc_doubles(N);
    double *sq      = safe_malloc_doubles(N);
    double *lMeanSq = safe_malloc_doubles(N);
    if (!lMean || !lVar || !sq || !lMeanSq) {
        free(lMean); free(lVar); free(sq); free(lMeanSq);
        return FILTER_ERR_ALLOC;
    }

    /* Compute squared signal */
    for (int i = 0; i < N; i++) sq[i] = in->data[i] * in->data[i];

    /* Local mean: correlate(im, ones(mysize), 'same') / lsize */
    correlate_ones_same(in->data, lMean, N, mysize);
    for (int i = 0; i < N; i++) lMean[i] /= lsize;

    /* Local mean square: correlate(im**2, ones(mysize), 'same') / lsize */
    correlate_ones_same(sq, lMeanSq, N, mysize);
    for (int i = 0; i < N; i++) lMeanSq[i] /= lsize;

    /* Local variance */
    for (int i = 0; i < N; i++) {
        lVar[i] = lMeanSq[i] - lMean[i] * lMean[i];
    }

    /* Global noise estimate */
    double noise = 0.0;
    for (int i = 0; i < N; i++) noise += lVar[i];
    noise /= (double)N;

    /* Wiener formula:
     * res = (im - lMean) * (1 - noise / lVar) + lMean
     * out = where(lVar < noise, lMean, res)
     */
    for (int i = 0; i < N; i++) {
        if (lVar[i] < noise) {
            out->data[i] = lMean[i];
        } else {
            double res = (in->data[i] - lMean[i]);
            res *= (1.0 - noise / lVar[i]);
            res += lMean[i];
            out->data[i] = res;
        }
    }

    free(lMean);
    free(lVar);
    free(sq);
    free(lMeanSq);
    return FILTER_OK;
}
