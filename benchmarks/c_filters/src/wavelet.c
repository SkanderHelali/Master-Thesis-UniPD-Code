/*
 * DWT / IDWT using the Daubechies-4 (db4) wavelet.
 *
 * Uses symmetric (half-point) boundary extension to match
 * PyWavelets' default mode ('symmetric', mode=1).
 *
 * With symmetric extension, for a signal of length N and filter
 * length L, each level produces:
 *   output_length = floor((N + L - 1) / 2)
 * which matches PyWavelets' coefficients lengths.
 */

#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "../include/filters.h"
#include "utils.h"


/* db4 filter coefficients (matching PyWavelets exactly) */
#define DB4_LEN 8

static const double db4_lo[DB4_LEN] = {
    -0.010597401785069032,
     0.0328830116668852,
     0.030841381835560764,
    -0.18703481171909309,
    -0.027983769416859854,
     0.6308807679298589,
     0.7148465705529157,
     0.2303778133088965,
};

static const double db4_hi[DB4_LEN] = {
    -0.2303778133088965,
     0.7148465705529157,
    -0.6308807679298589,
    -0.027983769416859854,
     0.18703481171909309,
     0.030841381835560764,
    -0.0328830116668852,
    -0.010597401785069032,
};

/* Reconstruction filters = time-reversed analysis filters */
static const double db4_lo_r[DB4_LEN] = {
     0.2303778133088965,
     0.7148465705529157,
     0.6308807679298589,
    -0.027983769416859854,
    -0.18703481171909309,
     0.030841381835560764,
     0.0328830116668852,
    -0.010597401785069032,
};

static const double db4_hi_r[DB4_LEN] = {
    -0.010597401785069032,
    -0.0328830116668852,
     0.030841381835560764,
     0.18703481171909309,
    -0.027983769416859854,
    -0.6308807679298589,
     0.7148465705529157,
    -0.2303778133088965,
};


/* Symmetric boundary extension (half-point) */
/*
 * PyWavelets 'symmetric' mode = half-point symmetric:
 *   ... x[2], x[1], x[0] | x[0], x[1], x[2], ..., x[n-1] | x[n-1], x[n-2], ...
 *
 * So: x[-1] = x[0], x[-2] = x[1], x[n] = x[n-1], x[n+1] = x[n-2]
 */
static inline double sym_extend(const double *x, int n, int i) {
    /* Half-point symmetric: reflect includes the edge point */
    while (i < 0 || i >= n) {
        if (i < 0) {
            i = -1 - i;  /* x[-1]=x[0], x[-2]=x[1], etc. */
        }
        if (i >= n) {
            i = 2 * n - 1 - i;  /* x[n]=x[n-1], x[n+1]=x[n-2], etc. */
        }
    }
    return x[i];
}


/* Single-level DWT decomposition (symmetric mode) */
/*
 * Convolve with filter and downsample by 2.
 * Symmetric extension: output length = floor((N + L - 1) / 2)
 * This matches PyWavelets 'symmetric' mode.
 */
static int dwt_symmetric(const double *signal, int n,
                          const double *lo_filt, const double *hi_filt, int filt_len,
                          double *cA, int *cA_len,
                          double *cD, int *cD_len) {
    /* Output length matching PyWavelets symmetric mode */
    int out_len = (n + filt_len - 1) / 2;
    *cA_len = out_len;
    *cD_len = out_len;

    for (int i = 0; i < out_len; i++) {
        double sum_lo = 0.0;
        double sum_hi = 0.0;
        /* Downsampling by 2: output[i] corresponds to input position 2*i */
        for (int j = 0; j < filt_len; j++) {
            int idx = 2 * i - j + filt_len - 1;
            /* Adjust for convolution offset */
            idx = 2 * i + 1 - j;
            double val = sym_extend(signal, n, idx);
            sum_lo += val * lo_filt[j];
            sum_hi += val * hi_filt[j];
        }
        cA[i] = sum_lo;
        cD[i] = sum_hi;
    }
    return 0;
}


/* Single-level IDWT reconstruction (symmetric mode) */
/*
 * Upsample by 2 and convolve with reconstruction filters.
 * target_len is the desired output length.
 */
static int idwt_symmetric(const double *cA, int nA,
                           const double *cD, int nD,
                           int target_len,
                           const double *lo_r, const double *hi_r, int filt_len,
                           double *out) {
    /* Zero output */
    memset(out, 0, (size_t)target_len * sizeof(double));

    /* Upsample each coefficient array by 2, then convolve with reconstruction filter */
    /* upsampled_A[2*k] = cA[k], upsampled_A[2*k+1] = 0 */
    /* output[n] = sum_k lo_r[k] * upsampled_A[n-k] + hi_r[k] * upsampled_D[n-k] */

    for (int n = 0; n < target_len; n++) {
        double sum = 0.0;
        for (int k = 0; k < filt_len; k++) {
            int up_idx = n - k + filt_len - 2;
            /* Only non-zero when up_idx is even */
            if (up_idx >= 0 && up_idx % 2 == 0) {
                int coeff_idx = up_idx / 2;
                /* Symmetric extension of coefficient arrays */
                if (coeff_idx >= 0 && coeff_idx < nA)
                    sum += lo_r[k] * cA[coeff_idx];
                if (coeff_idx >= 0 && coeff_idx < nD)
                    sum += hi_r[k] * cD[coeff_idx];
            }
        }
        out[n] = sum;
    }
    return 0;
}


/* Multi-level decomposition structure */
typedef struct {
    double **coeffs;
    int    *lengths;
    int     n_arrays;
    int     orig_len;
    int    *level_lens;  /* signal length at each level input */
} WaveletDecomp;


static WaveletDecomp *wavedec(const double *signal, int n, int level) {
    WaveletDecomp *wd = (WaveletDecomp *)malloc(sizeof(WaveletDecomp));
    if (!wd) return NULL;

    wd->n_arrays = level + 1;
    wd->orig_len = n;
    wd->coeffs = (double **)calloc((size_t)(level + 1), sizeof(double *));
    wd->lengths = (int *)calloc((size_t)(level + 1), sizeof(int));
    wd->level_lens = (int *)calloc((size_t)(level + 1), sizeof(int));
    if (!wd->coeffs || !wd->lengths || !wd->level_lens) {
        free(wd->coeffs); free(wd->lengths); free(wd->level_lens);
        free(wd);
        return NULL;
    }

    /* Working buffer */
    double *current = safe_malloc_doubles(n);
    if (!current) { free(wd->coeffs); free(wd->lengths); free(wd->level_lens); free(wd); return NULL; }
    memcpy(current, signal, (size_t)n * sizeof(double));
    int current_len = n;

    for (int lev = 0; lev < level; lev++) {
        wd->level_lens[lev] = current_len;

        int out_len = (current_len + DB4_LEN - 1) / 2;
        double *cA = safe_malloc_doubles(out_len + 1);
        double *cD = safe_malloc_doubles(out_len + 1);
        if (!cA || !cD) {
            free(cA); free(cD); free(current);
            for (int i = 0; i < level + 1; i++) free(wd->coeffs[i]);
            free(wd->coeffs); free(wd->lengths); free(wd->level_lens); free(wd);
            return NULL;
        }

        int cA_len, cD_len;
        dwt_symmetric(current, current_len, db4_lo, db4_hi, DB4_LEN,
                       cA, &cA_len, cD, &cD_len);

        /* Store detail: index 0=approx, 1=deepest detail, ... level=finest detail */
        int detail_idx = level - lev;
        wd->coeffs[detail_idx] = cD;
        wd->lengths[detail_idx] = cD_len;

        free(current);
        current = cA;
        current_len = cA_len;
    }

    wd->level_lens[level] = current_len;
    wd->coeffs[0] = current;
    wd->lengths[0] = current_len;

    return wd;
}


static int waverec(WaveletDecomp *wd, double *output, int max_len) {
    int level = wd->n_arrays - 1;

    int current_len = wd->lengths[0];
    double *current = safe_malloc_doubles(wd->orig_len + DB4_LEN * 2);
    if (!current) return FILTER_ERR_ALLOC;
    memcpy(current, wd->coeffs[0], (size_t)current_len * sizeof(double));

    for (int lev = level - 1; lev >= 0; lev--) {
        int detail_idx = level - lev;
        int target_len = wd->level_lens[lev];

        double *reconstructed = safe_malloc_doubles(target_len + DB4_LEN * 2);
        if (!reconstructed) { free(current); return FILTER_ERR_ALLOC; }

        idwt_symmetric(current, current_len,
                        wd->coeffs[detail_idx], wd->lengths[detail_idx],
                        target_len, db4_lo_r, db4_hi_r, DB4_LEN,
                        reconstructed);

        free(current);
        current = reconstructed;
        current_len = target_len;
    }

    int out_len = (current_len < max_len) ? current_len : max_len;
    memcpy(output, current, (size_t)out_len * sizeof(double));

    free(current);
    return FILTER_OK;
}


static void wavedec_free(WaveletDecomp *wd) {
    if (!wd) return;
    for (int i = 0; i < wd->n_arrays; i++) free(wd->coeffs[i]);
    free(wd->coeffs);
    free(wd->lengths);
    free(wd->level_lens);
    free(wd);
}


/* Public: Wavelet Denoise (soft thresholding) */

int filter_wavelet_denoise(const Signal *in, SignalOut *out, int level) {
    if (!in || !out || !in->data || !out->data) return FILTER_ERR_NULL;
    if (out->length < in->length) return FILTER_ERR_LENGTH;
    if (level < 1) return FILTER_ERR_PARAM;

    WaveletDecomp *wd = wavedec(in->data, in->length, level);
    if (!wd) return FILTER_ERR_ALLOC;

    /* Estimate noise sigma from finest detail coefficients */
    int finest_idx = wd->n_arrays - 1;
    int n_finest = wd->lengths[finest_idx];

    double *abs_finest = safe_malloc_doubles(n_finest);
    if (!abs_finest) { wavedec_free(wd); return FILTER_ERR_ALLOC; }

    for (int i = 0; i < n_finest; i++)
        abs_finest[i] = fabs(wd->coeffs[finest_idx][i]);

    double med = quickselect_median(abs_finest, n_finest);
    free(abs_finest);

    double sigma_est = med / 0.6745;
    double threshold = sigma_est * sqrt(2.0 * log((double)in->length));

    /* Soft-threshold all detail coefficients (indices 1..n_arrays-1) */
    for (int i = 1; i < wd->n_arrays; i++) {
        for (int j = 0; j < wd->lengths[i]; j++) {
            double c = wd->coeffs[i][j];
            if (c > threshold)
                wd->coeffs[i][j] = c - threshold;
            else if (c < -threshold)
                wd->coeffs[i][j] = c + threshold;
            else
                wd->coeffs[i][j] = 0.0;
        }
    }

    int rc = waverec(wd, out->data, in->length);
    wavedec_free(wd);
    return rc;
}


/* Public: Wavelet Notch d1 (zero finest detail only) */

int filter_wavelet_notch_d1(const Signal *in, SignalOut *out, int level) {
    if (!in || !out || !in->data || !out->data) return FILTER_ERR_NULL;
    if (out->length < in->length) return FILTER_ERR_LENGTH;
    if (level < 1) return FILTER_ERR_PARAM;

    WaveletDecomp *wd = wavedec(in->data, in->length, level);
    if (!wd) return FILTER_ERR_ALLOC;

    int finest_idx = wd->n_arrays - 1;
    memset(wd->coeffs[finest_idx], 0,
           (size_t)wd->lengths[finest_idx] * sizeof(double));

    int rc = waverec(wd, out->data, in->length);
    wavedec_free(wd);
    return rc;
}


/* Public: Wavelet Notch Naive (zero ALL details) */

int filter_wavelet_notch_naive(const Signal *in, SignalOut *out, int level) {
    if (!in || !out || !in->data || !out->data) return FILTER_ERR_NULL;
    if (out->length < in->length) return FILTER_ERR_LENGTH;
    if (level < 1) return FILTER_ERR_PARAM;

    WaveletDecomp *wd = wavedec(in->data, in->length, level);
    if (!wd) return FILTER_ERR_ALLOC;

    for (int i = 1; i < wd->n_arrays; i++) {
        memset(wd->coeffs[i], 0,
               (size_t)wd->lengths[i] * sizeof(double));
    }

    int rc = waverec(wd, out->data, in->length);
    wavedec_free(wd);
    return rc;
}
