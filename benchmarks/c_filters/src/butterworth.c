/*
 * Butterworth IIR filter design and filtfilt.
 *
 * Implements:
 *   - Butterworth coefficient computation via zpk method
 *     (matching scipy.signal.butter exactly)
 *   - Forward-backward IIR filtering (filtfilt) for zero-phase
 *
 * Supports lowpass and highpass, orders 1–8.
 */

#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "../include/filters.h"
#include "utils.h"

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#define MAX_ORDER 8


/* Complex number helpers */

typedef struct { double re, im; } cmplx;

static cmplx cm(double r, double i) { cmplx c = {r, i}; return c; }
static cmplx cmul(cmplx a, cmplx b) { return cm(a.re*b.re-a.im*b.im, a.re*b.im+a.im*b.re); }
static cmplx cdiv(cmplx a, cmplx b) {
    double d = b.re*b.re+b.im*b.im;
    return cm((a.re*b.re+a.im*b.im)/d, (a.im*b.re-a.re*b.im)/d);
}
static cmplx cadd(cmplx a, cmplx b) { return cm(a.re+b.re, a.im+b.im); }
static cmplx csub(cmplx a, cmplx b) { return cm(a.re-b.re, a.im-b.im); }
static cmplx cscl(cmplx a, double s) { return cm(a.re*s, a.im*s); }
static cmplx cneg(cmplx a) { return cm(-a.re, -a.im); }


/* Butterworth filter design (zpk method, matching SciPy) */
/*
 * Reproduces scipy.signal.butter by following the exact same steps:
 *   1. buttap(N) — analog prototype poles
 *   2. lp2lp_zpk(wo=warped) — scale to cutoff
 *   3. [optional] lp2hp_zpk — transform to highpass
 *   4. bilinear_zpk(fs=2) — map analog to digital
 *   5. zpk2ba — convert to transfer function coefficients
 */
static int butterworth_design(int order, double cutoff, int highpass,
                              double *b, double *a) {
    if (order < 1 || order > MAX_ORDER) return FILTER_ERR_PARAM;
    if (cutoff <= 0.0 || cutoff >= 1.0) return FILTER_ERR_PARAM;

    int N = order;
    double fs = 2.0;

    /* Step 1: buttap(N) — prototype poles on unit circle, gain=1 */
    cmplx p_a[MAX_ORDER];  /* analog poles */
    for (int k = 0; k < N; k++) {
        double theta = M_PI * (2.0*(k+1) + N - 1.0) / (2.0 * N);
        p_a[k] = cm(cos(theta), sin(theta));
    }
    /* Prototype has 0 zeros, gain = 1 */

    /* Step 2: Frequency transformation
     * SciPy's iirfilter does:
     *   LP: lp2lp_zpk(z, p, k, wo=warped) then bilinear
     *   HP: lp2hp_zpk(z, p, k, wo=warped) then bilinear
     * NOT lp2lp followed by lp2hp.
     */
    double warped = 2.0 * fs * tan(M_PI * cutoff / fs);
    double k_gain = 1.0;

    cmplx z_a[MAX_ORDER];  /* analog zeros */
    int n_z = 0;

    if (highpass) {
        /* lp2hp_zpk(z_buttap, p_buttap, 1.0, wo=warped):
         *   z_hp = [0]*N  (N zeros at origin)
         *   p_hp = warped / p  (element-wise)
         *   k_hp = k * real(prod(-z_lp) / prod(-p_lp))
         *        = 1.0 * 1.0 / real(prod(-p_buttap))
         *   since z_lp is empty, prod(-z_lp) = 1.0
         */
        n_z = N;
        for (int i = 0; i < N; i++) z_a[i] = cm(0.0, 0.0);

        /* k_hp = k / real(prod(-p_buttap)) */
        cmplx prod_np = cm(1.0, 0.0);
        for (int i = 0; i < N; i++)
            prod_np = cmul(prod_np, cneg(p_a[i]));
        k_gain = k_gain / prod_np.re;

        /* p_hp = warped / p */
        for (int i = 0; i < N; i++) {
            p_a[i] = cdiv(cm(warped, 0.0), p_a[i]);
        }
    } else {
        /* lp2lp_zpk(z_buttap, p_buttap, 1.0, wo=warped):
         *   p_lp = p * warped
         *   k_lp = k * warped^N  (since degree = N - 0 = N)
         */
        for (int i = 0; i < N; i++) {
            p_a[i] = cscl(p_a[i], warped);
            k_gain *= warped;
        }
    }

    /* Step 4: bilinear_zpk(z_a, p_a, k_gain, fs=2)
     *   z_d = (1 + z_a/(2*fs)) / (1 - z_a/(2*fs))
     *   p_d = (1 + p_a/(2*fs)) / (1 - p_a/(2*fs))
     *   Append (N - n_z) zeros at z = -1
     *   k_d = k * real(prod(2*fs - z_a) / prod(2*fs - p_a))
     */
    double fs2 = 2.0 * fs;  /* = 4.0 */
    int degree = N - n_z;

    /* Digital zeros */
    cmplx z_d[MAX_ORDER];
    int n_zd = 0;
    for (int i = 0; i < n_z; i++) {
        cmplx num = cadd(cm(1.0, 0.0), cscl(z_a[i], 1.0/fs2));
        cmplx den = csub(cm(1.0, 0.0), cscl(z_a[i], 1.0/fs2));
        z_d[n_zd++] = cdiv(num, den);
    }
    for (int i = 0; i < degree; i++) {
        z_d[n_zd++] = cm(-1.0, 0.0);
    }

    /* Digital poles */
    cmplx p_d[MAX_ORDER];
    for (int i = 0; i < N; i++) {
        cmplx num = cadd(cm(1.0, 0.0), cscl(p_a[i], 1.0/fs2));
        cmplx den = csub(cm(1.0, 0.0), cscl(p_a[i], 1.0/fs2));
        p_d[i] = cdiv(num, den);
    }

    /* Digital gain */
    cmplx pz = cm(1.0, 0.0), pp = cm(1.0, 0.0);
    for (int i = 0; i < n_z; i++)
        pz = cmul(pz, csub(cm(fs2, 0.0), z_a[i]));
    for (int i = 0; i < N; i++)
        pp = cmul(pp, csub(cm(fs2, 0.0), p_a[i]));
    k_gain *= (cdiv(pz, pp)).re;

    /* Step 5: zpk2ba — build polynomials from roots */
    /* poly(roots) = prod(z - root_k) computed via successive convolution */

    /* a = poly(p_d) */
    double ar[MAX_ORDER+1], ai[MAX_ORDER+1];
    memset(ar, 0, sizeof(ar)); memset(ai, 0, sizeof(ai));
    ar[0] = 1.0;
    int alen = 1;
    for (int k = 0; k < N; k++) {
        double nr[MAX_ORDER+1], ni[MAX_ORDER+1];
        memset(nr, 0, sizeof(nr)); memset(ni, 0, sizeof(ni));
        for (int j = 0; j < alen; j++) {
            nr[j] += ar[j]; ni[j] += ai[j];
            /* -root * prev */
            nr[j+1] -= ar[j]*p_d[k].re - ai[j]*p_d[k].im;
            ni[j+1] -= ar[j]*p_d[k].im + ai[j]*p_d[k].re;
        }
        memcpy(ar, nr, sizeof(ar)); memcpy(ai, ni, sizeof(ai));
        alen++;
    }

    /* b = k_gain * poly(z_d) */
    double br[MAX_ORDER+1], bi[MAX_ORDER+1];
    memset(br, 0, sizeof(br)); memset(bi, 0, sizeof(bi));
    br[0] = 1.0;
    int blen = 1;
    for (int k = 0; k < n_zd; k++) {
        double nr[MAX_ORDER+1], ni[MAX_ORDER+1];
        memset(nr, 0, sizeof(nr)); memset(ni, 0, sizeof(ni));
        for (int j = 0; j < blen; j++) {
            nr[j] += br[j]; ni[j] += bi[j];
            nr[j+1] -= br[j]*z_d[k].re - bi[j]*z_d[k].im;
            ni[j+1] -= br[j]*z_d[k].im + bi[j]*z_d[k].re;
        }
        memcpy(br, nr, sizeof(br)); memcpy(bi, ni, sizeof(bi));
        blen++;
    }

    /* Extract real parts, apply gain to b, normalize a[0]=1 */
    double a0 = ar[0];
    for (int j = 0; j <= N; j++) {
        a[j] = ar[j] / a0;
        b[j] = br[j] * k_gain / a0;
    }

    return FILTER_OK;
}


/* Internal: IIR filter (direct form II transposed) */

static void iir_filter_zi(const double *b, const double *a, int order,
                           const double *x, double *y, int n,
                           const double *zi) {
    int M = order;
    double *state = safe_malloc_doubles(M);
    if (!state) { memcpy(y, x, (size_t)n * sizeof(double)); return; }

    if (zi) {
        memcpy(state, zi, (size_t)M * sizeof(double));
    } else {
        memset(state, 0, (size_t)M * sizeof(double));
    }

    for (int i = 0; i < n; i++) {
        double out = b[0] * x[i] + state[0];
        for (int j = 1; j < M; j++) {
            state[j - 1] = b[j] * x[i] - a[j] * out + state[j];
        }
        if (M > 0) {
            state[M - 1] = b[M] * x[i] - a[M] * out;
        }
        y[i] = out;
    }

    free(state);
}


/* Internal: compute lfilter_zi */
/*
 * Solves (I - A) * zi = B  for Direct Form II Transposed:
 *   A[j][0]   = -a[j+1]
 *   A[j][j+1] = 1  (superdiagonal, j < order-1)
 *   B[j]      = b[j+1] - a[j+1]*b[0]
 */
static void compute_zi(const double *b, const double *a, int order, double *zi) {
    int n = order;
    if (n == 0) return;

    double *M = safe_calloc_doubles(n * n);
    double *rhs = safe_malloc_doubles(n);
    if (!M || !rhs) { free(M); free(rhs); return; }

    for (int i = 0; i < n; i++) {
        M[i * n + i] = 1.0;
        M[i * n + 0] -= (-a[i + 1]);
        if (i + 1 < n) M[i * n + (i + 1)] -= 1.0;
        rhs[i] = b[i + 1] - a[i + 1] * b[0];
    }

    /* Gaussian elimination with partial pivot */
    for (int col = 0; col < n; col++) {
        int mx = col;
        double mv = fabs(M[col * n + col]);
        for (int r = col + 1; r < n; r++) {
            if (fabs(M[r * n + col]) > mv) { mv = fabs(M[r * n + col]); mx = r; }
        }
        if (mx != col) {
            for (int j = 0; j < n; j++) {
                double t = M[col*n+j]; M[col*n+j] = M[mx*n+j]; M[mx*n+j] = t;
            }
            double t = rhs[col]; rhs[col] = rhs[mx]; rhs[mx] = t;
        }
        double p = M[col * n + col];
        if (fabs(p) < 1e-30) continue;
        for (int r = col + 1; r < n; r++) {
            double f = M[r*n+col] / p;
            for (int j = col; j < n; j++) M[r*n+j] -= f * M[col*n+j];
            rhs[r] -= f * rhs[col];
        }
    }
    for (int r = n - 1; r >= 0; r--) {
        double s = rhs[r];
        for (int j = r + 1; j < n; j++) s -= M[r*n+j] * rhs[j];
        rhs[r] = s / M[r*n+r];
    }
    memcpy(zi, rhs, (size_t)n * sizeof(double));
    free(M);
    free(rhs);
}


/* Internal: filtfilt (zero-phase forward-backward) */

static int filtfilt_apply(const double *b, const double *a, int order,
                          const double *x, double *y, int n) {
    /* Padding length: SciPy default is 3 * max(len(a), len(b)) - 1
     * For Butterworth order N: len(a) = len(b) = N+1
     * So padlen = 3 * (N+1) - 1 = 3*N + 2
     */
    int padlen = 3 * (order + 1) - 1;
    if (padlen >= n) padlen = n - 1;
    if (padlen < 0) padlen = 0;

    int plen = n + 2 * padlen;
    double *padded = safe_malloc_doubles(plen);
    double *temp   = safe_malloc_doubles(plen);
    if (!padded || !temp) { free(padded); free(temp); return FILTER_ERR_ALLOC; }

    /* Odd-reflection padding (SciPy padtype='odd') */
    for (int i = 0; i < padlen; i++)
        padded[padlen - 1 - i] = 2.0 * x[0] - x[i + 1];
    memcpy(padded + padlen, x, (size_t)n * sizeof(double));
    for (int i = 0; i < padlen; i++)
        padded[padlen + n + i] = 2.0 * x[n - 1] - x[n - 2 - i];

    /* Compute zi */
    double *zi = safe_malloc_doubles(order);
    if (!zi) { free(padded); free(temp); return FILTER_ERR_ALLOC; }
    compute_zi(b, a, order, zi);

    /* Forward pass */
    double *zi_fwd = safe_malloc_doubles(order);
    if (!zi_fwd) { free(padded); free(temp); free(zi); return FILTER_ERR_ALLOC; }
    for (int i = 0; i < order; i++) zi_fwd[i] = zi[i] * padded[0];
    iir_filter_zi(b, a, order, padded, temp, plen, zi_fwd);

    /* Reverse */
    for (int i = 0; i < plen / 2; i++) {
        double t = temp[i]; temp[i] = temp[plen-1-i]; temp[plen-1-i] = t;
    }

    /* Backward pass */
    double *zi_bwd = safe_malloc_doubles(order);
    if (!zi_bwd) { free(padded); free(temp); free(zi); free(zi_fwd); return FILTER_ERR_ALLOC; }
    for (int i = 0; i < order; i++) zi_bwd[i] = zi[i] * temp[0];
    iir_filter_zi(b, a, order, temp, padded, plen, zi_bwd);

    /* Reverse and extract */
    for (int i = 0; i < plen / 2; i++) {
        double t = padded[i]; padded[i] = padded[plen-1-i]; padded[plen-1-i] = t;
    }
    memcpy(y, padded + padlen, (size_t)n * sizeof(double));

    free(padded); free(temp); free(zi); free(zi_fwd); free(zi_bwd);
    return FILTER_OK;
}


/* Public: Butterworth Lowpass */

int filter_butterworth_lp(const Signal *in, SignalOut *out,
                          double cutoff, int order) {
    if (!in || !out || !in->data || !out->data) return FILTER_ERR_NULL;
    if (out->length < in->length) return FILTER_ERR_LENGTH;
    if (order < 1 || order > MAX_ORDER) return FILTER_ERR_PARAM;
    if (in->length <= 3 * order) return FILTER_ERR_LENGTH;

    double b[MAX_ORDER + 1], a[MAX_ORDER + 1];
    int rc = butterworth_design(order, cutoff, 0, b, a);
    if (rc != FILTER_OK) return rc;

    return filtfilt_apply(b, a, order, in->data, out->data, in->length);
}


/* Public: Butterworth Highpass */

int filter_butterworth_hp(const Signal *in, SignalOut *out,
                          double cutoff, int order) {
    if (!in || !out || !in->data || !out->data) return FILTER_ERR_NULL;
    if (out->length < in->length) return FILTER_ERR_LENGTH;
    if (order < 1 || order > MAX_ORDER) return FILTER_ERR_PARAM;
    if (in->length <= 3 * order) return FILTER_ERR_LENGTH;

    double b[MAX_ORDER + 1], a[MAX_ORDER + 1];
    int rc = butterworth_design(order, cutoff, 1, b, a);
    if (rc != FILTER_OK) return rc;

    return filtfilt_apply(b, a, order, in->data, out->data, in->length);
}
