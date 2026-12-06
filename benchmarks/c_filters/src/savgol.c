/*
 * Savitzky-Golay filter.
 *
 * Computes SavGol convolution coefficients by solving the
 * Vandermonde least-squares system, then applies them as an
 * FIR convolution.
 *
 * Edge handling: implements SciPy's default 'interp' mode,
 * which fits a polynomial directly at the edges rather than
 * using padding.
 */

#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "../include/filters.h"
#include "utils.h"


/* Internal: Solve Ax = b by Gaussian elimination */
static int gauss_solve(double *A, double *b, int n) {
    for (int col = 0; col < n; col++) {
        int max_row = col;
        double max_val = fabs(A[col * n + col]);
        for (int row = col + 1; row < n; row++) {
            double val = fabs(A[row * n + col]);
            if (val > max_val) {
                max_val = val;
                max_row = row;
            }
        }
        if (max_val < 1e-15) return -1;

        if (max_row != col) {
            for (int j = 0; j < n; j++) {
                double t = A[col * n + j];
                A[col * n + j] = A[max_row * n + j];
                A[max_row * n + j] = t;
            }
            double t = b[col]; b[col] = b[max_row]; b[max_row] = t;
        }

        double pivot = A[col * n + col];
        for (int row = col + 1; row < n; row++) {
            double factor = A[row * n + col] / pivot;
            for (int j = col; j < n; j++) {
                A[row * n + j] -= factor * A[col * n + j];
            }
            b[row] -= factor * b[col];
        }
    }

    for (int row = n - 1; row >= 0; row--) {
        double sum = b[row];
        for (int j = row + 1; j < n; j++) {
            sum -= A[row * n + j] * b[j];
        }
        b[row] = sum / A[row * n + row];
    }
    return 0;
}


/* Internal: Compute SavGol convolution coefficients */
static int compute_savgol_coeffs(int window_length, int polyorder, double *coeffs) {
    int m = window_length;
    int p = polyorder;
    int half = m / 2;
    int np1 = p + 1;

    /* Build J^T J (np1 × np1) */
    double *JtJ = safe_calloc_doubles(np1 * np1);
    if (!JtJ) return -1;

    for (int i = 0; i < np1; i++) {
        for (int j = 0; j < np1; j++) {
            double sum = 0.0;
            for (int k = 0; k < m; k++) {
                double x = (double)(k - half);
                sum += pow(x, i) * pow(x, j);
            }
            JtJ[i * np1 + j] = sum;
        }
    }

    /* Solve (J^T J) v = e_0 where e_0 = [1,0,...,0] */
    double *rhs = safe_calloc_doubles(np1);
    if (!rhs) { free(JtJ); return -1; }
    rhs[0] = 1.0;

    if (gauss_solve(JtJ, rhs, np1) != 0) {
        free(JtJ); free(rhs);
        return -1;
    }

    /* coeffs[k] = sum_i v[i] * x_k^i */
    for (int k = 0; k < m; k++) {
        double x = (double)(k - half);
        double c = 0.0;
        double xp = 1.0;
        for (int i = 0; i < np1; i++) {
            c += rhs[i] * xp;
            xp *= x;
        }
        coeffs[k] = c;
    }

    free(JtJ);
    free(rhs);
    return 0;
}


/* Internal: Fit polynomial at a given position (for interp mode) */
/*
 * SciPy's 'interp' mode: at edges where the full window doesn't fit,
 * fit a polynomial of order `polyorder` to the available data within
 * the full window range (using the first/last `window_length` points),
 * and evaluate it at the desired position.
 */
static double savgol_polyfit_eval(const double *data, int data_len,
                                   int window_length, int polyorder,
                                   int eval_pos) {
    int np1 = polyorder + 1;
    int half = window_length / 2;

    /* Determine the window of data to fit */
    int start, end;
    if (eval_pos < half) {
        /* Left edge: use first window_length points */
        start = 0;
        end = window_length - 1;
        if (end >= data_len) end = data_len - 1;
    } else if (eval_pos >= data_len - half) {
        /* Right edge: use last window_length points */
        end = data_len - 1;
        start = data_len - window_length;
        if (start < 0) start = 0;
    } else {
        /* Interior: not expected to be called, handled for safety */
        start = eval_pos - half;
        end = eval_pos + half;
    }

    int n_points = end - start + 1;
    if (n_points < np1) {
        /* Not enough points for the polynomial — just return the value */
        return data[eval_pos];
    }

    /* Build and solve least-squares: V^T V c = V^T y
     * where V is the Vandermonde matrix with x_k = k - eval_pos
     * (centered at eval_pos for numerical stability)
     */
    double *VtV = safe_calloc_doubles(np1 * np1);
    double *Vty = safe_calloc_doubles(np1);
    if (!VtV || !Vty) { free(VtV); free(Vty); return data[eval_pos]; }

    for (int k = start; k <= end; k++) {
        double x = (double)(k - eval_pos);
        double xp_i = 1.0;
        for (int i = 0; i < np1; i++) {
            double xp_j = 1.0;
            for (int j = 0; j < np1; j++) {
                VtV[i * np1 + j] += xp_i * xp_j;
                xp_j *= x;
            }
            Vty[i] += xp_i * data[k];
            xp_i *= x;
        }
    }

    if (gauss_solve(VtV, Vty, np1) != 0) {
        free(VtV); free(Vty);
        return data[eval_pos];
    }

    /* Evaluate polynomial at x=0 (since we centered at eval_pos) */
    double result = Vty[0];  /* c[0] + c[1]*0 + c[2]*0^2 + ... = c[0] */

    free(VtV);
    free(Vty);
    return result;
}


/* Public: Savitzky-Golay Filter */

int filter_savgol(const Signal *in, SignalOut *out,
                  int window_length, int polyorder) {
    if (!in || !out || !in->data || !out->data) return FILTER_ERR_NULL;
    if (out->length < in->length) return FILTER_ERR_LENGTH;

    /* Ensure odd window length */
    if (window_length % 2 == 0) window_length++;
    if (window_length < 1) return FILTER_ERR_PARAM;
    if (polyorder >= window_length) return FILTER_ERR_PARAM;
    if (in->length < window_length) {
        memcpy(out->data, in->data, (size_t)in->length * sizeof(double));
        return FILTER_OK;
    }

    int N = in->length;
    int half = window_length / 2;

    /* Compute convolution coefficients for interior points */
    double *coeffs = safe_malloc_doubles(window_length);
    if (!coeffs) return FILTER_ERR_ALLOC;

    if (compute_savgol_coeffs(window_length, polyorder, coeffs) != 0) {
        free(coeffs);
        return FILTER_ERR_ALLOC;
    }

    /* Interior: apply as FIR convolution */
    for (int i = half; i < N - half; i++) {
        double sum = 0.0;
        for (int j = 0; j < window_length; j++) {
            sum += coeffs[j] * in->data[i - half + j];
        }
        out->data[i] = sum;
    }

    /* Edges: use 'interp' mode — fit polynomial locally */
    for (int i = 0; i < half; i++) {
        out->data[i] = savgol_polyfit_eval(in->data, N, window_length,
                                            polyorder, i);
    }
    for (int i = N - half; i < N; i++) {
        out->data[i] = savgol_polyfit_eval(in->data, N, window_length,
                                            polyorder, i);
    }

    free(coeffs);
    return FILTER_OK;
}
