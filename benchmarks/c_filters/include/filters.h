/*
 * Public API for the C filter library.
 *
 * Each filter takes an input signal and writes the result into a
 * caller-allocated output buffer.  All functions return 0 on success
 * or a negative error code on failure.
 *
 * The output buffer must be at least input->length doubles.
 */

#ifndef FILTERS_H
#define FILTERS_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Signal container */
typedef struct {
    const double *data;
    int           length;
} Signal;

typedef struct {
    double *data;
    int     length;
} SignalOut;

/* Error codes */
#define FILTER_OK            0
#define FILTER_ERR_NULL     -1   /* NULL pointer argument       */
#define FILTER_ERR_LENGTH   -2   /* signal too short for filter  */
#define FILTER_ERR_PARAM    -3   /* invalid parameter value      */
#define FILTER_ERR_ALLOC    -4   /* internal allocation failed   */

/* Smoothing */
int filter_moving_average(const Signal *in, SignalOut *out, int window_size);

/* Noise injection */
int filter_gaussian_noise(const Signal *in, SignalOut *out,
                          double sigma, uint64_t seed);

/* Wavelet (db4, lifting scheme) */
int filter_wavelet_denoise(const Signal *in, SignalOut *out, int level);
int filter_wavelet_notch_d1(const Signal *in, SignalOut *out, int level);
int filter_wavelet_notch_naive(const Signal *in, SignalOut *out, int level);

/* IIR (Butterworth) */
int filter_butterworth_lp(const Signal *in, SignalOut *out,
                          double cutoff, int order);
int filter_butterworth_hp(const Signal *in, SignalOut *out,
                          double cutoff, int order);

/* Non-linear */
int filter_median(const Signal *in, SignalOut *out, int kernel_size);

/* Polynomial (Savitzky-Golay) */
int filter_savgol(const Signal *in, SignalOut *out,
                  int window_length, int polyorder);

/* Statistical (Wiener) */
int filter_wiener(const Signal *in, SignalOut *out, int mysize);

/* Quantization */
int filter_quantize(const Signal *in, SignalOut *out, int precision);

/* No-op (identity copy) */
int filter_identity(const Signal *in, SignalOut *out);

#ifdef __cplusplus
}
#endif

#endif /* FILTERS_H */
