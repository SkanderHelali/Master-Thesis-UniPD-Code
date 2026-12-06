/*
 * filters.cpp — Anti-fingerprinting filter implementations for Arduino UNO R3
 *
 * Ported from the Pi benchmark C filter library (benchmarks/c_filters/src/).
 *
 * Key adaptations for ATmega328P:
 *   - All dynamic allocation replaced with static buffers
 *   - double → float (identical on AVR)
 *   - Multi-level DWT/IDWT (3-level) with static coefficient storage
 *   - db4 coefficients in PROGMEM (saves 128 bytes SRAM)
 *
 * Wavelet decomposition structure (N=32, db4, 3 levels):
 *   Level 0 input: 32 samples
 *   Level 1: cA=19, cD=19   (stored in wav_coeffs[3])
 *   Level 2: cA=13, cD=13   (stored in wav_coeffs[2])
 *   Level 3: cA=10, cD=10   (stored in wav_coeffs[1], approx in wav_coeffs[0])
 *
 *   Ordering: wav_coeffs[0] = final approx (cA3)
 *             wav_coeffs[1] = coarsest detail (cD3)
 *             wav_coeffs[2] = mid detail (cD2)
 *             wav_coeffs[3] = finest detail (cD1)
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


/* Wavelet Buffer */

void wavelet_buf_init(WaveletBuffer *wb) {
    wb->count = 0;
    /* No need to zero buf — count tracks valid entries */
}

bool wavelet_buf_push(WaveletBuffer *wb, float sample) {
    wb->buf[wb->count++] = sample;
    return (wb->count >= WAVELET_WINDOW);
}


/* Sample-by-Sample Filters */

float filter_passthrough(float input) {
    return input;
}

/*
 * Gaussian noise injection.
 * The Box-Muller cache is per-channel (4 channels × 5 bytes = 20 bytes).
 * Pi benchmark creates a fresh RNG per batch with seed=42; here we use
 * a persistent RNG seeded from analog noise, which is fine for
 * anti-fingerprinting (noise just needs to be Gaussian, not reproducible).
 */
static float gauss_cached[4] = {0};
static uint8_t gauss_has[4]  = {0};

float filter_gaussian(float input, float sigma, PCG32State *rng) {
    /* Use channel 0 by default for sample-by-sample calls.
     * The .ino calls this sequentially: s1_temp, s1_press, s2_temp, s2_press.
     * Each pair consumes one Box-Muller pair, which is correct. */
    static uint8_t ch = 0;
    float noise = pcg32_gaussian(rng, &gauss_cached[ch], &gauss_has[ch]) * sigma;
    ch = (ch + 1) & 0x03; /* cycle 0→1→2→3→0 */
    return input + noise;
}


/* db4 Wavelet Coefficients (PROGMEM) */

static const float db4_lo[DB4_LEN] PROGMEM = {
    -0.01059740f,  0.03288301f,  0.03084138f, -0.18703481f,
    -0.02798377f,  0.63088077f,  0.71484657f,  0.23037781f
};
static const float db4_hi[DB4_LEN] PROGMEM = {
    -0.23037781f,  0.71484657f, -0.63088077f, -0.02798377f,
     0.18703481f,  0.03084138f, -0.03288301f, -0.01059740f
};
static const float db4_lo_r[DB4_LEN] PROGMEM = {
     0.23037781f,  0.71484657f,  0.63088077f, -0.02798377f,
    -0.18703481f,  0.03084138f,  0.03288301f, -0.01059740f
};
static const float db4_hi_r[DB4_LEN] PROGMEM = {
    -0.01059740f, -0.03288301f,  0.03084138f,  0.18703481f,
    -0.02798377f, -0.63088077f,  0.71484657f, -0.23037781f
};


/* Symmetric boundary extension (half-point, matches PyWavelets) */
static inline float sym_extend(const float *x, int n, int i) {
    while (i < 0 || i >= n) {
        if (i < 0)   i = -1 - i;
        if (i >= n)  i = 2 * n - 1 - i;
    }
    return x[i];
}


/* Static Wavelet Working Buffers */
/*
 * Multi-level decomposition storage.
 * Ordering matches benchmarks/c_filters/src/wavelet.c:
 *   wav_coeffs[0]            = final approximation (cA at deepest level)
 *   wav_coeffs[1]            = deepest detail      (cD at deepest level)
 *   wav_coeffs[WAVELET_LEVELS] = finest detail      (cD at level 1)
 *
 * For N=32, db4, 3 levels:
 *   wav_coeffs[0]: cA3, length 10
 *   wav_coeffs[1]: cD3, length 10
 *   wav_coeffs[2]: cD2, length 13
 *   wav_coeffs[3]: cD1, length 19
 *
 * SRAM cost: (4 × 20 × 4) + (36 × 4) + (36 × 4) = 320 + 288 = 608 bytes
 */
static float wav_coeffs[WAVELET_LEVELS + 1][MAX_COEFF_LEN];
static int   wav_lengths[WAVELET_LEVELS + 1];
static int   wav_level_lens[WAVELET_LEVELS];  /* input length at each decomp level */

/* Ping-pong reconstruction buffers */
static float wav_work_a[WAVELET_WINDOW + 4];
static float wav_work_b[WAVELET_WINDOW + 4];


/* Single-level DWT (symmetric boundary) */

static void dwt_1level(const float *signal, int n,
                       float *cA, int *cA_len,
                       float *cD, int *cD_len) {
    int out_len = (n + DB4_LEN - 1) / 2;
    *cA_len = out_len;
    *cD_len = out_len;

    /* Copy PROGMEM coefficients to stack */
    float lo[DB4_LEN], hi[DB4_LEN];
    memcpy_P(lo, db4_lo, sizeof(lo));
    memcpy_P(hi, db4_hi, sizeof(hi));

    for (int i = 0; i < out_len; i++) {
        float s_lo = 0.0f, s_hi = 0.0f;
        for (int j = 0; j < DB4_LEN; j++) {
            float val = sym_extend(signal, n, 2 * i + 1 - j);
            s_lo += val * lo[j];
            s_hi += val * hi[j];
        }
        cA[i] = s_lo;
        cD[i] = s_hi;
    }
}


/* Single-level IDWT (symmetric boundary) */

static void idwt_1level(const float *cA, int nA,
                        const float *cD, int nD,
                        int target_len, float *out) {
    float lo_r[DB4_LEN], hi_r[DB4_LEN];
    memcpy_P(lo_r, db4_lo_r, sizeof(lo_r));
    memcpy_P(hi_r, db4_hi_r, sizeof(hi_r));

    memset(out, 0, (size_t)target_len * sizeof(float));

    for (int n = 0; n < target_len; n++) {
        float sum = 0.0f;
        for (int k = 0; k < DB4_LEN; k++) {
            int up_idx = n - k + DB4_LEN - 2;
            if (up_idx >= 0 && up_idx % 2 == 0) {
                int ci = up_idx / 2;
                if (ci >= 0 && ci < nA)
                    sum += lo_r[k] * cA[ci];
                if (ci >= 0 && ci < nD)
                    sum += hi_r[k] * cD[ci];
            }
        }
        out[n] = sum;
    }
}


/* Multi-level Decomposition (wavedec, static) */
/*
 * Decomposes the input signal into WAVELET_LEVELS levels.
 * Stores results in wav_coeffs[] and wav_lengths[].
 * Uses wav_work_a[] as working buffer for the current signal.
 */
static void wavedec_static(const float *signal, int n) {
    /* Copy input to working buffer */
    memcpy(wav_work_a, signal, (size_t)n * sizeof(float));
    int current_len = n;

    for (int lev = 0; lev < WAVELET_LEVELS; lev++) {
        wav_level_lens[lev] = current_len;

        int cA_len, cD_len;

        /* Detail index: WAVELET_LEVELS - lev = finest gets highest index */
        int detail_idx = WAVELET_LEVELS - lev;

        /* Decompose current signal → cA (into wav_work_b) + cD (into wav_coeffs) */
        dwt_1level(wav_work_a, current_len,
                   wav_work_b, &cA_len,
                   wav_coeffs[detail_idx], &cD_len);

        wav_lengths[detail_idx] = cD_len;

        /* Copy approximation to working buffer for next level */
        memcpy(wav_work_a, wav_work_b, (size_t)cA_len * sizeof(float));
        current_len = cA_len;
    }

    /* Store final approximation */
    memcpy(wav_coeffs[0], wav_work_a, (size_t)current_len * sizeof(float));
    wav_lengths[0] = current_len;
}


/* Multi-level Reconstruction (waverec, static) */
/*
 * Reconstructs signal from wav_coeffs[]. Writes to output[].
 * Uses wav_work_a[] and wav_work_b[] as ping-pong buffers.
 */
static void waverec_static(float *output, int orig_len) {
    /* Start from final approximation */
    memcpy(wav_work_a, wav_coeffs[0], (size_t)wav_lengths[0] * sizeof(float));
    int current_len = wav_lengths[0];

    for (int lev = WAVELET_LEVELS - 1; lev >= 0; lev--) {
        int detail_idx = WAVELET_LEVELS - lev;
        int target_len = wav_level_lens[lev];

        /* IDWT: combine approx (wav_work_a) + detail (wav_coeffs[detail_idx])
         *       → reconstructed signal (wav_work_b) */
        idwt_1level(wav_work_a, current_len,
                    wav_coeffs[detail_idx], wav_lengths[detail_idx],
                    target_len, wav_work_b);

        /* Swap: reconstructed becomes current approximation */
        memcpy(wav_work_a, wav_work_b, (size_t)target_len * sizeof(float));
        current_len = target_len;
    }

    /* Copy final result */
    int out_len = (current_len < orig_len) ? current_len : orig_len;
    memcpy(output, wav_work_a, (size_t)out_len * sizeof(float));
}


/* Insertion sort + median */

static void isort(float *a, int n) {
    for (int i = 1; i < n; i++) {
        float key = a[i];
        int j = i - 1;
        while (j >= 0 && a[j] > key) {
            a[j + 1] = a[j];
            j--;
        }
        a[j + 1] = key;
    }
}

/* Compute median of |arr[i]| using a stack-local copy */
static float median_abs(const float *arr, int n) {
    float tmp[MAX_COEFF_LEN];
    for (int i = 0; i < n; i++) tmp[i] = fabsf(arr[i]);
    isort(tmp, n);
    if (n % 2 == 1) return tmp[n / 2];
    return (tmp[n / 2 - 1] + tmp[n / 2]) / 2.0f;
}


/* Public Wavelet Filter Functions */

/*
 * Wavelet Denoise: 3-level db4, universal soft thresholding.
 * Matches Pi benchmark: filter_wavelet_denoise(signal, out, level=4)
 * except level=3 (SRAM constraint) and float precision.
 *
 * Threshold = sigma_est * sqrt(2 * ln(N))
 * sigma_est = median(|cD_finest|) / 0.6745  (MAD estimator)
 */
void filter_wavelet_denoise(const float *input, float *output, uint8_t len) {
    /* Multi-level decomposition */
    wavedec_static(input, len);

    /* Estimate noise from finest detail coefficients (highest index) */
    int finest_idx = WAVELET_LEVELS;
    float med = median_abs(wav_coeffs[finest_idx], wav_lengths[finest_idx]);
    float sigma_est = med / 0.6745f;
    float threshold = sigma_est * sqrtf(2.0f * logf((float)len));

    /* Soft-threshold ALL detail coefficients (indices 1..WAVELET_LEVELS) */
    for (int i = 1; i <= WAVELET_LEVELS; i++) {
        for (int j = 0; j < wav_lengths[i]; j++) {
            float c = wav_coeffs[i][j];
            if (c > threshold)
                wav_coeffs[i][j] = c - threshold;
            else if (c < -threshold)
                wav_coeffs[i][j] = c + threshold;
            else
                wav_coeffs[i][j] = 0.0f;
        }
    }

    /* Reconstruct */
    waverec_static(output, len);
}

/*
 * Wavelet Notch d1: 3-level db4, zero ONLY the finest detail band.
 * Removes high-frequency sensor noise/fingerprint while preserving
 * lower-frequency signal structure.
 */
void filter_wavelet_notch_d1(const float *input, float *output, uint8_t len) {
    wavedec_static(input, len);

    /* Zero only the finest detail (highest index) */
    memset(wav_coeffs[WAVELET_LEVELS], 0,
           (size_t)wav_lengths[WAVELET_LEVELS] * sizeof(float));

    waverec_static(output, len);
}

/*
 * Wavelet Notch Naive: 3-level db4, zero ALL detail bands.
 * Aggressive: only the approximation survives. Strongest fingerprint
 * removal but highest signal distortion.
 */
void filter_wavelet_notch_naive(const float *input, float *output, uint8_t len) {
    wavedec_static(input, len);

    /* Zero ALL detail coefficients */
    for (int i = 1; i <= WAVELET_LEVELS; i++) {
        memset(wav_coeffs[i], 0,
               (size_t)wav_lengths[i] * sizeof(float));
    }

    waverec_static(output, len);
}
