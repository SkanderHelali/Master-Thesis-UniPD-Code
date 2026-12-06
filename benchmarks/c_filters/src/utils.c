/*
 * Helper utilities for the filter library.
 *
 * Provides:
 *   - PCG32 random number generator (seedable, deterministic)
 *   - Box-Muller Gaussian RNG
 *   - Sorting (insertion sort for small arrays, quicksort for larger)
 *   - Safe allocation helpers
 */

#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "utils.h"

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

/* PCG32 PRNG */
/*
 * Minimal PCG32 implementation.
 * Reference: O'Neill, M.E. (2014). "PCG: A Family of Simple Fast
 *            Space-Efficient Statistically Good Algorithms for
 *            Random Number Generation."
 */

void pcg32_seed(pcg32_state *state, uint64_t seed) {
    state->state = 0;
    state->inc = (seed << 1u) | 1u;
    pcg32_next(state);
    state->state += seed;
    pcg32_next(state);
}

uint32_t pcg32_next(pcg32_state *state) {
    uint64_t oldstate = state->state;
    state->state = oldstate * 6364136223846793005ULL + state->inc;
    uint32_t xorshifted = (uint32_t)(((oldstate >> 18u) ^ oldstate) >> 27u);
    uint32_t rot = (uint32_t)(oldstate >> 59u);
    return (xorshifted >> rot) | (xorshifted << ((-rot) & 31));
}

/* Uniform double in [0, 1) */
double pcg32_uniform(pcg32_state *state) {
    return (double)pcg32_next(state) / 4294967296.0;
}

/* Box-Muller: generate 2 Gaussian samples, return one, cache the other */
double pcg32_gaussian(pcg32_state *state, double *cached, int *has_cached) {
    if (*has_cached) {
        *has_cached = 0;
        return *cached;
    }
    double u1, u2, r, theta, z0, z1;
    do {
        u1 = pcg32_uniform(state);
    } while (u1 == 0.0);  /* avoid log(0) */
    u2 = pcg32_uniform(state);
    r = sqrt(-2.0 * log(u1));
    theta = 2.0 * M_PI * u2;
    z0 = r * cos(theta);
    z1 = r * sin(theta);
    *cached = z1;
    *has_cached = 1;
    return z0;
}


/* Sorting */

/* Insertion sort — optimal for K ≤ ~32 */
void insertion_sort(double *arr, int n) {
    for (int i = 1; i < n; i++) {
        double key = arr[i];
        int j = i - 1;
        while (j >= 0 && arr[j] > key) {
            arr[j + 1] = arr[j];
            j--;
        }
        arr[j + 1] = key;
    }
}

/* Quickselect to find median — O(N) average */
static void swap_d(double *a, double *b) {
    double t = *a; *a = *b; *b = t;
}

static int partition(double *arr, int lo, int hi) {
    double pivot = arr[hi];
    int i = lo;
    for (int j = lo; j < hi; j++) {
        if (arr[j] <= pivot) {
            swap_d(&arr[i], &arr[j]);
            i++;
        }
    }
    swap_d(&arr[i], &arr[hi]);
    return i;
}

double quickselect_median(double *arr, int n) {
    /* Modifies arr in place */
    int lo = 0, hi = n - 1;
    int mid = n / 2;

    while (lo < hi) {
        int p = partition(arr, lo, hi);
        if (p == mid)      break;
        else if (p < mid)  lo = p + 1;
        else               hi = p - 1;
    }

    if (n % 2 == 1) {
        return arr[mid];
    } else {
        /* Even n: average of two middle elements */
        double max_left = arr[lo];
        for (int i = lo + 1; i <= mid - 1; i++)
            if (arr[i] > max_left) max_left = arr[i];
        return (arr[mid] + max_left) / 2.0;
    }
}


/* Memory helpers */

double *safe_malloc_doubles(int n) {
    if (n <= 0) return NULL;
    double *p = (double *)malloc((size_t)n * sizeof(double));
    return p;  /* caller checks for NULL */
}

double *safe_calloc_doubles(int n) {
    if (n <= 0) return NULL;
    double *p = (double *)calloc((size_t)n, sizeof(double));
    return p;
}
