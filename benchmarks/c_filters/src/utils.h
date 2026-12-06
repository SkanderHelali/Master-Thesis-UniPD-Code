/*
 * Internal helpers for the filter library.
 */

#ifndef UTILS_H
#define UTILS_H

#include <stdint.h>

/* PCG32 PRNG */
typedef struct {
    uint64_t state;
    uint64_t inc;
} pcg32_state;

void     pcg32_seed(pcg32_state *state, uint64_t seed);
uint32_t pcg32_next(pcg32_state *state);
double   pcg32_uniform(pcg32_state *state);
double   pcg32_gaussian(pcg32_state *state, double *cached, int *has_cached);

/* Sorting */
void   insertion_sort(double *arr, int n);
double quickselect_median(double *arr, int n);

/* Memory */
double *safe_malloc_doubles(int n);
double *safe_calloc_doubles(int n);

#endif /* UTILS_H */
