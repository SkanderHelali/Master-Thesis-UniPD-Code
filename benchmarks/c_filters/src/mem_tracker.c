#include <stdlib.h>
#include <stddef.h>

long g_curr_mem = 0;
long g_peak_mem = 0;
int g_track_mem = 0;

void *track_malloc(size_t size) {
    size_t *ptr = (size_t *)malloc(size + sizeof(size_t));
    if (ptr) {
        *ptr = size;
        if (g_track_mem) {
            g_curr_mem += size;
            if (g_curr_mem > g_peak_mem) g_peak_mem = g_curr_mem;
        }
        return (void *)(ptr + 1);
    }
    return NULL;
}

void track_free(void *ptr) {
    if (!ptr) return;
    size_t *real_ptr = (size_t *)ptr - 1;
    if (g_track_mem) {
        g_curr_mem -= *real_ptr;
    }
    free(real_ptr);
}

void *track_calloc(size_t nmemb, size_t size) {
    size_t total = nmemb * size;
    void *ptr = track_malloc(total);
    if (ptr) {
        /* Standard calloc zero-initializes memory */
        for (size_t i = 0; i < total; i++) {
            ((char *)ptr)[i] = 0;
        }
    }
    return ptr;
}
