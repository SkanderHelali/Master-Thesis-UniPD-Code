#define _POSIX_C_SOURCE 199309L
/*
 * Dual-stream C filter benchmark.
 *
 * Measures sequential vs. pthreads for running two filter instances
 * concurrently (simulating two sensor feeds).
 *
 * Usage:
 *   ./benchmark_parallel                          # defaults
 *   ./benchmark_parallel --repeats 5000 --signal-lengths 128 256
 *   ./benchmark_parallel --output-dir results/
 *
 * Output:
 *   c_parallel_results.csv
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <pthread.h>

extern long g_peak_mem;
extern long g_curr_mem;
extern int g_track_mem;
#include "include/filters.h"

/* Configuration */
#define MAX_FILTERS 18
#define MAX_SIGNAL_LENGTHS 10
#define DEFAULT_REPEATS 10000
#define DEFAULT_WARMUP  100

/* Filter table (same as benchmark.c) */
typedef struct {
    const char *name;
    const char *category;
    int (*run)(const Signal *in, SignalOut *out);
} FilterEntry;

static int run_identity(const Signal *in, SignalOut *out)     { return filter_identity(in, out); }
static int run_mavg5(const Signal *in, SignalOut *out)        { return filter_moving_average(in, out, 5); }
static int run_mavg10(const Signal *in, SignalOut *out)       { return filter_moving_average(in, out, 10); }
static int run_gauss05(const Signal *in, SignalOut *out)      { return filter_gaussian_noise(in, out, 0.5, 42); }
static int run_gauss10(const Signal *in, SignalOut *out)      { return filter_gaussian_noise(in, out, 1.0, 42); }
static int run_gauss20(const Signal *in, SignalOut *out)      { return filter_gaussian_noise(in, out, 2.0, 42); }
static int run_wav_denoise(const Signal *in, SignalOut *out)  { return filter_wavelet_denoise(in, out, 4); }
static int run_wav_d1(const Signal *in, SignalOut *out)       { return filter_wavelet_notch_d1(in, out, 4); }
static int run_wav_naive(const Signal *in, SignalOut *out)    { return filter_wavelet_notch_naive(in, out, 4); }
static int run_bw_lp03(const Signal *in, SignalOut *out)      { return filter_butterworth_lp(in, out, 0.3, 4); }
static int run_bw_lp01(const Signal *in, SignalOut *out)      { return filter_butterworth_lp(in, out, 0.1, 2); }
static int run_bw_hp05(const Signal *in, SignalOut *out)      { return filter_butterworth_hp(in, out, 0.5, 2); }
static int run_med5(const Signal *in, SignalOut *out)         { return filter_median(in, out, 5); }
static int run_med11(const Signal *in, SignalOut *out)        { return filter_median(in, out, 11); }
static int run_sg_11_3(const Signal *in, SignalOut *out)      { return filter_savgol(in, out, 11, 3); }
static int run_sg_21_3(const Signal *in, SignalOut *out)      { return filter_savgol(in, out, 21, 3); }
static int run_wiener3(const Signal *in, SignalOut *out)      { return filter_wiener(in, out, 3); }
static int run_quant1(const Signal *in, SignalOut *out)       { return filter_quantize(in, out, 1); }

static FilterEntry FILTERS[MAX_FILTERS] = {
    {"Original",           "No-op",               run_identity},
    {"MovingAvg_W5",       "Smoothing",            run_mavg5},
    {"MovingAvg_W10",      "Smoothing",            run_mavg10},
    {"Gaussian_Sigma0.5",  "Noise Injection",      run_gauss05},
    {"Gaussian_Sigma1.0",  "Noise Injection",      run_gauss10},
    {"Gaussian_Sigma2.0",  "Noise Injection",      run_gauss20},
    {"Wavelet_Denoise",    "Wavelet",              run_wav_denoise},
    {"Wavelet_Notch_d1",   "Wavelet",              run_wav_d1},
    {"Wavelet_Notch_Naive","Wavelet",              run_wav_naive},
    {"Butterworth_LP_0.3", "IIR (Butterworth)",    run_bw_lp03},
    {"Butterworth_LP_0.1", "IIR (Butterworth)",    run_bw_lp01},
    {"Butterworth_HP_0.5", "IIR (Butterworth)",    run_bw_hp05},
    {"Median_K5",          "Non-linear",           run_med5},
    {"Median_K11",         "Non-linear",           run_med11},
    {"SavGol_W11_P3",      "Polynomial",           run_sg_11_3},
    {"SavGol_W21_P3",      "Polynomial",           run_sg_21_3},
    {"Wiener_K3",          "Statistical",          run_wiener3},
    {"Quantization_P1",    "Quantization",         run_quant1},
};


/* Test signal generation */
static void generate_test_signal(double *out, int n, unsigned int seed) {
    double cumsum = 0.0;
    for (int i = 0; i < n; i++) {
        double sum = 0.0;
        for (int j = 0; j < 12; j++) {
            seed = seed * 1103515245 + 12345;
            sum += (double)(seed & 0x7FFFFFFF) / (double)0x7FFFFFFF;
        }
        double gauss = (sum - 6.0);
        cumsum += gauss * 0.01;
        out[i] = cumsum;
    }
}

/* Comparison for qsort */
static int cmp_double(const void *a, const void *b) {
    double da = *(const double *)a;
    double db = *(const double *)b;
    if (da < db) return -1;
    if (da > db) return  1;
    return 0;
}


/* Thread worker */
typedef struct {
    FilterEntry *fe;
    const double *signal;
    int N;
    int n_repeats;
    int n_warmup;
    double wall_median_us;
    double cpu_median_us;
} ThreadArg;

static void *thread_worker(void *arg) {
    ThreadArg *ta = (ThreadArg *)arg;
    double *out_buf = (double *)malloc((size_t)ta->N * sizeof(double));
    if (!out_buf) return NULL;

    Signal in_sig = { .data = ta->signal, .length = ta->N };
    SignalOut out_sig = { .data = out_buf, .length = ta->N };

    /* Warmup */
    for (int i = 0; i < ta->n_warmup; i++)
        ta->fe->run(&in_sig, &out_sig);

    /* Timed runs */
    double *wall_times = (double *)malloc((size_t)ta->n_repeats * sizeof(double));
    double *cpu_times  = (double *)malloc((size_t)ta->n_repeats * sizeof(double));

    struct timespec tw0, tw1, tc0, tc1;
    for (int i = 0; i < ta->n_repeats; i++) {
        clock_gettime(CLOCK_MONOTONIC, &tw0);
        clock_gettime(CLOCK_THREAD_CPUTIME_ID, &tc0);

        ta->fe->run(&in_sig, &out_sig);

        clock_gettime(CLOCK_THREAD_CPUTIME_ID, &tc1);
        clock_gettime(CLOCK_MONOTONIC, &tw1);

        wall_times[i] = ((double)(tw1.tv_sec - tw0.tv_sec) * 1e9
                        + (double)(tw1.tv_nsec - tw0.tv_nsec)) / 1000.0;
        cpu_times[i]  = ((double)(tc1.tv_sec - tc0.tv_sec) * 1e9
                        + (double)(tc1.tv_nsec - tc0.tv_nsec)) / 1000.0;
    }

    qsort(wall_times, (size_t)ta->n_repeats, sizeof(double), cmp_double);
    qsort(cpu_times,  (size_t)ta->n_repeats, sizeof(double), cmp_double);

    ta->wall_median_us = wall_times[ta->n_repeats / 2];
    ta->cpu_median_us  = cpu_times[ta->n_repeats / 2];

    free(wall_times);
    free(cpu_times);
    free(out_buf);
    return NULL;
}


/* Benchmark result */
typedef struct {
    double seq_wall_us;
    double seq_cpu_us;
    double thr_wall_us;
    double thr_cpu_us;
    double thr_overhead_pct;
    long   seq_mem_bytes;
    long   thr_mem_bytes;
} ParallelResult;


static ParallelResult benchmark_parallel(FilterEntry *fe, const double *sig_a,
                                          const double *sig_b, int N,
                                          int n_repeats, int n_warmup) {
    ParallelResult pr;
    memset(&pr, 0, sizeof(pr));

    /* Sequential */
    ThreadArg seq_a = { fe, sig_a, N, n_repeats, n_warmup, 0, 0 };
    ThreadArg seq_b = { fe, sig_b, N, n_repeats, n_warmup, 0, 0 };

    struct timespec tw0, tw1;
    clock_gettime(CLOCK_MONOTONIC, &tw0);
    thread_worker(&seq_a);
    thread_worker(&seq_b);
    clock_gettime(CLOCK_MONOTONIC, &tw1);

    double seq_total_us = ((double)(tw1.tv_sec - tw0.tv_sec) * 1e9
                          + (double)(tw1.tv_nsec - tw0.tv_nsec)) / 1000.0;
    pr.seq_wall_us = seq_total_us / n_repeats;
    pr.seq_cpu_us  = seq_a.cpu_median_us + seq_b.cpu_median_us;

    /* Memory for sequential */
    g_curr_mem = 0; g_peak_mem = 0; g_track_mem = 1;
    {
        double *tmp = (double *)malloc((size_t)N * sizeof(double));
        Signal in_s = { .data = sig_a, .length = N };
        SignalOut out_s = { .data = tmp, .length = N };
        fe->run(&in_s, &out_s);
        fe->run(&in_s, &out_s);
        free(tmp);
    }
    g_track_mem = 0;
    pr.seq_mem_bytes = g_peak_mem;

    /* Threaded */
    ThreadArg thr_a = { fe, sig_a, N, n_repeats, n_warmup, 0, 0 };
    ThreadArg thr_b = { fe, sig_b, N, n_repeats, n_warmup, 0, 0 };

    clock_gettime(CLOCK_MONOTONIC, &tw0);
    pthread_t t1, t2;
    pthread_create(&t1, NULL, thread_worker, &thr_a);
    pthread_create(&t2, NULL, thread_worker, &thr_b);
    pthread_join(t1, NULL);
    pthread_join(t2, NULL);
    clock_gettime(CLOCK_MONOTONIC, &tw1);

    double thr_total_us = ((double)(tw1.tv_sec - tw0.tv_sec) * 1e9
                          + (double)(tw1.tv_nsec - tw0.tv_nsec)) / 1000.0;
    pr.thr_wall_us = thr_total_us / n_repeats;
    pr.thr_cpu_us  = thr_a.cpu_median_us + thr_b.cpu_median_us;

    /* Memory for threaded */
    g_curr_mem = 0; g_peak_mem = 0; g_track_mem = 1;
    {
        double *tmp1 = (double *)malloc((size_t)N * sizeof(double));
        double *tmp2 = (double *)malloc((size_t)N * sizeof(double));
        Signal in_s = { .data = sig_a, .length = N };
        SignalOut out_s1 = { .data = tmp1, .length = N };
        SignalOut out_s2 = { .data = tmp2, .length = N };
        fe->run(&in_s, &out_s1);
        fe->run(&in_s, &out_s2);
        free(tmp1); free(tmp2);
    }
    g_track_mem = 0;
    pr.thr_mem_bytes = g_peak_mem;

    /* Overhead */
    if (pr.seq_wall_us > 0) {
        pr.thr_overhead_pct = (pr.thr_wall_us - pr.seq_wall_us) / pr.seq_wall_us * 100.0;
    }

    return pr;
}


/* Main */
static void print_usage(const char *prog) {
    fprintf(stderr,
        "Usage: %s [OPTIONS]\n"
        "  --repeats N          Repetitions per filter (default: %d)\n"
        "  --signal-lengths ... Signal lengths (default: 128)\n"
        "  --output-dir DIR     Output directory (default: .)\n",
        prog, DEFAULT_REPEATS);
}

int main(int argc, char **argv) {
    int n_repeats = DEFAULT_REPEATS;
    int signal_lengths[MAX_SIGNAL_LENGTHS] = {128};
    int n_lengths = 1;
    const char *output_dir = ".";

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--repeats") == 0 && i + 1 < argc) {
            n_repeats = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--signal-lengths") == 0) {
            n_lengths = 0;
            while (i + 1 < argc && argv[i + 1][0] != '-') {
                signal_lengths[n_lengths++] = atoi(argv[++i]);
                if (n_lengths >= MAX_SIGNAL_LENGTHS) break;
            }
        } else if (strcmp(argv[i], "--output-dir") == 0 && i + 1 < argc) {
            output_dir = argv[++i];
        } else if (strcmp(argv[i], "--help") == 0 || strcmp(argv[i], "-h") == 0) {
            print_usage(argv[0]);
            return 0;
        }
    }

    printf("C Parallel Filter Benchmark\n");
    printf("===========================\n");
    printf("  Repeats:        %d\n", n_repeats);
    printf("  Warmup:         %d\n", DEFAULT_WARMUP);
    printf("  Signal lengths:");
    for (int i = 0; i < n_lengths; i++) printf(" %d", signal_lengths[i]);
    printf("\n  Filters:        %d\n", MAX_FILTERS);
    printf("  Modes:          sequential, pthreads\n\n");

    /* Open CSV */
    char csv_path[512];
    snprintf(csv_path, sizeof(csv_path), "%s/c_parallel_results.csv", output_dir);
    FILE *fp = fopen(csv_path, "w");
    if (!fp) {
        fprintf(stderr, "Error: cannot open %s for writing\n", csv_path);
        return 1;
    }
    fprintf(fp, "filter_name,category,N,n_repeats,"
                "seq_wall_median_us,seq_cpu_median_us,seq_mem_bytes,"
                "thr_wall_median_us,thr_cpu_median_us,thr_mem_bytes,"
                "thr_overhead_pct,"
                "seq_throughput_sps,thr_throughput_sps\n");

    for (int li = 0; li < n_lengths; li++) {
        int N = signal_lengths[li];
        double *sig_a = (double *)malloc((size_t)N * sizeof(double));
        double *sig_b = (double *)malloc((size_t)N * sizeof(double));
        if (!sig_a || !sig_b) { fprintf(stderr, "OOM\n"); return 1; }

        generate_test_signal(sig_a, N, 42);
        generate_test_signal(sig_b, N, 137);

        printf("=== N = %d (%d reps, 2 streams) ===\n", N, n_repeats);
        printf("  %-25s %14s %14s %10s\n",
               "Filter", "Sequential(µs)", "Threaded(µs)", "Overhead%");
        printf("  ");
        for (int j = 0; j < 65; j++) putchar('-');
        putchar('\n');

        for (int fi = 0; fi < MAX_FILTERS; fi++) {
            ParallelResult pr = benchmark_parallel(&FILTERS[fi], sig_a, sig_b,
                                                    N, n_repeats, DEFAULT_WARMUP);

            double seq_tp = (pr.seq_wall_us > 0) ? (2.0 * N) / (pr.seq_wall_us / 1e6) : 0;
            double thr_tp = (pr.thr_wall_us > 0) ? (2.0 * N) / (pr.thr_wall_us / 1e6) : 0;

            printf("  %-25s %14.3f %14.3f %9.1f%%\n",
                   FILTERS[fi].name, pr.seq_wall_us, pr.thr_wall_us,
                   pr.thr_overhead_pct);

            fprintf(fp, "%s,%s,%d,%d,%.4f,%.4f,%ld,%.4f,%.4f,%ld,%.2f,%.0f,%.0f\n",
                    FILTERS[fi].name, FILTERS[fi].category, N, n_repeats,
                    pr.seq_wall_us, pr.seq_cpu_us, pr.seq_mem_bytes,
                    pr.thr_wall_us, pr.thr_cpu_us, pr.thr_mem_bytes,
                    pr.thr_overhead_pct, seq_tp, thr_tp);
        }

        free(sig_a);
        free(sig_b);
        printf("\n");
    }

    fclose(fp);
    printf("Results saved to %s\n", csv_path);
    return 0;
}
