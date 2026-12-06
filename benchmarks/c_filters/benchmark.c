#define _POSIX_C_SOURCE 199309L
/*
 * Timing harness for the C filter implementations.
 *
 * Measures wall-clock time, CPU time, and peak RSS for each filter.
 *
 * Usage:
 *   ./benchmark                         # defaults: 10000 reps, N=128
 *   ./benchmark --repeats 5000          # custom repetitions
 *   ./benchmark --signal-lengths 128 256 1024
 *   ./benchmark --output-dir results/
 *
 * Output:
 *   c_benchmark_results.csv — one row per (filter, signal_length)
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <sys/resource.h>

extern long g_peak_mem;
extern long g_curr_mem;
extern int g_track_mem;
#include "include/filters.h"

/* Configuration */
#define MAX_FILTERS 18
#define MAX_SIGNAL_LENGTHS 10
#define DEFAULT_REPEATS 10000
#define DEFAULT_WARMUP  100

/* Filter table */
typedef struct {
    const char *name;
    const char *category;
    int (*run)(const Signal *in, SignalOut *out);
} FilterEntry;

/* Wrapper functions to match uniform signature */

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


/* Simple random walk signal (matches Python: seed=42) */
/*
 * A simple LCG gives a cross-platform reproducible signal.
 * It does not need to match NumPy's random generator:
 * the C benchmark uses its own test signal. Validation uses
 * ctypes to call C with the exact same NumPy-generated input.
 */
static void generate_test_signal(double *out, int n) {
    /* Simple reproducible signal */
    unsigned int seed = 42;
    double cumsum = 0.0;
    for (int i = 0; i < n; i++) {
        /* Park-Miller LCG → approximate Gaussian via central limit */
        double sum = 0.0;
        for (int j = 0; j < 12; j++) {
            seed = seed * 1103515245 + 12345;
            sum += (double)(seed & 0x7FFFFFFF) / (double)0x7FFFFFFF;
        }
        double gauss = (sum - 6.0);  /* ~N(0,1) by CLT */
        cumsum += gauss * 0.01;
        out[i] = cumsum;
    }
}


/* Comparison function for qsort */
static int compare_double(const void *a, const void *b) {
    double da = *(const double *)a;
    double db = *(const double *)b;
    if (da < db) return -1;
    if (da > db) return  1;
    return 0;
}


/* Benchmark a single filter */
typedef struct {
    double wall_median_us;
    double wall_mean_us;
    double wall_std_us;
    double wall_min_us;
    double wall_max_us;
    double cpu_median_us;
    long   rss_kb;
    double throughput_sps;
} BenchResult;


static BenchResult benchmark_filter(FilterEntry *fe, const double *signal,
                                     int N, int n_repeats, int n_warmup) {
    BenchResult res;
    memset(&res, 0, sizeof(res));

    /* Prepare input/output */
    Signal in_sig;
    in_sig.data = signal;
    in_sig.length = N;

    double *out_buf = (double *)malloc((size_t)N * sizeof(double));
    if (!out_buf) return res;

    SignalOut out_sig;
    out_sig.data = out_buf;
    out_sig.length = N;

    /* Warmup */
    for (int i = 0; i < n_warmup; i++) {
        fe->run(&in_sig, &out_sig);
    }

    /* Timing */
    double *wall_times = (double *)malloc((size_t)n_repeats * sizeof(double));
    double *cpu_times  = (double *)malloc((size_t)n_repeats * sizeof(double));
    if (!wall_times || !cpu_times) {
        free(out_buf); free(wall_times); free(cpu_times);
        return res;
    }

    struct timespec t_wall_start, t_wall_end;
    struct timespec t_cpu_start, t_cpu_end;

    for (int i = 0; i < n_repeats; i++) {
        clock_gettime(CLOCK_MONOTONIC, &t_wall_start);
        clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &t_cpu_start);

        fe->run(&in_sig, &out_sig);

        clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &t_cpu_end);
        clock_gettime(CLOCK_MONOTONIC, &t_wall_end);

        double wall_ns = (double)(t_wall_end.tv_sec - t_wall_start.tv_sec) * 1e9
                       + (double)(t_wall_end.tv_nsec - t_wall_start.tv_nsec);
        double cpu_ns  = (double)(t_cpu_end.tv_sec - t_cpu_start.tv_sec) * 1e9
                       + (double)(t_cpu_end.tv_nsec - t_cpu_start.tv_nsec);

        wall_times[i] = wall_ns / 1000.0;  /* µs */
        cpu_times[i]  = cpu_ns  / 1000.0;
    }

    /* Sort for median */
    qsort(wall_times, (size_t)n_repeats, sizeof(double), compare_double);
    qsort(cpu_times,  (size_t)n_repeats, sizeof(double), compare_double);

    res.wall_median_us = wall_times[n_repeats / 2];
    res.cpu_median_us  = cpu_times[n_repeats / 2];
    res.wall_min_us    = wall_times[0];
    res.wall_max_us    = wall_times[n_repeats - 1];

    /* Mean and std */
    double sum = 0.0, sum2 = 0.0;
    for (int i = 0; i < n_repeats; i++) {
        sum  += wall_times[i];
        sum2 += wall_times[i] * wall_times[i];
    }
    res.wall_mean_us = sum / n_repeats;
    res.wall_std_us  = sqrt(sum2 / n_repeats - res.wall_mean_us * res.wall_mean_us);

    /* Exact Peak Allocation Bytes Tracking */
    g_curr_mem = 0;
    g_peak_mem = 0;
    g_track_mem = 1;
    fe->run(&in_sig, &out_sig); /* Record max allocation */
    g_track_mem = 0;
    
    res.rss_kb = g_peak_mem;  /* We are hijacking rss_kb to store exact bytes allocated */

    /* Throughput */
    res.throughput_sps = (res.wall_median_us > 0)
                       ? (double)N / (res.wall_median_us / 1e6)
                       : 0.0;

    free(out_buf);
    free(wall_times);
    free(cpu_times);
    return res;
}


/* Main */

static void print_usage(const char *prog) {
    fprintf(stderr,
        "Usage: %s [OPTIONS]\n"
        "  --repeats N          Repetitions per filter (default: %d)\n"
        "  --signal-lengths ... Signal lengths (default: 64 128 256 512 1024)\n"
        "  --output-dir DIR     Output directory (default: .)\n",
        prog, DEFAULT_REPEATS);
}

int main(int argc, char **argv) {
    int n_repeats = DEFAULT_REPEATS;
    int signal_lengths[MAX_SIGNAL_LENGTHS] = {64, 128, 256, 512, 1024};
    int n_lengths = 5;
    const char *output_dir = ".";

    /* Parse args */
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

    printf("C Filter Benchmark\n");
    printf("==================\n");
    printf("  Repeats:        %d\n", n_repeats);
    printf("  Warmup:         %d\n", DEFAULT_WARMUP);
    printf("  Signal lengths:");
    for (int i = 0; i < n_lengths; i++) printf(" %d", signal_lengths[i]);
    printf("\n  Filters:        %d\n\n", MAX_FILTERS);

    /* Open CSV output */
    char csv_path[512];
    snprintf(csv_path, sizeof(csv_path), "%s/c_benchmark_results.csv", output_dir);
    FILE *fp = fopen(csv_path, "w");
    if (!fp) {
        fprintf(stderr, "Error: cannot open %s for writing\n", csv_path);
        return 1;
    }
    fprintf(fp, "filter_name,category,N,n_repeats,"
                "wall_median_us,wall_mean_us,wall_std_us,"
                "wall_min_us,wall_max_us,cpu_median_us,"
                "rss_kb,throughput_sps\n");

    /* Run benchmarks */
    for (int li = 0; li < n_lengths; li++) {
        int N = signal_lengths[li];
        double *signal = (double *)malloc((size_t)N * sizeof(double));
        if (!signal) { fprintf(stderr, "OOM\n"); return 1; }

        generate_test_signal(signal, N);

        printf("=== N = %d (%d reps) ===\n", N, n_repeats);
        printf("  %-25s %12s %12s %12s %14s\n",
               "Filter", "Median(µs)", "Mean(µs)", "Std(µs)", "Throughput");
        printf("  ");
        for (int j = 0; j < 75; j++) putchar('-');
        putchar('\n');

        for (int fi = 0; fi < MAX_FILTERS; fi++) {
            BenchResult r = benchmark_filter(&FILTERS[fi], signal, N,
                                              n_repeats, DEFAULT_WARMUP);

            /* Throughput string */
            char tp_str[32];
            if (r.throughput_sps > 1e9)
                snprintf(tp_str, sizeof(tp_str), "%.1f G/s", r.throughput_sps / 1e9);
            else if (r.throughput_sps > 1e6)
                snprintf(tp_str, sizeof(tp_str), "%.1f M/s", r.throughput_sps / 1e6);
            else if (r.throughput_sps > 1e3)
                snprintf(tp_str, sizeof(tp_str), "%.1f K/s", r.throughput_sps / 1e3);
            else
                snprintf(tp_str, sizeof(tp_str), "%.0f /s", r.throughput_sps);

            printf("  %-25s %12.3f %12.3f %12.3f %14s\n",
                   FILTERS[fi].name, r.wall_median_us, r.wall_mean_us,
                   r.wall_std_us, tp_str);

            fprintf(fp, "%s,%s,%d,%d,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%ld,%.0f\n",
                    FILTERS[fi].name, FILTERS[fi].category, N, n_repeats,
                    r.wall_median_us, r.wall_mean_us, r.wall_std_us,
                    r.wall_min_us, r.wall_max_us, r.cpu_median_us,
                    r.rss_kb, r.throughput_sps);
        }

        free(signal);
        printf("\n");
    }

    fclose(fp);
    printf("Results saved to %s\n", csv_path);
    return 0;
}
