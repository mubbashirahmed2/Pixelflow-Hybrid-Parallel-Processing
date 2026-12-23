/* PixelFlow - parallel.c
 * pf_parallel_rows(): the OpenMP loop used by every filter, plus portable
 * timer / sleep helpers. */
#include "pixelflow/parallel.h"

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <time.h>
#endif

/* Data parallelism over image rows: fn(i, ctx) is called once for every i in [0, n).
 * Each iteration writes a distinct output row, so no synchronisation is needed
 * inside the loop; the implicit barrier at the end of `omp parallel for`
 * guarantees the whole output is complete before the caller continues. */
void pf_parallel_rows(int n, const PfExecConfig* cfg, PfRowFn fn, void* ctx) {
    int i;
#ifdef _OPENMP
    if (cfg->threads > 1) {
        const int t = cfg->threads;
        switch (cfg->schedule) {
            case PF_SCHED_STATIC: {
#pragma omp parallel for schedule(static) num_threads(t)
                for (i = 0; i < n; ++i) fn(i, ctx);
                return;
            }
            case PF_SCHED_DYNAMIC: {
                const int c = cfg->chunk > 0 ? cfg->chunk : 1;
#pragma omp parallel for schedule(dynamic, c) num_threads(t)
                for (i = 0; i < n; ++i) fn(i, ctx);
                return;
            }
            case PF_SCHED_GUIDED: {
#pragma omp parallel for schedule(guided) num_threads(t)
                for (i = 0; i < n; ++i) fn(i, ctx);
                return;
            }
        }
    }
#else
    (void)cfg;
#endif
    for (i = 0; i < n; ++i) fn(i, ctx); /* sequential path */
}

double pf_wall_ms(void) {
#ifdef _WIN32
    static LARGE_INTEGER freq; /* set once on first call */
    LARGE_INTEGER now;
    if (freq.QuadPart == 0) QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&now);
    return (double)now.QuadPart * 1000.0 / (double)freq.QuadPart;
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1e6;
#endif
}

void pf_sleep_ms(int ms) {
#ifdef _WIN32
    Sleep((DWORD)ms);
#else
    struct timespec ts;
    ts.tv_sec = ms / 1000;
    ts.tv_nsec = (long)(ms % 1000) * 1000000L;
    nanosleep(&ts, NULL);
#endif
}
