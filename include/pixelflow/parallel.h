/* PixelFlow - parallel.h
 * Execution configuration and the single shared-memory loop primitive used by
 * every filter. Written against OpenMP 2.0 so it builds with MSVC (/openmp),
 * GCC, Clang and MinGW alike. */
#ifndef PIXELFLOW_PARALLEL_H
#define PIXELFLOW_PARALLEL_H

#include <stdbool.h>
#include <string.h>

#ifdef _OPENMP
#include <omp.h>
#endif

/* OpenMP loop scheduling policy - exposed so load balancing can be studied. */
typedef enum PfSchedule { PF_SCHED_STATIC, PF_SCHED_DYNAMIC, PF_SCHED_GUIDED } PfSchedule;

static inline const char* pf_schedule_name(PfSchedule s) {
    switch (s) {
        case PF_SCHED_STATIC:  return "static";
        case PF_SCHED_DYNAMIC: return "dynamic";
        case PF_SCHED_GUIDED:  return "guided";
    }
    return "static";
}

static inline bool pf_parse_schedule(const char* s, PfSchedule* out) {
    if (strcmp(s, "static") == 0)  { *out = PF_SCHED_STATIC;  return true; }
    if (strcmp(s, "dynamic") == 0) { *out = PF_SCHED_DYNAMIC; return true; }
    if (strcmp(s, "guided") == 0)  { *out = PF_SCHED_GUIDED;  return true; }
    return false;
}

typedef struct PfExecConfig {
    int threads;         /* OpenMP threads per process (1 = sequential loop) */
    PfSchedule schedule; /* OpenMP work distribution */
    int chunk;           /* chunk size (rows) for dynamic scheduling */
} PfExecConfig;

/* threads = 1, static schedule, chunk 8 */
#define PF_EXEC_CONFIG_DEFAULT {1, PF_SCHED_STATIC, 8}

static inline bool pf_openmp_available(void) {
#ifdef _OPENMP
    return true;
#else
    return false;
#endif
}

static inline int pf_hardware_threads(void) {
#ifdef _OPENMP
    return omp_get_num_procs();
#else
    return 1;
#endif
}

/* The work done for one row: fn(i, ctx) processes output row i. `ctx` carries
 * the filter's arguments (source/destination images, kernel, ...). */
typedef void (*PfRowFn)(int i, void* ctx);

/* Data parallelism over image rows: fn(i, ctx) is called once for every i in
 * [0, n). Each iteration writes a distinct output row, so no synchronisation is
 * needed inside the loop; the implicit barrier at the end of `omp parallel for`
 * guarantees the whole output is complete before the caller continues.
 * (Implemented in src/parallel.c.) */
void pf_parallel_rows(int n, const PfExecConfig* cfg, PfRowFn fn, void* ctx);

/* Monotonic wall clock in milliseconds, and a short sleep (portable helpers). */
double pf_wall_ms(void);
void pf_sleep_ms(int ms);


#endif /* PIXELFLOW_PARALLEL_H */
