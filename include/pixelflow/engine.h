/* PixelFlow - engine.h
 * The four execution modes:
 *   Sequential : 1 process, 1 thread              (baseline)
 *   OpenMP     : 1 process, N threads             (shared memory)
 *   MPI        : P processes, 1 thread each       (distributed memory)
 *   Hybrid     : P processes x N OpenMP threads   (MPI + OpenMP) */
#ifndef PIXELFLOW_ENGINE_H
#define PIXELFLOW_ENGINE_H

#include <stdbool.h>
#include <stddef.h>

#include "pixelflow/filters.h"
#include "pixelflow/image.h"
#include "pixelflow/parallel.h"
#include "pixelflow/stats.h"

#ifdef PIXELFLOW_HAVE_MPI
#include <mpi.h>
#endif

typedef enum PfMode { PF_MODE_SEQUENTIAL, PF_MODE_OPENMP, PF_MODE_MPI, PF_MODE_HYBRID } PfMode;

const char* pf_mode_name(PfMode m);
bool pf_parse_mode(const char* s, PfMode* out);
static inline bool pf_is_distributed(PfMode m) { return m == PF_MODE_MPI || m == PF_MODE_HYBRID; }

bool pf_mpi_available(void);

/* Wall-clock breakdown of one run, in milliseconds. For distributed runs each
 * phase is the maximum over all processes (the critical path). */
typedef struct PfTimings {
    double totalMs;   /* end-to-end processing time (excludes disk I/O) */
    double scatterMs; /* MPI_Bcast + MPI_Scatterv of input rows */
    double haloMs;    /* MPI_Sendrecv halo-row exchange between neighbours */
    double computeMs; /* filter kernels */
    double statsMs;   /* local statistics (OpenMP reduction) */
    double reduceMs;  /* MPI_Reduce of statistics */
    double gatherMs;  /* MPI_Gatherv of output rows */
} PfTimings;

static inline double pf_timings_comm_ms(const PfTimings* t) {
    return t->scatterMs + t->haloMs + t->reduceMs + t->gatherMs;
}

/* Row-block decomposition of an image over P workers. Rows are spread so that
 * block sizes differ by at most one row (static load balancing). */
typedef struct PfPartition {
    int parts;
    int* rows;     /* rows owned by each rank */
    int* firstRow; /* global index of each rank's first row */
} PfPartition;

void pf_partition_rows(int height, int parts, PfPartition* out);
void pf_partition_free(PfPartition* p);

typedef struct PfRunResult {
    PfImage output;            /* valid on rank 0 only */
    PfImageStats stats;        /* valid on rank 0 only (globally reduced) */
    PfTimings timings;
    int ranks;                 /* length of the two per-rank arrays (0 = shared-memory run) */
    int* rowsPerRank;          /* distributed: load distribution */
    double* computeMsPerRank;  /* distributed: per-rank kernel time */
    long long bytesCommunicated; /* distributed: total payload moved */
} PfRunResult;

void pf_run_result_init(PfRunResult* r);
void pf_run_result_free(PfRunResult* r);

/* Sequential and OpenMP modes (whole image in one address space).
 * `res` is initialised here. */
void pf_run_shared(const PfPipeline* p, const PfImage* input, const PfExecConfig* cfg, PfRunResult* res);

#ifdef PIXELFLOW_HAVE_MPI
/* MPI and Hybrid modes. `input` only needs to be valid on rank 0. Must be
 * called collectively by every rank of `comm`. `res` is initialised here.
 * Returns false + err (identically on every rank) if the image cannot be split. */
bool pf_run_distributed(const PfPipeline* p, const PfImage* input, const PfExecConfig* cfg, MPI_Comm comm,
                        PfRunResult* res, char* err, size_t errLen);
#endif


#endif /* PIXELFLOW_ENGINE_H */
