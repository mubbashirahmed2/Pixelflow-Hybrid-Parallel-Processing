/* PixelFlow - stats.h
 * Image statistics computed with REDUCTION:
 *   * OpenMP  `reduction(+: ...)` combines per-thread partial sums,
 *   * thread-private min / max / histogram merged in a critical section,
 *   * MPI_Reduce (MPI_SUM / MPI_MIN / MPI_MAX) combines per-process results.
 * Reduction is used for numbers only; image rows are combined with MPI_Gatherv. */
#ifndef PIXELFLOW_STATS_H
#define PIXELFLOW_STATS_H

#include "pixelflow/image.h"
#include "pixelflow/parallel.h"

typedef struct PfImageStats {
    long long pixelCount;  /* processed pixel count */
    long long sum;         /* total intensity (exact integer) */
    long long sumSq;       /* sum of squared intensity (for std-dev) */
    long long brightCount; /* pixels with intensity >= PF_BRIGHT_THRESHOLD */
    int minValue;          /* starts at 255 */
    int maxValue;          /* starts at 0 */
    long long histogram[256];
} PfImageStats;

#define PF_BRIGHT_THRESHOLD 128

/* Empty statistics: all counters 0, min = 255, max = 0. */
void pf_stats_init(PfImageStats* s);

double pf_stats_mean(const PfImageStats* s);
double pf_stats_stddev(const PfImageStats* s);
double pf_stats_bright_ratio(const PfImageStats* s);

/* Statistics over rows [rowBegin, rowEnd) of img (luminance for colour images). */
void pf_compute_stats(const PfImage* img, int rowBegin, int rowEnd, const PfExecConfig* cfg, PfImageStats* out);

/* Combine two partial results (the operation every reduction performs). */
void pf_merge_stats(PfImageStats* into, const PfImageStats* part);


#endif /* PIXELFLOW_STATS_H */
