/* PixelFlow - filters.h
 * Image-processing kernels. All filters are implemented by hand (not with
 * library calls) so that the parallelisation is entirely PixelFlow's own and
 * the same kernel code runs in every execution mode. */
#ifndef PIXELFLOW_FILTERS_H
#define PIXELFLOW_FILTERS_H

#include <stdbool.h>
#include <stddef.h>

#include "pixelflow/image.h"
#include "pixelflow/parallel.h"

typedef enum PfFilterType {
    PF_FILTER_GRAYSCALE,
    PF_FILTER_BLUR,
    PF_FILTER_SHARPEN,
    PF_FILTER_EDGE,
    PF_FILTER_INVERT,
    PF_FILTER_EMBOSS
} PfFilterType;

typedef struct PfFilterSpec {
    PfFilterType type;
    int kernelSize; /* only used by Blur (odd, 3..31) */
} PfFilterSpec;

/* A pipeline: filters applied in order (growable array). */
typedef struct PfPipeline {
    PfFilterSpec* items;
    int count;
    int capacity;
} PfPipeline;

#define PF_PIPELINE_EMPTY {NULL, 0, 0}
#define PF_MAX_BLUR 31

void pf_pipeline_free(PfPipeline* p);

/* Name of one filter ("blur5") / of a pipeline ("grayscale,blur5,edge"). */
void pf_filter_name(const PfFilterSpec* f, char* buf, size_t bufLen);
void pf_pipeline_name(const PfPipeline* p, char* buf, size_t bufLen);

/* Parse "grayscale,blur,sharpen,edge" into a pipeline. Returns false + err on failure. */
bool pf_parse_pipeline(const char* text, int blurSize, PfPipeline* out, char* err, size_t errLen);

/* Number of neighbouring rows a filter reads above/below each output row.
 * 0 = point operation; > 0 = stencil (needs halo rows in distributed mode). */
int pf_filter_radius(const PfFilterSpec* f);
int pf_pipeline_max_radius(const PfPipeline* p);

/* Channels produced by the filter for a given input channel count. */
int pf_filter_output_channels(const PfFilterSpec* f, int inChannels);

/* Apply one filter to rows [rowBegin, rowEnd) of `src`, writing a new image
 * `dst` of height (rowEnd - rowBegin). `dst` must be empty; it is allocated
 * here. Rows that fall outside `src` are clamped to its first/last row
 * (replicate border). In distributed mode the caller passes a src that already
 * contains halo rows from the neighbours, so clamping only ever happens at the
 * true top/bottom edge of the full image. */
void pf_apply_filter(const PfFilterSpec* f, const PfImage* src, PfImage* dst,
                     int rowBegin, int rowEnd, const PfExecConfig* cfg);

/* Run a whole pipeline on a full image held in one process (sequential / OpenMP).
 * `out` must be empty; it receives the result. */
void pf_apply_pipeline(const PfPipeline* p, const PfImage* input, const PfExecConfig* cfg, PfImage* out);


#endif /* PIXELFLOW_FILTERS_H */
