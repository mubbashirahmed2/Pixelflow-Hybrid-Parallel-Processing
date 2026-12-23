/* PixelFlow - image.c : image container memory management. */
#include "pixelflow/image.h"

#include <stdio.h>
#include <stdlib.h>

#ifdef PIXELFLOW_HAVE_MPI
#include <mpi.h>
#endif

void pf_fatal(const char* msg) {
    fprintf(stderr, "pixelflow: error: %s\n", msg);
    fflush(stderr);
#ifdef PIXELFLOW_HAVE_MPI
    int initialized = 0, finalized = 0;
    MPI_Initialized(&initialized);
    MPI_Finalized(&finalized);
    if (initialized && !finalized) MPI_Abort(MPI_COMM_WORLD, 1); /* stop every rank */
#endif
    exit(1);
}

void* pf_xmalloc(size_t bytes) {
    void* p = malloc(bytes ? bytes : 1);
    if (!p) pf_fatal("out of memory");
    return p;
}

void* pf_xcalloc(size_t count, size_t size) {
    void* p = calloc(count ? count : 1, size ? size : 1);
    if (!p) pf_fatal("out of memory");
    return p;
}

void pf_image_init(PfImage* img, int w, int h, int c) {
    img->width = w;
    img->height = h;
    img->channels = c;
    img->data = (uint8_t*)pf_xcalloc((size_t)w * (size_t)h * (size_t)c, 1);
}

void pf_image_free(PfImage* img) {
    free(img->data);
    img->data = NULL;
    img->width = img->height = img->channels = 0;
}

void pf_image_move(PfImage* dst, PfImage* src) {
    if (dst == src) return;
    pf_image_free(dst);
    *dst = *src;
    src->data = NULL;
    src->width = src->height = src->channels = 0;
}
