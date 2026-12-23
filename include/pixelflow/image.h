/* PixelFlow - Hybrid Parallel and Distributed Image Processing System
 * image.h : minimal, contiguous, row-major 8-bit image container (C11). */
#ifndef PIXELFLOW_IMAGE_H
#define PIXELFLOW_IMAGE_H

#include <stddef.h>
#include <stdint.h>

/* Interleaved 8-bit image. channels == 1 (gray) or 3 (BGR, the byte order BMP files use).
 * Rows are stored contiguously with no padding, so a block of rows is one
 * contiguous byte range - exactly what MPI_Scatterv / MPI_Gatherv need. */
typedef struct PfImage {
    int width;
    int height;
    int channels;
    uint8_t* data; /* width * height * channels bytes, owned by the image */
} PfImage;

/* An empty image (no pixels, no memory). */
#define PF_IMAGE_EMPTY {0, 0, 0, NULL}

/* Allocate a zero-filled w x h x c image. Aborts the program if out of memory. */
void pf_image_init(PfImage* img, int w, int h, int c);
/* Release the pixels and reset to an empty image. Safe on an empty image. */
void pf_image_free(PfImage* img);
/* Move src into dst (dst's old pixels are freed; src becomes empty). */
void pf_image_move(PfImage* dst, PfImage* src);

static inline int pf_image_empty(const PfImage* img) { return img->data == NULL; }
static inline size_t pf_image_row_bytes(const PfImage* img) {
    return (size_t)img->width * (size_t)img->channels;
}
static inline size_t pf_image_bytes(const PfImage* img) {
    return pf_image_row_bytes(img) * (size_t)img->height;
}
static inline size_t pf_image_pixels(const PfImage* img) {
    return (size_t)img->width * (size_t)img->height;
}
static inline uint8_t* pf_image_row(const PfImage* img, int y) {
    return img->data + (size_t)y * pf_image_row_bytes(img);
}

/* Integer luminance (ITU-R BT.601 weights, fixed point /256) from a BGR pixel.
 * Integer arithmetic keeps results bit-identical across every execution mode. */
static inline uint8_t pf_luminance(const uint8_t* bgr) {
    return (uint8_t)((29 * bgr[0] + 150 * bgr[1] + 77 * bgr[2] + 128) >> 8);
}

/* Memory helpers: allocate or abort with an error (MPI_Abort when running under MPI). */
void* pf_xmalloc(size_t bytes);
void* pf_xcalloc(size_t count, size_t size);
void pf_fatal(const char* msg);


#endif /* PIXELFLOW_IMAGE_H */
