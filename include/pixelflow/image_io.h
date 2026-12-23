/* PixelFlow - image_io.h
 * Image loading / saving with the built-in BMP (8/24/32-bit) and PPM/PGM
 * codecs, so the project builds with no third-party dependencies beyond
 * OpenMP and MPI. (The Python GUI converts PNG, JPEG, TIFF ... to BMP before
 * calling the engine, so any format can still be used from the GUI.) */
#ifndef PIXELFLOW_IMAGE_IO_H
#define PIXELFLOW_IMAGE_IO_H

#include <stdbool.h>
#include <stddef.h>

#include "pixelflow/image.h"

/* `out` must be empty; it receives the image. Return false + err on failure. */
bool pf_load_image(const char* path, PfImage* out, char* err, size_t errLen);
bool pf_save_image(const char* path, const PfImage* img, char* err, size_t errLen);

/* Deterministic synthetic test image (gradients, rings, texture) for benchmarks.
 * `out` must be empty. */
void pf_generate_test_image(int width, int height, PfImage* out);

/* Human-readable backend description: "built-in (BMP, PPM/PGM)". */
const char* pf_image_backend(void);
bool pf_opencv_available(void);


#endif /* PIXELFLOW_IMAGE_IO_H */
