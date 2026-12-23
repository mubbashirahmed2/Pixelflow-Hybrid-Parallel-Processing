/* PixelFlow - image_io.c : built-in BMP and PPM/PGM codecs, synthetic test image. */
#include "pixelflow/image_io.h"

#include <ctype.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Lower-case extension after the last '.', or "" if there is none. */
static void lower_ext(const char* path, char* ext, size_t extLen) {
    const char* dot = strrchr(path, '.');
    size_t i = 0;
    ext[0] = '\0';
    if (!dot) return;
    for (++dot; *dot && i + 1 < extLen; ++dot) ext[i++] = (char)tolower((unsigned char)*dot);
    ext[i] = '\0';
}

/* ------------------------------------------------------------------ PPM/PGM */
static void skip_pnm_space(FILE* in) {
    for (;;) {
        int c = fgetc(in);
        if (c == '#') { /* comment runs to end of line */
            while (c != '\n' && c != EOF) c = fgetc(in);
        } else if (c != EOF && isspace(c)) {
            continue;
        } else {
            if (c != EOF) ungetc(c, in);
            break;
        }
    }
}

static bool load_pnm(const char* path, PfImage* out, char* err, size_t errLen) {
    FILE* in = fopen(path, "rb");
    char magic[16] = "";
    int w = 0, h = 0, maxv = 0, c;
    size_t i;
    if (!in) { snprintf(err, errLen, "cannot open %s", path); return false; }
    if (fscanf(in, "%15s", magic) != 1 || (strcmp(magic, "P5") != 0 && strcmp(magic, "P6") != 0)) {
        fclose(in);
        snprintf(err, errLen, "unsupported PNM type (need binary P5/P6)");
        return false;
    }
    skip_pnm_space(in); if (fscanf(in, "%d", &w) != 1) w = 0;
    skip_pnm_space(in); if (fscanf(in, "%d", &h) != 1) h = 0;
    skip_pnm_space(in); if (fscanf(in, "%d", &maxv) != 1) maxv = 0;
    fgetc(in); /* single whitespace before raster */
    if (w <= 0 || h <= 0 || maxv != 255) {
        fclose(in);
        snprintf(err, errLen, "unsupported PNM header (8-bit only)");
        return false;
    }
    c = (strcmp(magic, "P6") == 0) ? 3 : 1;
    pf_image_init(out, w, h, c);
    if (fread(out->data, 1, pf_image_bytes(out), in) != pf_image_bytes(out)) {
        fclose(in);
        pf_image_free(out);
        snprintf(err, errLen, "truncated PNM file");
        return false;
    }
    fclose(in);
    if (c == 3) /* PPM is RGB; PixelFlow is BGR */
        for (i = 0; i < pf_image_bytes(out); i += 3) {
            const uint8_t t = out->data[i];
            out->data[i] = out->data[i + 2];
            out->data[i + 2] = t;
        }
    return true;
}

static bool save_pnm(const char* path, const PfImage* img, char* err, size_t errLen) {
    FILE* o = fopen(path, "wb");
    bool ok;
    int y;
    if (!o) { snprintf(err, errLen, "cannot write %s", path); return false; }
    fprintf(o, "%s\n%d %d\n255\n", img->channels == 3 ? "P6" : "P5", img->width, img->height);
    if (img->channels == 3) {
        const size_t rb = pf_image_row_bytes(img);
        uint8_t* rgb = (uint8_t*)pf_xmalloc(rb);
        for (y = 0; y < img->height; ++y) {
            size_t i;
            memcpy(rgb, pf_image_row(img, y), rb);
            for (i = 0; i < rb; i += 3) { const uint8_t t = rgb[i]; rgb[i] = rgb[i + 2]; rgb[i + 2] = t; }
            fwrite(rgb, 1, rb, o);
        }
        free(rgb);
    } else {
        fwrite(img->data, 1, pf_image_bytes(img), o);
    }
    ok = !ferror(o);
    if (fclose(o) != 0) ok = false;
    if (!ok) snprintf(err, errLen, "cannot write %s", path);
    return ok;
}

/* ---------------------------------------------------------------------- BMP */
static uint32_t rd_u32(const uint8_t* p) { uint32_t v; memcpy(&v, p, sizeof v); return v; }
static int32_t  rd_i32(const uint8_t* p) { int32_t v;  memcpy(&v, p, sizeof v); return v; }
static uint16_t rd_u16(const uint8_t* p) { uint16_t v; memcpy(&v, p, sizeof v); return v; }
static void wr_u32(FILE* o, uint32_t v) { fwrite(&v, sizeof v, 1, o); }
static void wr_i32(FILE* o, int32_t v)  { fwrite(&v, sizeof v, 1, o); }
static void wr_u16(FILE* o, uint16_t v) { fwrite(&v, sizeof v, 1, o); }

/* Read a whole file into memory. Caller frees *data. */
static bool read_file(const char* path, uint8_t** data, size_t* size) {
    FILE* in = fopen(path, "rb");
    size_t cap = 1 << 20, len = 0, n;
    uint8_t* buf;
    if (!in) return false;
    buf = (uint8_t*)pf_xmalloc(cap);
    while ((n = fread(buf + len, 1, cap - len, in)) > 0) {
        len += n;
        if (len == cap) {
            uint8_t* bigger = (uint8_t*)realloc(buf, cap * 2);
            if (!bigger) { free(buf); fclose(in); pf_fatal("out of memory"); }
            buf = bigger;
            cap *= 2;
        }
    }
    fclose(in);
    *data = buf;
    *size = len;
    return true;
}

static bool load_bmp(const char* path, PfImage* out, char* err, size_t errLen) {
    uint8_t* f = NULL;
    size_t fsize = 0, stride, palStart;
    uint32_t offset, hdrSize, compression;
    int32_t w, h;
    uint16_t bpp;
    bool topDown, grayPal = true;
    uint8_t pal[1024];
    int c, x, y, i;

    if (!read_file(path, &f, &fsize)) { snprintf(err, errLen, "cannot open %s", path); return false; }
    if (fsize < 54 || f[0] != 'B' || f[1] != 'M') { free(f); snprintf(err, errLen, "not a BMP file"); return false; }
    offset = rd_u32(&f[10]);
    hdrSize = rd_u32(&f[14]);
    w = rd_i32(&f[18]);
    h = rd_i32(&f[22]);
    bpp = rd_u16(&f[28]);
    compression = rd_u32(&f[30]);
    if (compression != 0 && compression != 3) { free(f); snprintf(err, errLen, "compressed BMP not supported"); return false; }
    if (bpp != 8 && bpp != 24 && bpp != 32) { free(f); snprintf(err, errLen, "BMP must be 8, 24 or 32 bpp"); return false; }
    topDown = h < 0;
    h = abs(h);
    if (w <= 0 || h <= 0) { free(f); snprintf(err, errLen, "invalid BMP size"); return false; }
    stride = (((size_t)w * bpp + 31) / 32) * 4;
    if (offset + stride * (size_t)h > fsize) { free(f); snprintf(err, errLen, "truncated BMP file"); return false; }

    /* 8-bit: read palette; treat as gray if palette is a gray ramp. */
    memset(pal, 0, sizeof pal);
    if (bpp == 8) {
        palStart = 14 + (size_t)hdrSize;
        if (offset > palStart) {
            size_t end = palStart + 1024 < offset ? palStart + 1024 : offset;
            memcpy(pal, f + palStart, end - palStart);
        }
        for (i = 0; i < 256 && grayPal; ++i)
            grayPal = pal[4 * i] == pal[4 * i + 1] && pal[4 * i + 1] == pal[4 * i + 2];
    }
    c = (bpp == 8 && grayPal) ? 1 : 3;
    pf_image_init(out, w, h, c);
    for (y = 0; y < h; ++y) {
        const uint8_t* s = &f[offset + stride * (size_t)(topDown ? y : h - 1 - y)];
        uint8_t* d = pf_image_row(out, y);
        for (x = 0; x < w; ++x) {
            if (bpp == 8) {
                const uint8_t idx = s[x];
                if (c == 1) d[x] = pal[4 * idx];
                else { d[3 * x] = pal[4 * idx]; d[3 * x + 1] = pal[4 * idx + 1]; d[3 * x + 2] = pal[4 * idx + 2]; }
            } else {
                const uint8_t* p = s + (size_t)x * (bpp / 8);
                d[3 * x] = p[0]; d[3 * x + 1] = p[1]; d[3 * x + 2] = p[2];
            }
        }
    }
    free(f);
    return true;
}

static bool save_bmp(const char* path, const PfImage* img, char* err, size_t errLen) {
    FILE* o = fopen(path, "wb");
    const int bpp = img->channels == 1 ? 8 : 24;
    const uint32_t stride = (uint32_t)((((size_t)img->width * bpp + 31) / 32) * 4);
    const uint32_t palBytes = bpp == 8 ? 1024u : 0u;
    const uint32_t offset = 54 + palBytes;
    const uint32_t imgBytes = stride * (uint32_t)img->height;
    uint8_t* line;
    bool ok;
    int i, y;
    if (!o) { snprintf(err, errLen, "cannot write %s", path); return false; }
    fputc('B', o); fputc('M', o);
    wr_u32(o, offset + imgBytes); wr_u32(o, 0); wr_u32(o, offset);
    wr_u32(o, 40); wr_i32(o, img->width); wr_i32(o, img->height);
    wr_u16(o, 1); wr_u16(o, (uint16_t)bpp); wr_u32(o, 0);
    wr_u32(o, imgBytes); wr_i32(o, 2835); wr_i32(o, 2835);
    wr_u32(o, bpp == 8 ? 256u : 0u); wr_u32(o, 0);
    if (bpp == 8)
        for (i = 0; i < 256; ++i) { fputc(i, o); fputc(i, o); fputc(i, o); fputc(0, o); }
    line = (uint8_t*)pf_xcalloc(stride, 1);
    for (y = img->height - 1; y >= 0; --y) {
        memcpy(line, pf_image_row(img, y), pf_image_row_bytes(img));
        fwrite(line, 1, stride, o);
    }
    free(line);
    ok = !ferror(o);
    if (fclose(o) != 0) ok = false;
    if (!ok) snprintf(err, errLen, "cannot write %s", path);
    return ok;
}

/* ------------------------------------------------------------------ public */
bool pf_opencv_available(void) { return false; }

const char* pf_image_backend(void) { return "built-in (BMP, PPM/PGM)"; }

bool pf_load_image(const char* path, PfImage* out, char* err, size_t errLen) {
    char ext[16];
    lower_ext(path, ext, sizeof ext);
    if (!strcmp(ext, "bmp") || !strcmp(ext, "dib")) return load_bmp(path, out, err, errLen);
    if (!strcmp(ext, "ppm") || !strcmp(ext, "pgm") || !strcmp(ext, "pnm")) return load_pnm(path, out, err, errLen);
    snprintf(err, errLen, "format .%s is not supported by the engine; use .bmp/.ppm/.pgm "
                          "(the GUI converts other formats automatically)", ext);
    return false;
}

bool pf_save_image(const char* path, const PfImage* img, char* err, size_t errLen) {
    char ext[16];
    lower_ext(path, ext, sizeof ext);
    if (!strcmp(ext, "bmp")) return save_bmp(path, img, err, errLen);
    if (!strcmp(ext, "ppm") || !strcmp(ext, "pgm") || !strcmp(ext, "pnm")) return save_pnm(path, img, err, errLen);
    snprintf(err, errLen, "format .%s is not supported by the engine; use .bmp/.ppm/.pgm", ext);
    return false;
}

static int clamp255(int v) { return v < 0 ? 0 : (v > 255 ? 255 : v); }

void pf_generate_test_image(int width, int height, PfImage* out) {
    const double cx = width * 0.5, cy = height * 0.5;
    const int minWH = width < height ? width : height;
    const double scale = 1.0 / (minWH > 1 ? minWH : 1);
    const int wDiv = width - 1 > 1 ? width - 1 : 1;
    const int hDiv = height - 1 > 1 ? height - 1 : 1;
    int x, y;
    pf_image_init(out, width, height, 3);
    for (y = 0; y < height; ++y) {
        uint8_t* d = pf_image_row(out, y);
        for (x = 0; x < width; ++x) {
            const double dx = (x - cx) * scale, dy = (y - cy) * scale;
            const double r = sqrt(dx * dx + dy * dy);
            const double rings = 0.5 + 0.5 * sin(r * 60.0);
            /* cheap integer hash for deterministic texture / noise */
            uint32_t hsh = (uint32_t)x * 73856093u ^ (uint32_t)y * 19349663u;
            int noise, b, g, rr;
            int checker;
            hsh = (hsh ^ (hsh >> 13)) * 1274126177u;
            noise = (int)(hsh >> 27) - 16;
            checker = ((x / 64) + (y / 64)) % 2 == 0;
            b = (int)(255.0 * x / wDiv);
            g = (int)(255.0 * rings);
            rr = (int)(255.0 * y / hDiv) / (checker ? 1 : 2);
            d[3 * x]     = (uint8_t)clamp255(b + noise);
            d[3 * x + 1] = (uint8_t)clamp255(g + noise);
            d[3 * x + 2] = (uint8_t)clamp255(rr + noise);
        }
    }
}
