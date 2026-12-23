/* PixelFlow - filters.c
 * Each filter is split into a per-row worker function plus a small context
 * struct with its arguments; pf_parallel_rows() then spreads the rows over
 * the OpenMP threads (or runs them in order for the sequential path). */
#include "pixelflow/filters.h"

#include <ctype.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ------------------------------------------------------------------ helpers */
static uint8_t clamp_byte_i(int v) {
    return (uint8_t)(v < 0 ? 0 : (v > 255 ? 255 : v));
}

static uint8_t clamp_byte_f(float v) {
    v += 0.5f;
    return (uint8_t)(v < 0.f ? 0.f : (v > 255.f ? 255.f : v));
}

static int clamp_int(int v, int lo, int hi) { return v < lo ? lo : (v > hi ? hi : v); }

/* xmap[j] = clamp(j - r, 0, w - 1) for j in [0, w + 2r): replicate-border column
 * lookup. Caller frees the result. */
static int* make_column_map(int w, int r) {
    const int n = w + 2 * r;
    int* m = (int*)pf_xmalloc((size_t)n * sizeof(int));
    int j;
    for (j = 0; j < n; ++j) m[j] = clamp_int(j - r, 0, w - 1);
    return m;
}

/* Normalised 2-D Gaussian weights for a k x k kernel (sigma chosen like OpenCV).
 * Caller frees the result. */
static float* gaussian_kernel(int k) {
    const double sigma = 0.3 * ((k - 1) * 0.5 - 1.0) + 0.8;
    const int r = k / 2;
    double g[PF_MAX_BLUR];
    double s = 0.0;
    float* w = (float*)pf_xmalloc((size_t)k * (size_t)k * sizeof(float));
    int i, x, y;
    for (i = 0; i < k; ++i) {
        const double d = i - r;
        g[i] = exp(-(d * d) / (2.0 * sigma * sigma));
        s += g[i];
    }
    for (y = 0; y < k; ++y)
        for (x = 0; x < k; ++x)
            w[(size_t)y * k + x] = (float)((g[y] / s) * (g[x] / s));
    return w;
}

/* Arguments shared by every filter's row worker. */
typedef struct FilterCtx {
    const PfImage* src;
    PfImage* dst;
    int rowBegin;      /* src row that becomes dst row 0 */
    int k;             /* blur: kernel size */
    const float* wts;  /* blur: k*k Gaussian weights */
    const int* xmap;   /* stencils: clamped column lookup */
    const int* kern;   /* 3x3 convolution: kernel */
    int bias;          /* 3x3 convolution: bias */
} FilterCtx;

/* ---------------------------------------------------------------- point ops */
static void grayscale_copy_row(int i, void* vctx) { /* 1-channel input: plain copy */
    const FilterCtx* c = (const FilterCtx*)vctx;
    memcpy(pf_image_row(c->dst, i), pf_image_row(c->src, c->rowBegin + i), (size_t)c->src->width);
}

static void grayscale_row(int i, void* vctx) {
    const FilterCtx* c = (const FilterCtx*)vctx;
    const uint8_t* s = pf_image_row(c->src, c->rowBegin + i);
    uint8_t* d = pf_image_row(c->dst, i);
    const int w = c->src->width;
    int x;
    for (x = 0; x < w; ++x) d[x] = pf_luminance(s + 3 * x);
}

static void invert_row(int i, void* vctx) {
    const FilterCtx* c = (const FilterCtx*)vctx;
    const uint8_t* s = pf_image_row(c->src, c->rowBegin + i);
    uint8_t* d = pf_image_row(c->dst, i);
    const size_t rb = pf_image_row_bytes(c->src);
    size_t x;
    for (x = 0; x < rb; ++x) d[x] = (uint8_t)(255 - s[x]);
}

/* ------------------------------------------------------------- stencil ops */
static void gaussian_blur_row(int i, void* vctx) {
    const FilterCtx* c = (const FilterCtx*)vctx;
    const int k = c->k, r = k / 2, w = c->src->width, ch_n = c->src->channels, last = c->src->height - 1;
    const int y = c->rowBegin + i;
    const uint8_t* rows[PF_MAX_BLUR];
    uint8_t* d = pf_image_row(c->dst, i);
    float acc[4];
    int ky, kx, x, ch;
    for (ky = 0; ky < k; ++ky) rows[ky] = pf_image_row(c->src, clamp_int(y + ky - r, 0, last));
    for (x = 0; x < w; ++x) {
        for (ch = 0; ch < ch_n; ++ch) acc[ch] = 0.f;
        for (ky = 0; ky < k; ++ky) {
            const uint8_t* srow = rows[ky];
            const float* wr = &c->wts[(size_t)ky * k];
            for (kx = 0; kx < k; ++kx) {
                const uint8_t* p = srow + (size_t)c->xmap[x + kx] * ch_n;
                const float wv = wr[kx];
                for (ch = 0; ch < ch_n; ++ch) acc[ch] += wv * p[ch];
            }
        }
        for (ch = 0; ch < ch_n; ++ch) d[(size_t)x * ch_n + ch] = clamp_byte_f(acc[ch]);
    }
}

static void gaussian_blur(const PfImage* src, PfImage* dst, int rowBegin, int k, const PfExecConfig* cfg) {
    FilterCtx c;
    float* wts = gaussian_kernel(k);
    int* xmap = make_column_map(src->width, k / 2);
    memset(&c, 0, sizeof c);
    c.src = src; c.dst = dst; c.rowBegin = rowBegin; c.k = k; c.wts = wts; c.xmap = xmap;
    pf_parallel_rows(dst->height, cfg, gaussian_blur_row, &c);
    free(wts);
    free(xmap);
}

/* Generic 3x3 integer convolution (used by sharpen and emboss). */
static void convolve3x3_row(int i, void* vctx) {
    const FilterCtx* c = (const FilterCtx*)vctx;
    const int w = c->src->width, ch_n = c->src->channels, last = c->src->height - 1;
    const int y = c->rowBegin + i;
    const uint8_t* rows[3];
    uint8_t* d = pf_image_row(c->dst, i);
    int x, ch, ky, kx;
    rows[0] = pf_image_row(c->src, clamp_int(y - 1, 0, last));
    rows[1] = pf_image_row(c->src, y);
    rows[2] = pf_image_row(c->src, clamp_int(y + 1, 0, last));
    for (x = 0; x < w; ++x) {
        for (ch = 0; ch < ch_n; ++ch) {
            int acc = c->bias;
            for (ky = 0; ky < 3; ++ky)
                for (kx = 0; kx < 3; ++kx)
                    acc += c->kern[ky * 3 + kx] * rows[ky][(size_t)c->xmap[x + kx] * ch_n + ch];
            d[(size_t)x * ch_n + ch] = clamp_byte_i(acc);
        }
    }
}

static void convolve3x3(const PfImage* src, PfImage* dst, int rowBegin, const int kern[9], int bias,
                        const PfExecConfig* cfg) {
    FilterCtx c;
    int* xmap = make_column_map(src->width, 1);
    memset(&c, 0, sizeof c);
    c.src = src; c.dst = dst; c.rowBegin = rowBegin; c.xmap = xmap; c.kern = kern; c.bias = bias;
    pf_parallel_rows(dst->height, cfg, convolve3x3_row, &c);
    free(xmap);
}

/* Sobel gradient magnitude on luminance -> 1-channel edge map. */
static void sobel_edge_row(int i, void* vctx) {
    const FilterCtx* c = (const FilterCtx*)vctx;
    const int w = c->src->width, ch_n = c->src->channels, last = c->src->height - 1;
    const int y = c->rowBegin + i;
    const uint8_t* rows[3];
    uint8_t* d = pf_image_row(c->dst, i);
    int lum[3][3];
    int x, ky, kx;
    rows[0] = pf_image_row(c->src, clamp_int(y - 1, 0, last));
    rows[1] = pf_image_row(c->src, y);
    rows[2] = pf_image_row(c->src, clamp_int(y + 1, 0, last));
    for (x = 0; x < w; ++x) {
        int gx, gy;
        for (ky = 0; ky < 3; ++ky)
            for (kx = 0; kx < 3; ++kx) {
                const uint8_t* p = rows[ky] + (size_t)c->xmap[x + kx] * ch_n;
                lum[ky][kx] = (ch_n == 1) ? p[0] : pf_luminance(p);
            }
        gx = (lum[0][2] + 2 * lum[1][2] + lum[2][2]) - (lum[0][0] + 2 * lum[1][0] + lum[2][0]);
        gy = (lum[2][0] + 2 * lum[2][1] + lum[2][2]) - (lum[0][0] + 2 * lum[0][1] + lum[0][2]);
        d[x] = clamp_byte_f(sqrtf((float)(gx * gx + gy * gy)));
    }
}

static void sobel_edge(const PfImage* src, PfImage* dst, int rowBegin, const PfExecConfig* cfg) {
    FilterCtx c;
    int* xmap = make_column_map(src->width, 1);
    memset(&c, 0, sizeof c);
    c.src = src; c.dst = dst; c.rowBegin = rowBegin; c.xmap = xmap;
    pf_parallel_rows(dst->height, cfg, sobel_edge_row, &c);
    free(xmap);
}

static const int kSharpen[9] = {0, -1, 0, -1, 5, -1, 0, -1, 0};
static const int kEmboss[9]  = {-2, -1, 0, -1, 1, 1, 0, 1, 2};

/* ------------------------------------------------------------------ public */
void pf_pipeline_free(PfPipeline* p) {
    free(p->items);
    p->items = NULL;
    p->count = p->capacity = 0;
}

static void pipeline_push(PfPipeline* p, PfFilterSpec f) {
    if (p->count == p->capacity) {
        const int cap = p->capacity ? 2 * p->capacity : 8;
        PfFilterSpec* items = (PfFilterSpec*)realloc(p->items, (size_t)cap * sizeof(PfFilterSpec));
        if (!items) pf_fatal("out of memory");
        p->items = items;
        p->capacity = cap;
    }
    p->items[p->count++] = f;
}

void pf_filter_name(const PfFilterSpec* f, char* buf, size_t bufLen) {
    switch (f->type) {
        case PF_FILTER_GRAYSCALE: snprintf(buf, bufLen, "grayscale"); return;
        case PF_FILTER_BLUR:      snprintf(buf, bufLen, "blur%d", f->kernelSize); return;
        case PF_FILTER_SHARPEN:   snprintf(buf, bufLen, "sharpen"); return;
        case PF_FILTER_EDGE:      snprintf(buf, bufLen, "edge"); return;
        case PF_FILTER_INVERT:    snprintf(buf, bufLen, "invert"); return;
        case PF_FILTER_EMBOSS:    snprintf(buf, bufLen, "emboss"); return;
    }
    snprintf(buf, bufLen, "?");
}

void pf_pipeline_name(const PfPipeline* p, char* buf, size_t bufLen) {
    size_t used = 0;
    int i;
    if (bufLen == 0) return;
    buf[0] = '\0';
    for (i = 0; i < p->count; ++i) {
        char name[32];
        int n;
        pf_filter_name(&p->items[i], name, sizeof name);
        n = snprintf(buf + used, bufLen - used, "%s%s", i ? "," : "", name);
        if (n < 0 || (size_t)n >= bufLen - used) break; /* truncated */
        used += (size_t)n;
    }
}

bool pf_parse_pipeline(const char* text, int blurSize, PfPipeline* out, char* err, size_t errLen) {
    const char* s = text;
    out->count = 0;
    if (blurSize < 3 || blurSize % 2 == 0 || blurSize > PF_MAX_BLUR) {
        snprintf(err, errLen, "blur kernel size must be odd and in [3, 31]");
        return false;
    }
    for (;;) {
        /* Next comma-separated token, with spaces removed and lower-cased. */
        char tok[64];
        size_t len = 0;
        PfFilterSpec f;
        while (*s && *s != ',') {
            const unsigned char ch = (unsigned char)*s++;
            if (!isspace(ch) && len + 1 < sizeof tok) tok[len++] = (char)tolower(ch);
        }
        tok[len] = '\0';

        if (len > 0) {
            f.type = PF_FILTER_GRAYSCALE;
            f.kernelSize = 5;
            if (!strcmp(tok, "grayscale") || !strcmp(tok, "gray") || !strcmp(tok, "grey")) f.type = PF_FILTER_GRAYSCALE;
            else if (!strcmp(tok, "blur") || !strcmp(tok, "gaussian")) { f.type = PF_FILTER_BLUR; f.kernelSize = blurSize; }
            else if (!strcmp(tok, "sharpen")) f.type = PF_FILTER_SHARPEN;
            else if (!strcmp(tok, "edge") || !strcmp(tok, "sobel")) f.type = PF_FILTER_EDGE;
            else if (!strcmp(tok, "invert")) f.type = PF_FILTER_INVERT;
            else if (!strcmp(tok, "emboss")) f.type = PF_FILTER_EMBOSS;
            else {
                snprintf(err, errLen, "unknown filter '%s' (valid: grayscale, blur, sharpen, edge, invert, emboss)", tok);
                return false;
            }
            pipeline_push(out, f);
        }
        if (*s == '\0') break;
        ++s; /* skip the comma */
    }
    if (out->count == 0) { snprintf(err, errLen, "no filters given"); return false; }
    return true;
}

int pf_filter_radius(const PfFilterSpec* f) {
    switch (f->type) {
        case PF_FILTER_BLUR:    return f->kernelSize / 2;
        case PF_FILTER_SHARPEN:
        case PF_FILTER_EDGE:
        case PF_FILTER_EMBOSS:  return 1;
        default:                return 0;
    }
}

int pf_pipeline_max_radius(const PfPipeline* p) {
    int r = 0, i;
    for (i = 0; i < p->count; ++i) {
        const int fr = pf_filter_radius(&p->items[i]);
        if (fr > r) r = fr;
    }
    return r;
}

int pf_filter_output_channels(const PfFilterSpec* f, int inChannels) {
    return (f->type == PF_FILTER_GRAYSCALE || f->type == PF_FILTER_EDGE) ? 1 : inChannels;
}

void pf_apply_filter(const PfFilterSpec* f, const PfImage* src, PfImage* dst, int rowBegin, int rowEnd,
                     const PfExecConfig* cfg) {
    FilterCtx c;
    pf_image_init(dst, src->width, rowEnd - rowBegin, pf_filter_output_channels(f, src->channels));
    memset(&c, 0, sizeof c);
    c.src = src; c.dst = dst; c.rowBegin = rowBegin;
    switch (f->type) {
        case PF_FILTER_GRAYSCALE:
            pf_parallel_rows(dst->height, cfg, src->channels == 1 ? grayscale_copy_row : grayscale_row, &c);
            break;
        case PF_FILTER_INVERT:  pf_parallel_rows(dst->height, cfg, invert_row, &c); break;
        case PF_FILTER_BLUR:    gaussian_blur(src, dst, rowBegin, f->kernelSize, cfg); break;
        case PF_FILTER_SHARPEN: convolve3x3(src, dst, rowBegin, kSharpen, 0, cfg); break;
        case PF_FILTER_EMBOSS:  convolve3x3(src, dst, rowBegin, kEmboss, 0, cfg); break;
        case PF_FILTER_EDGE:    sobel_edge(src, dst, rowBegin, cfg); break;
    }
}

void pf_apply_pipeline(const PfPipeline* p, const PfImage* input, const PfExecConfig* cfg, PfImage* out) {
    PfImage cur = PF_IMAGE_EMPTY;
    const PfImage* src = input;
    int i;
    for (i = 0; i < p->count; ++i) {
        PfImage next = PF_IMAGE_EMPTY;
        pf_apply_filter(&p->items[i], src, &next, 0, src->height, cfg);
        pf_image_move(&cur, &next);
        src = &cur;
    }
    if (p->count == 0) { /* empty pipeline: copy of the input */
        pf_image_init(&cur, input->width, input->height, input->channels);
        memcpy(cur.data, input->data, pf_image_bytes(input));
    }
    pf_image_move(out, &cur);
}
