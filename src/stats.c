/* PixelFlow - stats.c */
#include "pixelflow/stats.h"

#include <math.h>
#include <string.h>

void pf_stats_init(PfImageStats* s) {
    memset(s, 0, sizeof *s);
    s->minValue = 255;
    s->maxValue = 0;
}

double pf_stats_mean(const PfImageStats* s) {
    return s->pixelCount ? (double)s->sum / (double)s->pixelCount : 0.0;
}

double pf_stats_stddev(const PfImageStats* s) {
    double m, v;
    if (!s->pixelCount) return 0.0;
    m = pf_stats_mean(s);
    v = (double)s->sumSq / (double)s->pixelCount - m * m;
    return v > 0.0 ? sqrt(v) : 0.0;
}

double pf_stats_bright_ratio(const PfImageStats* s) {
    return s->pixelCount ? (double)s->brightCount / (double)s->pixelCount : 0.0;
}

void pf_merge_stats(PfImageStats* into, const PfImageStats* part) {
    int i;
    into->pixelCount += part->pixelCount;
    into->sum += part->sum;
    into->sumSq += part->sumSq;
    into->brightCount += part->brightCount;
    if (part->minValue < into->minValue) into->minValue = part->minValue;
    if (part->maxValue > into->maxValue) into->maxValue = part->maxValue;
    for (i = 0; i < 256; ++i) into->histogram[i] += part->histogram[i];
}

/* Accumulate one row into thread-local partials. */
static void accumulate_row(const PfImage* img, int y, long long* sum, long long* sumSq, long long* bright,
                           int* mn, int* mx, long long* hist) {
    const uint8_t* p = pf_image_row(img, y);
    const int w = img->width, c = img->channels;
    int x;
    for (x = 0; x < w; ++x) {
        const int v = (c == 1) ? p[x] : pf_luminance(p + 3 * x);
        *sum += v;
        *sumSq += (long long)v * v;
        *bright += (v >= PF_BRIGHT_THRESHOLD) ? 1 : 0;
        if (v < *mn) *mn = v;
        if (v > *mx) *mx = v;
        ++hist[v];
    }
}

void pf_compute_stats(const PfImage* img, int rowBegin, int rowEnd, const PfExecConfig* cfg, PfImageStats* out) {
    PfImageStats st;
    const int n = rowEnd - rowBegin;
    long long sum = 0, sumSq = 0, bright = 0;
    int i, mn, mx;

    pf_stats_init(&st);
    st.pixelCount = (long long)n * img->width;

#ifdef _OPENMP
    if (cfg->threads > 1) {
        const int t = cfg->threads;
#pragma omp parallel num_threads(t)
        {
            /* Thread-private partial results (no sharing -> no races). */
            long long hist[256] = {0};
            int tmn = 255, tmx = 0, b, row;

            /* OpenMP REDUCTION: each thread gets private copies of sum/sumSq/bright,
             * which the runtime adds together at the end of the loop. */
#pragma omp for schedule(static) reduction(+ : sum, sumSq, bright)
            for (row = 0; row < n; ++row)
                accumulate_row(img, rowBegin + row, &sum, &sumSq, &bright, &tmn, &tmx, hist);

            /* THREAD SYNCHRONISATION: min / max / histogram are merged one thread
             * at a time (OpenMP 2.0 has no min/max/array reduction clauses). */
#pragma omp critical(pixelflow_stats_merge)
            {
                if (tmn < st.minValue) st.minValue = tmn;
                if (tmx > st.maxValue) st.maxValue = tmx;
                for (b = 0; b < 256; ++b) st.histogram[b] += hist[b];
            }
        }
        st.sum = sum;
        st.sumSq = sumSq;
        st.brightCount = bright;
        if (n == 0) { st.minValue = 255; st.maxValue = 0; }
        *out = st;
        return;
    }
#else
    (void)cfg;
#endif

    mn = 255;
    mx = 0;
    for (i = 0; i < n; ++i) accumulate_row(img, rowBegin + i, &sum, &sumSq, &bright, &mn, &mx, st.histogram);
    st.sum = sum;
    st.sumSq = sumSq;
    st.brightCount = bright;
    st.minValue = mn;
    st.maxValue = mx;
    *out = st;
}
