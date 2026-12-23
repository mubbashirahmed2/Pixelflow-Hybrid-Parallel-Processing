/* PixelFlow - report.c */
#include "pixelflow/report.h"

#include <stdio.h>
#include <string.h>

#include "pixelflow/image_io.h"

#ifdef PIXELFLOW_HAVE_MPI
#include <mpi.h>
#endif

/* Write s into out as a JSON string body (without the quotes). */
static void json_escape(const char* s, char* out, size_t outLen) {
    size_t o = 0;
    if (outLen == 0) return;
    for (; *s; ++s) {
        char tmp[8];
        const char* piece = tmp;
        const unsigned char c = (unsigned char)*s;
        switch (c) {
            case '"':  piece = "\\\""; break;
            case '\\': piece = "\\\\"; break;
            case '\n': piece = "\\n"; break;
            case '\t': piece = "\\t"; break;
            default:
                if (c < 0x20) snprintf(tmp, sizeof tmp, "\\u%04x", c);
                else { tmp[0] = (char)c; tmp[1] = '\0'; }
        }
        {
            const size_t n = strlen(piece);
            if (o + n + 1 > outLen) break;
            memcpy(out + o, piece, n);
            o += n;
        }
    }
    out[o] = '\0';
}

static void fput_json_string(FILE* f, const char* s) {
    static char buf[4 * PF_TEXT_LEN + 16];
    json_escape(s, buf, sizeof buf);
    fprintf(f, "\"%s\"", buf);
}

static double mean_of(const double* v, int n) {
    double s = 0.0;
    int i;
    if (n <= 0) return 0.0;
    for (i = 0; i < n; ++i) s += v[i];
    return s / (double)n;
}

static double imbalance(const double* perRank, int n) {
    double mx, avg;
    int i;
    if (n < 2) return 1.0;
    mx = perRank[0];
    for (i = 1; i < n; ++i) if (perRank[i] > mx) mx = perRank[i];
    avg = mean_of(perRank, n);
    return avg > 0 ? mx / avg : 1.0;
}

void pf_build_info_json(char* buf, size_t bufLen) {
    char backend[128];
    json_escape(pf_image_backend(), backend, sizeof backend);
    snprintf(buf, bufLen,
             "{\"name\":\"PixelFlow\",\"version\":\"%s\""
             ",\"openmp\":%s"
             ",\"mpi\":%s"
             ",\"opencv\":%s"
             ",\"image_backend\":\"%s\""
             ",\"hardware_threads\":%d"
             ",\"filters\":[\"grayscale\",\"blur\",\"sharpen\",\"edge\",\"invert\",\"emboss\"]"
             ",\"modes\":[\"seq\",\"omp\",\"mpi\",\"hybrid\"]}",
             PIXELFLOW_VERSION, pf_openmp_available() ? "true" : "false", pf_mpi_available() ? "true" : "false",
             pf_opencv_available() ? "true" : "false", backend, pf_hardware_threads());
}

void pf_print_report(const PfRunInfo* in) {
    const PfTimings* t = &in->best.timings;
    const PfImageStats* s = &in->best.stats;
    const int workers = in->processes * in->cfg.threads;
    char line[65];
    int i;
    memset(line, '-', 64);
    line[64] = '\0';

    printf("\n%s\n  PixelFlow %s  |  Hybrid Parallel & Distributed Image Processing\n%s\n",
           line, PIXELFLOW_VERSION, line);
    printf("  Mode        : %s\n", pf_mode_name(in->mode));
    printf("  Processes   : %d   x   Threads/process: %d   (= %d workers)\n", in->processes, in->cfg.threads, workers);
    printf("  Schedule    : %s\n", pf_schedule_name(in->cfg.schedule));
    printf("  Image       : %s  (%d x %d, %d ch -> %d ch, %.1f MPixel)\n", in->input, in->width,
           in->height, in->channelsIn, in->channelsOut, in->width * (double)in->height / 1e6);
    printf("  Pipeline    : %s\n", in->pipeline);
    printf("%s\n  TIMING (best of %d run%s)\n", line, in->repeats, in->repeats > 1 ? "s" : "");
    printf("  Total processing time  : %10.3f ms   (mean %.3f ms)\n", t->totalMs, mean_of(in->runTotalsMs, in->runCount));
    printf("    Filter computation   : %10.3f ms\n", t->computeMs);
    printf("    Statistics (reduce)  : %10.3f ms\n", t->statsMs);
    if (pf_is_distributed(in->mode)) {
        printf("    MPI scatter          : %10.3f ms\n", t->scatterMs);
        printf("    MPI halo exchange    : %10.3f ms\n", t->haloMs);
        printf("    MPI reduce           : %10.3f ms\n", t->reduceMs);
        printf("    MPI gather           : %10.3f ms\n", t->gatherMs);
        printf("    Communication share  : %10.1f %%\n", t->totalMs > 0 ? 100.0 * pf_timings_comm_ms(t) / t->totalMs : 0.0);
        printf("    Data communicated    : %10.2f MB\n", in->best.bytesCommunicated / 1048576.0);
        printf("    Load imbalance       : %10.3f   (max/avg compute per rank; 1.0 = perfect)\n",
               imbalance(in->best.computeMsPerRank, in->best.ranks));
        printf("    Rows per rank        :");
        if (in->best.rowsPerRank)
            for (i = 0; i < in->best.ranks; ++i) printf(" %d", in->best.rowsPerRank[i]);
        printf("\n");
    }
    printf("  Throughput             : %10.2f MPixel/s\n",
           t->totalMs > 0 ? in->width * (double)in->height / 1e3 / t->totalMs : 0.0);
    if (in->loadMs > 0) printf("  Image load (not timed) : %10.3f ms\n", in->loadMs);
    if (in->saveMs > 0) printf("  Image save (not timed) : %10.3f ms\n", in->saveMs);

    printf("%s\n  IMAGE STATISTICS (computed with reduction)\n", line);
    printf("  Pixels processed : %lld\n", s->pixelCount);
    printf("  Total intensity  : %lld\n", s->sum);
    printf("  Mean / Std-dev   : %.3f / %.3f\n", pf_stats_mean(s), pf_stats_stddev(s));
    printf("  Min / Max        : %d / %d\n", s->minValue, s->maxValue);
    printf("  Bright pixels    : %lld (%.2f %% >= %d)\n", s->brightCount, 100.0 * pf_stats_bright_ratio(s),
           PF_BRIGHT_THRESHOLD);

    if (in->verified) {
        printf("%s\n  VERIFICATION vs sequential reference\n", line);
        printf("  Output image     : %s (max pixel difference %d)\n", in->verifyPassed ? "IDENTICAL" : "MISMATCH",
               in->maxPixelDiff);
        printf("  Statistics       : %s\n", in->statsMatch ? "IDENTICAL" : "MISMATCH");
        if (in->baselineMs > 0 && t->totalMs > 0) {
            const double sp = in->baselineMs / t->totalMs;
            printf("  Sequential time  : %10.3f ms\n", in->baselineMs);
            printf("  Speedup          : %10.3f x\n", sp);
            printf("  Efficiency       : %10.1f %%  (speedup / %d workers)\n", 100.0 * sp / workers, workers);
        }
    }
    if (in->output[0]) printf("%s\n  Output saved to  : %s\n", line, in->output);
    printf("%s\n", line);
    fflush(stdout);
}

bool pf_write_json_report(const char* path, const PfRunInfo* in, char* err, size_t errLen) {
    FILE* o = fopen(path, "w");
    const PfTimings* t = &in->best.timings;
    const PfImageStats* s = &in->best.stats;
    const int workers = in->processes * in->cfg.threads;
    const double speedup = in->verified && t->totalMs > 0 ? in->baselineMs / t->totalMs : 0.0;
    char build[1024];
    bool ok;
    int i;
    if (!o) { snprintf(err, errLen, "cannot write report %s", path); return false; }
    pf_build_info_json(build, sizeof build);

    fprintf(o, "{\n");
    fprintf(o, "  \"build\": %s,\n", build);
    fprintf(o, "  \"mode\": \"%s\",\n", pf_mode_name(in->mode));
    fprintf(o, "  \"processes\": %d,\n", in->processes);
    fprintf(o, "  \"threads\": %d,\n", in->cfg.threads);
    fprintf(o, "  \"workers\": %d,\n", workers);
    fprintf(o, "  \"schedule\": \"%s\",\n", pf_schedule_name(in->cfg.schedule));
    fprintf(o, "  \"input\": ");    fput_json_string(o, in->input);    fprintf(o, ",\n");
    fprintf(o, "  \"output\": ");   fput_json_string(o, in->output);   fprintf(o, ",\n");
    fprintf(o, "  \"pipeline\": "); fput_json_string(o, in->pipeline); fprintf(o, ",\n");
    fprintf(o, "  \"width\": %d, \"height\": %d,\n", in->width, in->height);
    fprintf(o, "  \"channels_in\": %d, \"channels_out\": %d,\n", in->channelsIn, in->channelsOut);
    fprintf(o, "  \"repeats\": %d,\n", in->repeats);
    fprintf(o, "  \"timings_ms\": {\"total\": %.4f, \"total_mean\": %.4f, \"compute\": %.4f, \"stats\": %.4f"
               ", \"scatter\": %.4f, \"halo\": %.4f, \"reduce\": %.4f, \"gather\": %.4f"
               ", \"communication\": %.4f, \"load\": %.4f, \"save\": %.4f},\n",
            t->totalMs, mean_of(in->runTotalsMs, in->runCount), t->computeMs, t->statsMs, t->scatterMs, t->haloMs,
            t->reduceMs, t->gatherMs, pf_timings_comm_ms(t), in->loadMs, in->saveMs);
    fprintf(o, "  \"run_totals_ms\": [");
    for (i = 0; i < in->runCount; ++i) fprintf(o, "%s%.4f", i ? ", " : "", in->runTotalsMs[i]);
    fprintf(o, "],\n");
    fprintf(o, "  \"throughput_mpix_s\": %.4f,\n",
            t->totalMs > 0 ? in->width * (double)in->height / 1e3 / t->totalMs : 0.0);
    fprintf(o, "  \"bytes_communicated\": %lld,\n", in->best.bytesCommunicated);
    fprintf(o, "  \"rows_per_rank\": [");
    if (in->best.rowsPerRank)
        for (i = 0; i < in->best.ranks; ++i) fprintf(o, "%s%d", i ? ", " : "", in->best.rowsPerRank[i]);
    fprintf(o, "],\n  \"compute_ms_per_rank\": [");
    if (in->best.computeMsPerRank)
        for (i = 0; i < in->best.ranks; ++i) fprintf(o, "%s%.4f", i ? ", " : "", in->best.computeMsPerRank[i]);
    fprintf(o, "],\n");
    fprintf(o, "  \"load_imbalance\": %.4f,\n", imbalance(in->best.computeMsPerRank, in->best.ranks));
    fprintf(o, "  \"stats\": {\"pixels\": %lld, \"sum\": %lld, \"mean\": %.4f, \"stddev\": %.4f, \"min\": %d, \"max\": %d"
               ", \"bright_pixels\": %lld, \"bright_ratio\": %.6f,\n            \"histogram\": [",
            s->pixelCount, s->sum, pf_stats_mean(s), pf_stats_stddev(s), s->minValue, s->maxValue,
            s->brightCount, pf_stats_bright_ratio(s));
    for (i = 0; i < 256; ++i) fprintf(o, "%s%lld", i ? "," : "", s->histogram[i]);
    fprintf(o, "]},\n");
    fprintf(o, "  \"verification\": {\"performed\": %s, \"image_identical\": %s, \"max_pixel_diff\": %d"
               ", \"stats_identical\": %s, \"sequential_ms\": %.4f, \"speedup\": %.4f, \"efficiency\": %.4f}\n",
            in->verified ? "true" : "false", in->verifyPassed ? "true" : "false", in->maxPixelDiff,
            in->statsMatch ? "true" : "false", in->baselineMs, speedup,
            in->verified && t->totalMs > 0 ? in->baselineMs / t->totalMs / workers : 0.0);
    fprintf(o, "}\n");

    ok = !ferror(o);
    if (fclose(o) != 0) ok = false;
    if (!ok) snprintf(err, errLen, "cannot write report %s", path);
    return ok;
}
