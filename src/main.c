/* PixelFlow - Hybrid Parallel and Distributed Image Processing System
 * main.c : command-line front end.
 *
 *   pixelflow -i photo.bmp -o out.bmp -m omp -t 4 -f grayscale,blur,edge --verify
 *   mpiexec -n 4 pixelflow -g 4096x4096 -m mpi --verify
 *   mpiexec -n 2 pixelflow -g 4096x4096 -m hybrid -t 2 --report r.json */

#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "pixelflow/engine.h"
#include "pixelflow/filters.h"
#include "pixelflow/image_io.h"
#include "pixelflow/report.h"

#ifdef PIXELFLOW_HAVE_MPI
#include <mpi.h>
#endif

#define ERR_LEN 1024

typedef struct Options {
    const char* input;
    const char* output;
    const char* report;
    const char* generate;
    const char* filters;
    const char* mode;
    const char* schedule;
    int threads; /* 0 = auto */
    int blurSize;
    int chunk;
    int repeat;
    int warmup;
    bool verify;
    bool quiet;
    bool info;
    bool help;
} Options;

static void options_default(Options* o) {
    memset(o, 0, sizeof *o);
    o->input = o->output = o->report = o->generate = "";
    o->filters = "grayscale,blur,sharpen,edge";
    o->mode = "seq";
    o->schedule = "static";
    o->blurSize = 5;
    o->chunk = 8;
    o->repeat = 1;
}

static void print_usage(void) {
    printf(
        "PixelFlow %s - Hybrid Parallel and Distributed Image Processing System\n\n"
        "Usage:\n"
        "  pixelflow [options]                       (seq / omp modes)\n"
        "  mpiexec -n <P> pixelflow [options]        (mpi / hybrid modes)\n\n"
        "Input / output:\n"
        "  -i, --input <path>       input image (%s)\n"
        "  -g, --generate <WxH>     use a synthetic test image instead, e.g. 4096x4096\n"
        "  -o, --output <path>      save the processed image\n"
        "      --report <path>      write a JSON report (timings, stats, verification)\n\n"
        "Processing:\n"
        "  -f, --filters <list>     comma-separated pipeline, applied in order\n"
        "                           grayscale, blur, sharpen, edge, invert, emboss\n"
        "                           (default: grayscale,blur,sharpen,edge)\n"
        "  -k, --blur-size <k>      Gaussian kernel size, odd 3..31 (default 5)\n\n"
        "Parallel execution:\n"
        "  -m, --mode <mode>        seq | omp | mpi | hybrid (default seq)\n"
        "  -t, --threads <n>        OpenMP threads per process (omp/hybrid; default = cores / processes)\n"
        "  -s, --schedule <s>       OpenMP schedule: static | dynamic | guided (default static)\n"
        "      --chunk <n>          rows per chunk for dynamic schedule (default 8)\n\n"
        "Benchmarking:\n"
        "  -r, --repeat <n>         timed repetitions, best is reported (default 1)\n"
        "  -w, --warmup <n>         untimed warm-up runs (default 0)\n"
        "      --verify             compare with a sequential reference; report speedup & efficiency\n"
        "  -q, --quiet              print nothing but errors\n"
        "      --info               print build capabilities as JSON and exit\n"
        "  -h, --help               show this help\n",
        PIXELFLOW_VERSION, pf_image_backend());
}

static bool parse_int(const char* s, int* out) {
    char* end = NULL;
    const long v = strtol(s, &end, 10);
    if (!end || *end != '\0') return false;
    *out = (int)v;
    return true;
}

static bool is_opt(const char* a, const char* shortName, const char* longName) {
    return (shortName && strcmp(a, shortName) == 0) || strcmp(a, longName) == 0;
}

static bool parse_args(int argc, char** argv, Options* o, char* err, size_t errLen) {
    int i;
    for (i = 1; i < argc; ++i) {
        const char* a = argv[i];
        const char** strDst = NULL; /* option that takes a text value */
        int* intDst = NULL;         /* option that takes a number */
        const char* name = NULL;

        if (is_opt(a, "-h", "--help")) o->help = true;
        else if (is_opt(a, NULL, "--info")) o->info = true;
        else if (is_opt(a, NULL, "--verify")) o->verify = true;
        else if (is_opt(a, "-q", "--quiet")) o->quiet = true;
        else if (is_opt(a, "-i", "--input"))      { strDst = &o->input;    name = "--input"; }
        else if (is_opt(a, "-g", "--generate"))   { strDst = &o->generate; name = "--generate"; }
        else if (is_opt(a, "-o", "--output"))     { strDst = &o->output;   name = "--output"; }
        else if (is_opt(a, NULL, "--report"))     { strDst = &o->report;   name = "--report"; }
        else if (is_opt(a, "-f", "--filters"))    { strDst = &o->filters;  name = "--filters"; }
        else if (is_opt(a, "-m", "--mode"))       { strDst = &o->mode;     name = "--mode"; }
        else if (is_opt(a, "-s", "--schedule"))   { strDst = &o->schedule; name = "--schedule"; }
        else if (is_opt(a, "-t", "--threads"))    { intDst = &o->threads;  name = "--threads"; }
        else if (is_opt(a, "-k", "--blur-size"))  { intDst = &o->blurSize; name = "--blur-size"; }
        else if (is_opt(a, NULL, "--chunk"))      { intDst = &o->chunk;    name = "--chunk"; }
        else if (is_opt(a, "-r", "--repeat"))     { intDst = &o->repeat;   name = "--repeat"; }
        else if (is_opt(a, "-w", "--warmup"))     { intDst = &o->warmup;   name = "--warmup"; }
        else { snprintf(err, errLen, "unknown option '%s' (see --help)", a); return false; }

        if (strDst || intDst) {
            const char* v;
            if (i + 1 >= argc) { snprintf(err, errLen, "missing value for %s", name); return false; }
            v = argv[++i];
            if (strDst) *strDst = v;
            else if (!parse_int(v, intDst)) { snprintf(err, errLen, "invalid number for %s: %s", name, v); return false; }
        }
    }
    return true;
}

static bool parse_size(const char* s, int* w, int* h) {
    const char* x = strpbrk(s, "xX");
    char left[32];
    size_t n;
    if (!x) return false;
    n = (size_t)(x - s);
    if (n >= sizeof left) return false;
    memcpy(left, s, n);
    left[n] = '\0';
    return parse_int(left, w) && parse_int(x + 1, h) && *w > 0 && *h > 0;
}

static int fail(bool root, const char* msg) {
    if (root) fprintf(stderr, "pixelflow: error: %s\n", msg);
    return 1;
}

/* One timed execution in the selected mode. */
static bool run_once(PfMode mode, const PfPipeline* pipeline, const PfImage* input, const PfExecConfig* cfg,
                     PfRunResult* r, char* err, size_t errLen) {
#ifdef PIXELFLOW_HAVE_MPI
    if (pf_is_distributed(mode)) return pf_run_distributed(pipeline, input, cfg, MPI_COMM_WORLD, r, err, errLen);
#else
    (void)mode; (void)err; (void)errLen;
#endif
    pf_run_shared(pipeline, input, cfg, r);
    return true;
}

/* Runs the whole program on every rank; returns the process exit code. */
static int run(int argc, char** argv, int rank, int size) {
    const bool root = rank == 0;
    Options opt;
    char err[ERR_LEN] = "";
    PfMode mode;
    PfExecConfig cfg = PF_EXEC_CONFIG_DEFAULT;
    PfPipeline pipeline = PF_PIPELINE_EMPTY;
    PfImage input = PF_IMAGE_EMPTY;
    static PfRunInfo info; /* large (text buffers): keep it off the stack */
    int ok = 1, code = 0, i;

    options_default(&opt);
    if (!parse_args(argc, argv, &opt, err, sizeof err)) return fail(root, err);
    if (opt.help) { if (root) print_usage(); return 0; }
    if (opt.info) {
        if (root) { char json[1024]; pf_build_info_json(json, sizeof json); printf("%s\n", json); }
        return 0;
    }

    /* ---------------------------------------------------- validate options */
    if (!pf_parse_mode(opt.mode, &mode)) {
        snprintf(err, sizeof err, "unknown mode '%s' (seq | omp | mpi | hybrid)", opt.mode);
        return fail(root, err);
    }
    if (!pf_parse_schedule(opt.schedule, &cfg.schedule)) {
        snprintf(err, sizeof err, "unknown schedule '%s'", opt.schedule);
        return fail(root, err);
    }
    cfg.chunk = opt.chunk > 1 ? opt.chunk : 1;
    if (!pf_parse_pipeline(opt.filters, opt.blurSize, &pipeline, err, sizeof err)) {
        pf_pipeline_free(&pipeline);
        return fail(root, err);
    }
    if ((opt.input[0] == '\0') == (opt.generate[0] == '\0')) {
        pf_pipeline_free(&pipeline);
        return fail(root, "give exactly one of --input or --generate");
    }
    if (opt.repeat < 1 || opt.warmup < 0) {
        pf_pipeline_free(&pipeline);
        return fail(root, "--repeat must be >= 1 and --warmup >= 0");
    }
    if (pf_is_distributed(mode) && !pf_mpi_available()) {
        pf_pipeline_free(&pipeline);
        return fail(root, "this build has no MPI support; rebuild with MS-MPI / OpenMPI installed");
    }
    if (!pf_is_distributed(mode) && size > 1) {
        snprintf(err, sizeof err, "mode '%s' runs in one process; launch without mpiexec or use -m mpi/hybrid",
                 pf_mode_name(mode));
        pf_pipeline_free(&pipeline);
        return fail(root, err);
    }
    if ((mode == PF_MODE_OPENMP || mode == PF_MODE_HYBRID) && !pf_openmp_available()) {
        pf_pipeline_free(&pipeline);
        return fail(root, "this build has no OpenMP support");
    }

    switch (mode) {
        case PF_MODE_SEQUENTIAL:
        case PF_MODE_MPI:
            cfg.threads = 1; break; /* pure modes: exactly one thread per process */
        case PF_MODE_OPENMP:
        case PF_MODE_HYBRID: {
            const int perProc = pf_hardware_threads() / size;
            cfg.threads = opt.threads > 0 ? opt.threads : (perProc > 1 ? perProc : 1);
            break;
        }
    }

    /* ------------------------------------------- load input (rank 0 only) */
    memset(&info, 0, sizeof info);
    info.mode = mode;
    info.processes = size;
    info.cfg = cfg;
    pf_pipeline_name(&pipeline, info.pipeline, sizeof info.pipeline);
    info.repeats = opt.repeat;
    snprintf(info.output, sizeof info.output, "%s", opt.output);
    pf_run_result_init(&info.best);

    if (root) {
        const double t0 = pf_wall_ms();
        if (opt.generate[0]) {
            int w = 0, h = 0;
            if (!parse_size(opt.generate, &w, &h)) {
                snprintf(err, sizeof err, "bad --generate size '%s' (use WxH)", opt.generate);
                ok = 0;
            } else {
                pf_generate_test_image(w, h, &input);
                snprintf(info.input, sizeof info.input, "generated:%dx%d", w, h);
            }
        } else {
            if (!pf_load_image(opt.input, &input, err, sizeof err)) ok = 0;
            snprintf(info.input, sizeof info.input, "%s", opt.input);
        }
        info.loadMs = pf_wall_ms() - t0;
    }
#ifdef PIXELFLOW_HAVE_MPI
    MPI_Bcast(&ok, 1, MPI_INT, 0, MPI_COMM_WORLD); /* every rank learns whether loading worked */
#endif
    if (!ok) { pf_pipeline_free(&pipeline); return fail(root, err); }

    /* ------------------------------------------------ timed execution */
    if (root && !opt.quiet)
        printf("PixelFlow: %s mode, %d process(es) x %d thread(s), pipeline %s ...\n", pf_mode_name(mode), size,
               cfg.threads, info.pipeline);

    info.runTotalsMs = (double*)pf_xcalloc((size_t)opt.repeat, sizeof(double));
    for (i = 0; i < opt.warmup && ok; ++i) {
        PfRunResult r;
        ok = run_once(mode, &pipeline, &input, &cfg, &r, err, sizeof err);
        pf_run_result_free(&r);
    }
    for (i = 0; i < opt.repeat && ok; ++i) {
        PfRunResult r;
        ok = run_once(mode, &pipeline, &input, &cfg, &r, err, sizeof err);
        if (!ok) { pf_run_result_free(&r); break; }
        info.runTotalsMs[info.runCount++] = r.timings.totalMs;
        if (i == 0 || r.timings.totalMs < info.best.timings.totalMs) {
            pf_run_result_free(&info.best);
            info.best = r; /* keep the fastest repetition */
        } else {
            pf_run_result_free(&r);
        }
    }
    if (!ok) code = fail(root, err);

    if (ok && root) {
        info.width = input.width;
        info.height = input.height;
        info.channelsIn = input.channels;
        info.channelsOut = info.best.output.channels;

        /* ------------------------------------- verification against sequential */
        if (opt.verify) {
            PfExecConfig seqCfg = PF_EXEC_CONFIG_DEFAULT;
            PfRunResult ref;
            const PfImageStats* s1;
            const PfImageStats* s2;
            pf_run_shared(&pipeline, &input, &seqCfg, &ref);
            info.verified = true;
            info.baselineMs = ref.timings.totalMs;
            if (pf_image_bytes(&ref.output) == pf_image_bytes(&info.best.output)) {
                const size_t n = pf_image_bytes(&ref.output);
                int md = 0;
                size_t k;
                for (k = 0; k < n; ++k) {
                    const int d = abs((int)ref.output.data[k] - (int)info.best.output.data[k]);
                    if (d > md) md = d;
                }
                info.maxPixelDiff = md;
                info.verifyPassed = md == 0;
            } else {
                info.maxPixelDiff = 255;
            }
            s1 = &ref.stats;
            s2 = &info.best.stats;
            info.statsMatch = s1->pixelCount == s2->pixelCount && s1->sum == s2->sum && s1->sumSq == s2->sumSq &&
                              s1->minValue == s2->minValue && s1->maxValue == s2->maxValue &&
                              s1->brightCount == s2->brightCount &&
                              memcmp(s1->histogram, s2->histogram, sizeof s1->histogram) == 0;
            pf_run_result_free(&ref);
        }

        /* -------------------------------------------------- outputs */
        if (opt.output[0]) {
            const double t0 = pf_wall_ms();
            if (!pf_save_image(opt.output, &info.best.output, err, sizeof err)) {
                fprintf(stderr, "pixelflow: error: %s\n", err);
                code = 1;
            }
            info.saveMs = pf_wall_ms() - t0;
        }
        if (!opt.quiet) pf_print_report(&info);
        if (opt.report[0] && !pf_write_json_report(opt.report, &info, err, sizeof err)) {
            fprintf(stderr, "pixelflow: error: %s\n", err);
            code = 1;
        }
        if (info.verified && !(info.verifyPassed && info.statsMatch)) code = 2;
    }

    /* workers are done; rank 0 has reported */
    pf_run_result_free(&info.best);
    free(info.runTotalsMs);
    pf_image_free(&input);
    pf_pipeline_free(&pipeline);
    return code;
}

int main(int argc, char** argv) {
    int rank = 0, size = 1, code;
#ifdef PIXELFLOW_HAVE_MPI
    /* FUNNELED: OpenMP threads exist, but only the main thread makes MPI calls. */
    int provided = 0;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
#endif
    code = run(argc, argv, rank, size);
#ifdef PIXELFLOW_HAVE_MPI
    /* Propagate the root's exit code so mpiexec reports failures correctly.
     * Workers wait with a sleeping poll instead of a blocking collective: MPI
     * implementations busy-spin inside blocking calls, which would steal CPU
     * from rank 0 while it runs the sequential reference (--verify) and saves. */
    if (size > 1) {
        const int TAG_EXIT = 999;
        if (rank == 0) {
            int r;
            for (r = 1; r < size; ++r) MPI_Send(&code, 1, MPI_INT, r, TAG_EXIT, MPI_COMM_WORLD);
        } else {
            MPI_Request req;
            int done = 0;
            MPI_Irecv(&code, 1, MPI_INT, 0, TAG_EXIT, MPI_COMM_WORLD, &req);
            while (!done) {
                MPI_Test(&req, &done, MPI_STATUS_IGNORE);
                if (!done) pf_sleep_ms(2);
            }
        }
    }
    MPI_Finalize();
#endif
    return code;
}
