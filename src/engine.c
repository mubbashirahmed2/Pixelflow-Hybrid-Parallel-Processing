/* PixelFlow - engine.c */
#include "pixelflow/engine.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

const char* pf_mode_name(PfMode m) {
    switch (m) {
        case PF_MODE_SEQUENTIAL: return "sequential";
        case PF_MODE_OPENMP:     return "openmp";
        case PF_MODE_MPI:        return "mpi";
        case PF_MODE_HYBRID:     return "hybrid";
    }
    return "?";
}

bool pf_parse_mode(const char* s, PfMode* out) {
    if (!strcmp(s, "seq") || !strcmp(s, "sequential")) { *out = PF_MODE_SEQUENTIAL; return true; }
    if (!strcmp(s, "omp") || !strcmp(s, "openmp"))     { *out = PF_MODE_OPENMP;     return true; }
    if (!strcmp(s, "mpi"))                             { *out = PF_MODE_MPI;        return true; }
    if (!strcmp(s, "hybrid"))                          { *out = PF_MODE_HYBRID;     return true; }
    return false;
}

bool pf_mpi_available(void) {
#ifdef PIXELFLOW_HAVE_MPI
    return true;
#else
    return false;
#endif
}

void pf_partition_rows(int height, int parts, PfPartition* p) {
    const int base = height / parts, rem = height % parts;
    int first = 0, i;
    p->parts = parts;
    p->rows = (int*)pf_xmalloc((size_t)parts * sizeof(int));
    p->firstRow = (int*)pf_xmalloc((size_t)parts * sizeof(int));
    for (i = 0; i < parts; ++i) {
        p->rows[i] = base + (i < rem ? 1 : 0);
        p->firstRow[i] = first;
        first += p->rows[i];
    }
}

void pf_partition_free(PfPartition* p) {
    free(p->rows);
    free(p->firstRow);
    p->rows = p->firstRow = NULL;
    p->parts = 0;
}

void pf_run_result_init(PfRunResult* r) {
    memset(r, 0, sizeof *r);
    pf_stats_init(&r->stats);
}

void pf_run_result_free(PfRunResult* r) {
    pf_image_free(&r->output);
    free(r->rowsPerRank);
    free(r->computeMsPerRank);
    pf_run_result_init(r);
}

/* ======================================================= shared-memory modes */
void pf_run_shared(const PfPipeline* p, const PfImage* input, const PfExecConfig* cfg, PfRunResult* res) {
    PfImage cur = PF_IMAGE_EMPTY;
    const PfImage* src = input;
    double t0, t1, t2;
    int i;

    pf_run_result_init(res);
    t0 = pf_wall_ms();

    /* Filters run back-to-back; each one is internally parallelised over rows. */
    for (i = 0; i < p->count; ++i) {
        PfImage next = PF_IMAGE_EMPTY;
        pf_apply_filter(&p->items[i], src, &next, 0, src->height, cfg);
        pf_image_move(&cur, &next);
        src = &cur;
    }
    t1 = pf_wall_ms();

    pf_compute_stats(&cur, 0, cur.height, cfg, &res->stats); /* OpenMP reduction */
    t2 = pf_wall_ms();

    pf_image_move(&res->output, &cur);
    res->timings.computeMs = t1 - t0;
    res->timings.statsMs = t2 - t1;
    res->timings.totalMs = t2 - t0;
}

/* ========================================================= distributed modes */
#ifdef PIXELFLOW_HAVE_MPI

#define TAG_UP   101 /* rows travelling to rank - 1 */
#define TAG_DOWN 102 /* rows travelling to rank + 1 */

/* Build [top halo | own rows | bottom halo] in `ext` by exchanging `r` boundary
 * rows with the neighbouring ranks (point-to-point MPI_Sendrecv, deadlock-free).
 * The first / last rank get no halo on the image border: the filters clamp
 * there, which reproduces the sequential replicate-border result exactly. */
static void exchange_halo(const PfImage* own, int r, int rank, int size, MPI_Comm comm, PfImage* ext,
                          int* topHalo, long long* bytes) {
    const int up = rank > 0 ? rank - 1 : MPI_PROC_NULL;
    const int down = rank < size - 1 ? rank + 1 : MPI_PROC_NULL;
    const int top = rank > 0 ? r : 0;
    const int bottom = rank < size - 1 ? r : 0;
    const int n = (int)((size_t)r * pf_image_row_bytes(own));

    pf_image_init(ext, own->width, own->height + top + bottom, own->channels);
    memcpy(pf_image_row(ext, top), own->data, pf_image_bytes(own));

    /* Phase 1: send my first r rows up, receive my bottom halo from below. */
    MPI_Sendrecv(pf_image_row(own, 0), up != MPI_PROC_NULL ? n : 0, MPI_UNSIGNED_CHAR, up, TAG_UP,
                 bottom ? pf_image_row(ext, top + own->height) : ext->data, bottom ? n : 0, MPI_UNSIGNED_CHAR,
                 down, TAG_UP, comm, MPI_STATUS_IGNORE);
    /* Phase 2: send my last r rows down, receive my top halo from above. */
    MPI_Sendrecv(pf_image_row(own, own->height - r), down != MPI_PROC_NULL ? n : 0, MPI_UNSIGNED_CHAR, down,
                 TAG_DOWN, ext->data, top ? n : 0, MPI_UNSIGNED_CHAR, up, TAG_DOWN, comm, MPI_STATUS_IGNORE);

    *bytes += (long long)(top ? n : 0) + (bottom ? n : 0);
    *topHalo = top;
}

bool pf_run_distributed(const PfPipeline* p, const PfImage* input, const PfExecConfig* cfg, MPI_Comm comm,
                        PfRunResult* res, char* err, size_t errLen) {
    int rank = 0, size = 1, i, minRows, need, Cout;
    PfTimings t;           /* this rank's phase times */
    long long bytes = 0, totalBytes = 0;
    double tStart, ts, tr, tg, totalMs;
    int hdr[3];
    int W, H, C;
    PfPartition part;
    int *counts, *displs;
    PfImage local = PF_IMAGE_EMPTY, out = PF_IMAGE_EMPTY;
    PfImageStats ls, gs;
    long long sums[4], gsums[4] = {0, 0, 0, 0};
    int gmin = 255, gmax = 0;
    double phases[6], maxPhases[6] = {0, 0, 0, 0, 0, 0};

    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &size);
    pf_run_result_init(res);
    memset(&t, 0, sizeof t);

    MPI_Barrier(comm); /* everyone starts the clock together */
    tStart = MPI_Wtime();

    /* ---- 1. Distribute: broadcast image header, scatter row blocks ---------- */
    ts = MPI_Wtime();
    hdr[0] = input->width; hdr[1] = input->height; hdr[2] = input->channels;
    MPI_Bcast(hdr, 3, MPI_INT, 0, comm);
    W = hdr[0]; H = hdr[1]; C = hdr[2];

    pf_partition_rows(H, size, &part);
    need = pf_pipeline_max_radius(p);
    if (need < 1) need = 1;
    minRows = part.rows[0];
    for (i = 1; i < size; ++i) if (part.rows[i] < minRows) minRows = part.rows[i];
    if (minRows < need) { /* every rank sees the same header, so every rank stops here */
        snprintf(err, errLen, "image too small for %d processes (each needs at least %d rows)", size, need);
        pf_partition_free(&part);
        return false;
    }

    counts = (int*)pf_xmalloc((size_t)size * sizeof(int));
    displs = (int*)pf_xmalloc((size_t)size * sizeof(int));
    for (i = 0; i < size; ++i) {
        counts[i] = part.rows[i] * W * C;
        displs[i] = part.firstRow[i] * W * C;
    }
    pf_image_init(&local, W, part.rows[rank], C);
    MPI_Scatterv(rank == 0 ? input->data : NULL, counts, displs, MPI_UNSIGNED_CHAR,
                 local.data, counts[rank], MPI_UNSIGNED_CHAR, 0, comm);
    t.scatterMs = (MPI_Wtime() - ts) * 1e3;
    if (rank == 0) bytes += (long long)pf_image_bytes(input) - counts[0];

    /* ---- 2. Process: each rank filters its block with OpenMP threads --------- */
    for (i = 0; i < p->count; ++i) {
        const PfFilterSpec* f = &p->items[i];
        const int r = pf_filter_radius(f);
        PfImage next = PF_IMAGE_EMPTY;
        if (r > 0 && size > 1) {
            PfImage ext = PF_IMAGE_EMPTY;
            int top = 0;
            const double th = MPI_Wtime();
            double tc;
            exchange_halo(&local, r, rank, size, comm, &ext, &top, &bytes);
            tc = MPI_Wtime();
            t.haloMs += (tc - th) * 1e3;
            pf_apply_filter(f, &ext, &next, top, top + local.height, cfg);
            t.computeMs += (MPI_Wtime() - tc) * 1e3;
            pf_image_free(&ext);
        } else {
            const double tc = MPI_Wtime();
            pf_apply_filter(f, &local, &next, 0, local.height, cfg);
            t.computeMs += (MPI_Wtime() - tc) * 1e3;
        }
        pf_image_move(&local, &next);
    }

    /* ---- 3. Reduce: local OpenMP reduction, then global MPI_Reduce ----------- */
    tr = MPI_Wtime();
    pf_compute_stats(&local, 0, local.height, cfg, &ls);
    t.statsMs = (MPI_Wtime() - tr) * 1e3;

    tr = MPI_Wtime();
    sums[0] = ls.pixelCount; sums[1] = ls.sum; sums[2] = ls.sumSq; sums[3] = ls.brightCount;
    pf_stats_init(&gs);
    MPI_Reduce(sums, gsums, 4, MPI_LONG_LONG, MPI_SUM, 0, comm);
    MPI_Reduce(&ls.minValue, &gmin, 1, MPI_INT, MPI_MIN, 0, comm);
    MPI_Reduce(&ls.maxValue, &gmax, 1, MPI_INT, MPI_MAX, 0, comm);
    MPI_Reduce(ls.histogram, gs.histogram, 256, MPI_LONG_LONG, MPI_SUM, 0, comm);
    t.reduceMs = (MPI_Wtime() - tr) * 1e3;
    if (rank != 0) bytes += 4 * 8 + 2 * 4 + 256 * 8;

    /* ---- 4. Collect: gather processed row blocks on rank 0 ------------------- */
    tg = MPI_Wtime();
    Cout = local.channels;
    for (i = 0; i < size; ++i) {
        counts[i] = part.rows[i] * W * Cout;
        displs[i] = part.firstRow[i] * W * Cout;
    }
    if (rank == 0) pf_image_init(&out, W, H, Cout);
    MPI_Gatherv(local.data, counts[rank], MPI_UNSIGNED_CHAR, rank == 0 ? out.data : NULL,
                counts, displs, MPI_UNSIGNED_CHAR, 0, comm);
    t.gatherMs = (MPI_Wtime() - tg) * 1e3;
    if (rank != 0) bytes += counts[rank];

    totalMs = (MPI_Wtime() - tStart) * 1e3;

    /* ---- diagnostics (outside the timed region) ------------------------------ */
    phases[0] = t.scatterMs; phases[1] = t.haloMs; phases[2] = t.computeMs;
    phases[3] = t.statsMs;   phases[4] = t.reduceMs; phases[5] = t.gatherMs;
    MPI_Reduce(phases, maxPhases, 6, MPI_DOUBLE, MPI_MAX, 0, comm);
    res->ranks = size;
    res->computeMsPerRank = (double*)pf_xcalloc((size_t)size, sizeof(double));
    MPI_Gather(&t.computeMs, 1, MPI_DOUBLE, res->computeMsPerRank, 1, MPI_DOUBLE, 0, comm);
    MPI_Reduce(&bytes, &totalBytes, 1, MPI_LONG_LONG, MPI_SUM, 0, comm);

    if (rank == 0) {
        gs.pixelCount = gsums[0];
        gs.sum = gsums[1];
        gs.sumSq = gsums[2];
        gs.brightCount = gsums[3];
        gs.minValue = gmin;
        gs.maxValue = gmax;
        res->stats = gs;
        pf_image_move(&res->output, &out);
        res->timings.totalMs = totalMs;
        res->timings.scatterMs = maxPhases[0];
        res->timings.haloMs = maxPhases[1];
        res->timings.computeMs = maxPhases[2];
        res->timings.statsMs = maxPhases[3];
        res->timings.reduceMs = maxPhases[4];
        res->timings.gatherMs = maxPhases[5];
        res->rowsPerRank = (int*)pf_xmalloc((size_t)size * sizeof(int));
        memcpy(res->rowsPerRank, part.rows, (size_t)size * sizeof(int));
        res->bytesCommunicated = totalBytes;
    }

    pf_image_free(&local);
    pf_image_free(&out);
    free(counts);
    free(displs);
    pf_partition_free(&part);
    return true;
}
#endif
