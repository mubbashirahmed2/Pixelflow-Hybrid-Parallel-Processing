# PDC concepts in PixelFlow and where to find them

Use this sheet in a viva or presentation to point at the exact code that
implements each Parallel and Distributed Computing concept. The engine is
written in **C (C11)** with OpenMP and the MPI C API.

| # | Concept | What PixelFlow does | Where |
|---|---|---|---|
| 1 | **OpenMP** | `#pragma omp parallel for` over image rows, with `static`, `dynamic` or `guided` scheduling and a configurable thread count | [parallel.c](../src/parallel.c) lines 17–45 (`pf_parallel_rows`), used by every filter in [filters.c](../src/filters.c) |
| 2 | **MPI** | `MPI_Bcast` header, `MPI_Scatterv` row blocks, `MPI_Sendrecv` halo rows, `MPI_Reduce` statistics, `MPI_Gatherv` result | [engine.c](../src/engine.c) `pf_run_distributed()` lines 127–270 |
| 3 | **Reduction** | OpenMP `reduction(+: sum, sumSq, bright)`; MPI `MPI_SUM`, `MPI_MIN`, `MPI_MAX` across processes | [stats.c](../src/stats.c) line 77; [engine.c](../src/engine.c) lines 212–215 |
| 4 | **Data parallelism** | The image is split into row blocks across processes, and rows within a block are split across threads. Each output row is written by exactly one worker. | `pf_partition_rows()` [engine.c](../src/engine.c) line 34; `pf_parallel_rows()` |
| 5 | **Thread synchronisation** | Implicit barrier at the end of every `omp parallel for`; named `omp critical` merges per-thread min/max/histogram; `MPI_Barrier` aligns the timing start | [stats.c](../src/stats.c) line 83; [engine.c](../src/engine.c) line 148 |
| 6 | **Load balancing** | Row blocks differ by at most one row; OpenMP `dynamic`/`guided` schedules; the report shows rows per rank and load imbalance (max/avg compute time) | `pf_partition_rows()`; `--schedule`; report "Load imbalance" |
| 7 | **Hybrid parallelism** | MPI processes × OpenMP threads, `MPI_Init_thread(MPI_THREAD_FUNNELED)` | [main.c](../src/main.c) line 356; `-m hybrid -t N` |
| 8 | **Halo / ghost-cell exchange** | Stencil filters need `r` rows from each neighbour; these are swapped with deadlock-free `MPI_Sendrecv` before each filter | `exchange_halo()` [engine.c](../src/engine.c) lines 100–125 |
| 9 | **Performance analysis** | Speedup S = T_seq / T_par and efficiency E = S / workers; communication vs computation breakdown; throughput | [report.c](../src/report.c), [benchmark.py](../python/benchmark.py), [plot_results.py](../python/plot_results.py) |
| 10 | **Correctness of parallel code** | `--verify` re-runs the sequential version and requires a max pixel difference of 0 and identical statistics | [main.c](../src/main.c) verification block (line 295); 9 CTest tests |

## Key formulas

- **Speedup**: S(p) = T_sequential / T_parallel(p)
- **Efficiency**: E(p) = S(p) / p, where p = processes × threads
- **Communication share**: (scatter + halo + reduce + gather) / total
- **Load imbalance**: max_rank(compute time) / mean_rank(compute time) (1.0 = perfect)
- **Amdahl's law**: S(p) ≤ 1 / ((1 − f) + f / p), where f is the parallel fraction

## Why reduction is not used to combine image sections

Reduction combines many values into **one** value with an associative operator
(sum, min, max). Image sections are not combined by arithmetic: each section is
placed at its own position in the final image. They are therefore collected
with `MPI_Gatherv`, using per-rank counts and displacements, while reduction is
used for the numerical statistics.

## Why only the main thread calls MPI (FUNNELED)

OpenMP parallel regions start and finish *between* MPI calls, so MPI is only
ever called from the main thread. `MPI_THREAD_FUNNELED` is therefore enough, and
it is cheaper and more widely supported than `MPI_THREAD_MULTIPLE`.
