# PixelFlow: Hybrid Parallel and Distributed Image Processing System

PixelFlow is written in **C (C11)**. It processes large digital images with **OpenMP** (shared-memory
multithreading), **MPI** (distributed-memory message passing) and both combined
(**hybrid MPI + OpenMP**). It applies filters such as grayscale, Gaussian blur,
sharpen and Sobel edge detection. Image statistics are computed with
**reduction**. The same workload runs in four execution modes, so the program
can measure execution time, speedup and efficiency for each one.

| Mode | Processes | Threads / process | PDC model |
|---|---|---|---|
| **Sequential** | 1 | 1 | baseline |
| **OpenMP** | 1 | N | shared memory, data parallelism |
| **MPI** | P | 1 | distributed memory, message passing |
| **Hybrid** | P | N | MPI between processes + OpenMP inside each |

Every parallel result is checked automatically: `--verify` compares the output
with the sequential result. **All modes produce bit-identical images and
identical statistics.**

---

## 1. Project structure

```
PixelFlow/
├── CMakeLists.txt            build (C11): OpenMP (required), MPI (auto-detected), CTest tests
├── include/pixelflow/
│   ├── image.h               contiguous row-major 8-bit image container
│   ├── parallel.h            PfExecConfig + pf_parallel_rows(): the OpenMP loop primitive
│   ├── filters.h             filter pipeline API
│   ├── stats.h               statistics computed by reduction
│   ├── engine.h              the four execution modes, row partitioning, timings
│   ├── image_io.h            image loading/saving, synthetic test image
│   └── report.h              console report + JSON report
├── src/
│   ├── image.c               image memory management
│   ├── parallel.c            pf_parallel_rows(): omp parallel for over rows; timer
│   ├── filters.c             grayscale, Gaussian blur, sharpen, Sobel edge, invert, emboss
│   ├── stats.c               OpenMP reduction + critical-section merge
│   ├── engine.c              pf_run_shared() (seq/omp) and pf_run_distributed() (mpi/hybrid)
│   ├── image_io.c            built-in BMP / PPM / PGM codecs
│   ├── report.c
│   └── main.c                command-line interface, MPI initialisation
├── python/
│   ├── pixelflow_gui.py      desktop dashboard (Tkinter + Matplotlib)
│   ├── benchmark.py          runs every mode × thread/process count → CSV + graphs
│   ├── plot_results.py       execution time, speedup, efficiency, time-breakdown graphs
│   └── pfrunner.py           Python wrapper around the C engine
├── scripts/
│   ├── build.ps1             one-command build + test (Windows)
│   └── run_demo.ps1          runs all four modes on one image
├── docs/
│   └── PDC_CONCEPTS.md       every PDC concept → where it is implemented
└── results/                  benchmark CSVs and figures (generated)
```

---

## 2. Requirements

| Technology | Purpose | Notes |
|---|---|---|
| C11 compiler | engine | Visual Studio 2022 (MSVC), GCC or Clang |
| OpenMP | multithreading | built into MSVC / GCC / Clang |
| MPI | distributed processing | **MS-MPI** on Windows (runtime + SDK), OpenMPI / MPICH on Linux |
| CMake ≥ 3.16 | build | the copy bundled with Visual Studio works |
| Python 3 + Matplotlib, Pillow, NumPy | GUI, benchmarks, graphs | `pip install -r requirements.txt` |

Install MS-MPI on Windows:

```powershell
winget install Microsoft.msmpi      # runtime (mpiexec)
winget install Microsoft.msmpisdk   # headers + libraries
```

---

## 3. Build and test

**Windows (Visual Studio 2022):**

```powershell
.\scripts\build.ps1            # configure + build Release + run the 9 CTest tests
.\scripts\build.ps1 -Clean     # rebuild from scratch
```

**Linux / any platform:**

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
```

The executable is written to `build/bin/Release/pixelflow.exe` (Windows) or
`build/bin/pixelflow`. The test suite runs every mode, including MPI with 2, 3
and 4 processes and hybrid configurations, each with `--verify`.

The command-line engine reads and writes BMP, PPM and PGM images. The desktop
application accepts any format (PNG, JPEG, TIFF …) and converts it to BMP
before calling the engine.

---

## 4. Using PixelFlow

### Desktop application

```powershell
python python\pixelflow_gui.py
```

1. **Input**: open any image (PNG, JPEG, BMP, TIFF …) or pick a synthetic test image of up to 8192 × 8192.
2. **Filters**: tick the filters for the pipeline and set the blur kernel size.
3. **Execution**: choose Sequential / OpenMP / MPI / Hybrid, the number of MPI processes and OpenMP threads, and the OpenMP schedule.
4. **Run**: see the original and processed images, timing breakdown, statistics, the histogram (computed by reduction), speedup and efficiency.
5. **Results** tab: every run is added to a comparison table, so modes can be compared directly.
6. **Benchmark** tab: runs the full sweep and shows the performance graphs.

### Command line

```powershell
$exe = ".\build\bin\Release\pixelflow.exe"

# Sequential baseline
& $exe -i photo.bmp -o out.bmp -m seq

# OpenMP with 4 threads, dynamic scheduling, verified against sequential
& $exe -i photo.bmp -o out.bmp -m omp -t 4 -s dynamic --verify

# MPI with 4 processes
mpiexec -n 4 $exe -g 4096x4096 -m mpi --verify

# Hybrid: 2 processes × 2 threads, best of 5 runs, JSON report
mpiexec -n 2 $exe -g 4096x4096 -m hybrid -t 2 -r 5 --verify --report hybrid.json

# Custom pipeline with a heavy 15×15 Gaussian blur
& $exe -g 4096x4096 -m omp -f blur,sharpen,emboss -k 15 --verify
```

Run `pixelflow --help` for all options. Example output:

```
  Mode        : hybrid
  Processes   : 2   x   Threads/process: 2   (= 4 workers)
  TIMING (best of 3 runs)
  Total processing time  :    861.554 ms
    Filter computation   :    794.757 ms
    MPI halo exchange    :     34.710 ms
    Communication share  :        7.3 %
    Load imbalance       :      1.013   (max/avg compute per rank; 1.0 = perfect)
  VERIFICATION vs sequential reference
  Output image     : IDENTICAL (max pixel difference 0)
  Speedup          :      2.539 x
  Efficiency       :       63.5 %  (speedup / 4 workers)
```

### Benchmark and graphs

```powershell
python python\benchmark.py                          # 4096×4096, all modes, 1..cores workers
python python\benchmark.py --size 8192x8192 --repeat 5 --verify
python python\plot_results.py                       # redraw graphs from results\benchmark_latest.csv
```

Output goes to `results/benchmark_<timestamp>.csv` and `results/figures/`:
`execution_time.png`, `speedup.png`, `efficiency.png`, `time_breakdown.png` and
`dashboard.png`, which has all four on one page.

---

## 5. How hybrid processing works

```
                      rank 0 loads image
                              │
          MPI_Bcast (width, height, channels)
                              │
   MPI_Scatterv ── row block 0 ── row block 1 ── … ── row block P-1
                       │              │                    │
   for each filter:    │◄── MPI_Sendrecv halo rows ──►│    (stencil filters only)
                       │              │                    │
                  OpenMP threads  OpenMP threads      OpenMP threads
                  filter rows     filter rows         filter rows
                       │              │                    │
      local stats: OpenMP reduction(+) + critical merge (min/max/histogram)
                       │              │                    │
   MPI_Reduce  (MPI_SUM / MPI_MIN / MPI_MAX) ──► global statistics on rank 0
   MPI_Gatherv (processed row blocks)        ──► final image on rank 0
```

1. **Decomposition.** The image is split into horizontal row blocks. Rows are contiguous in memory, so each block is a single contiguous buffer that `MPI_Scatterv` sends in one message. Block sizes differ by at most one row (static load balancing).
2. **Halo exchange.** Blur, sharpen and edge detection read neighbouring rows. Before each such filter, every rank swaps `r` boundary rows with its neighbours using deadlock-free `MPI_Sendrecv`. The first and last ranks clamp at the true image border, which reproduces the sequential result exactly.
3. **Threads inside each process.** Each rank processes its block with an `omp parallel for` over rows (`static`, `dynamic` or `guided` schedule). The MPI thread level is `MPI_THREAD_FUNNELED`: only the main thread calls MPI.
4. **Reduction.** Pixel count, total intensity, sum of squares and bright-pixel count use OpenMP `reduction(+:…)`. Min, max and the 256-bin histogram are kept per thread and merged in a named `critical` section. Across processes, `MPI_Reduce` combines them with `MPI_SUM`, `MPI_MIN` and `MPI_MAX`. Reduction combines **numbers only**; image rows are collected with `MPI_Gatherv`.
5. **Measurement.** Every phase (scatter, halo, compute, stats, reduce, gather) is timed on every rank. The report shows the critical path (the maximum over ranks), the communication share, the bytes moved and the load imbalance.

---

## 6. Sample results

These figures come from a 2-core / 4-thread Intel Core m3-7Y30 laptop
(3072 × 3072 image, pipeline grayscale → blur5 → sharpen → edge, best of 3 runs):

| Configuration | Time (ms) | Speedup | Efficiency |
|---|---:|---:|---:|
| Sequential | 3006 | 1.00× | 100 % |
| OpenMP 2 threads | 1714 | 1.75× | 88 % |
| OpenMP 4 threads | 1094 | 2.75× | 69 % |
| MPI 2 processes | 1617 | 1.86× | 93 % |
| MPI 4 processes | 950 | 3.16× | 79 % |
| Hybrid 2 × 2 | 1000 | 3.01× | 75 % |

Efficiency drops at 4 workers because this machine has only 2 physical cores:
the second thread on each core is hyper-threading, which shares the core's
execution units. On a machine with more physical cores, or across several
networked computers, the same commands scale further.

![dashboard](results/figures/dashboard.png)

---

## 7. Running across several computers (MS-MPI)

1. Install MS-MPI and copy `pixelflow.exe` to the **same path** on every machine.
2. Start the MS-MPI daemon on each machine: `smpd -d`.
3. Launch from one machine:
   ```powershell
   mpiexec -hosts 2 PC1 2 PC2 2 C:\PixelFlow\pixelflow.exe -g 8192x8192 -m hybrid -t 2 --verify
   ```
   (Two machines, two processes each, two OpenMP threads per process: 8 workers.)

---

## 8. Design decisions

- **Plain C (C11).** Each filter is a per-row function plus a context struct holding its arguments. `pf_parallel_rows()` receives the function pointer and runs it inside `#pragma omp parallel for`. Images are `malloc`'d buffers freed explicitly with `pf_image_free()`.
- **Filters are hand-written, not library calls.** All parallelism belongs to PixelFlow, and the same kernel code runs in all four modes, so the comparison between modes is fair.
- **Integer luminance and a fixed operation order** make every mode produce bit-identical output, which `--verify` checks.
- **OpenMP 2.0 compatible code** builds with MSVC as well as GCC/Clang. This is why min/max/histogram use thread-private copies with a critical merge instead of OpenMP 4.5 array reductions.
- **Disk I/O is excluded from timings.** Only distribution, processing, reduction and collection are measured.
