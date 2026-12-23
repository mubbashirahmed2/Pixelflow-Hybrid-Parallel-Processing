"""PixelFlow - benchmark.py

Runs the same workload in all four execution modes over a range of thread /
process counts, records the timings in a CSV file and draws the graphs.

Examples
    python python/benchmark.py                                  # 4096x4096 synthetic image
    python python/benchmark.py --size 8192x8192 --repeat 5
    python python/benchmark.py --input photos/large.bmp --filters blur,edge --blur-size 9
    python python/benchmark.py --max-workers 8 --verify
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import os
import platform
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pfrunner  # noqa: E402
from pfrunner import RunConfig  # noqa: E402

CSV_FIELDS = ["mode", "label", "processes", "threads", "workers", "total_ms", "mean_ms", "compute_ms", "stats_ms",
              "scatter_ms", "halo_ms", "reduce_ms", "gather_ms", "comm_ms", "speedup", "efficiency",
              "throughput_mpix_s", "load_imbalance", "bytes_communicated", "verified", "identical", "width",
              "height", "pipeline", "repeats", "schedule", "host", "command"]


def worker_counts(max_workers: int) -> list[int]:
    counts, w = [], 1
    while w <= max_workers:
        counts.append(w)
        w *= 2
    if counts[-1] != max_workers:
        counts.append(max_workers)
    return counts


def plan(max_workers: int, has_mpi: bool) -> list[tuple[str, int, int]]:
    """(mode, processes, threads) for every configuration to measure."""
    counts = worker_counts(max_workers)
    configs = [("seq", 1, 1)]
    configs += [("omp", 1, t) for t in counts]
    if has_mpi:
        configs += [("mpi", p, 1) for p in counts]
        for w in counts:  # every P x T factorisation with P >= 2 and T >= 2
            for p in range(2, w // 2 + 1):
                if w % p == 0 and w // p >= 2:
                    configs.append(("hybrid", p, w // p))
    return configs


def to_row(rep: dict, baseline_ms: float, host: str) -> dict:
    t = rep["timings_ms"]
    workers = rep["workers"]
    speedup = baseline_ms / t["total"] if t["total"] else 0.0
    return {
        "mode": rep["mode"], "label": rep["label"], "processes": rep["processes"], "threads": rep["threads"],
        "workers": workers, "total_ms": t["total"], "mean_ms": t["total_mean"], "compute_ms": t["compute"],
        "stats_ms": t["stats"], "scatter_ms": t["scatter"], "halo_ms": t["halo"], "reduce_ms": t["reduce"],
        "gather_ms": t["gather"], "comm_ms": t["communication"], "speedup": round(speedup, 4),
        "efficiency": round(speedup / workers, 4), "throughput_mpix_s": rep["throughput_mpix_s"],
        "load_imbalance": rep["load_imbalance"], "bytes_communicated": rep["bytes_communicated"],
        "verified": rep["verification"]["performed"], "identical": rep["verification"]["image_identical"],
        "width": rep["width"], "height": rep["height"], "pipeline": rep["pipeline"], "repeats": rep["repeats"],
        "schedule": rep["schedule"], "host": host, "command": rep["command"],
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Benchmark PixelFlow across all execution modes")
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--size", default="4096x4096", help="synthetic image size WxH (default 4096x4096)")
    src.add_argument("--input", help="benchmark a real image instead (BMP/PPM/PGM)")
    ap.add_argument("--filters", default="grayscale,blur,sharpen,edge")
    ap.add_argument("--blur-size", type=int, default=5)
    ap.add_argument("--schedule", default="static", choices=["static", "dynamic", "guided"])
    ap.add_argument("--max-workers", type=int, default=os.cpu_count() or 4)
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--verify", action="store_true", help="check every result against the sequential output")
    ap.add_argument("--no-mpi", action="store_true", help="skip MPI and hybrid modes")
    ap.add_argument("--no-plots", action="store_true")
    a = ap.parse_args()

    info = pfrunner.build_info()
    has_mpi = info["mpi"] and not a.no_mpi and pfrunner.find_mpiexec() is not None
    if info["mpi"] and not a.no_mpi and not has_mpi:
        print("! mpiexec not found - skipping MPI and hybrid modes")
    host = f"{os.cpu_count()} logical CPUs, {platform.system()} {platform.release()}"

    configs = plan(max(1, a.max_workers), has_mpi)
    print(f"PixelFlow benchmark - {len(configs)} configurations, best of {a.repeat} (+{a.warmup} warm-up)")
    print(f"  workload : {a.input or 'generated ' + a.size}, filters {a.filters}, blur {a.blur_size}")
    print(f"  machine  : {host}\n")

    rows: list[dict] = []
    baseline = None
    for i, (mode, p, t) in enumerate(configs, 1):
        cfg = RunConfig(mode=mode, processes=p, threads=t, filters=a.filters.split(","), blur_size=a.blur_size,
                        schedule=a.schedule, input_path=a.input, generate=None if a.input else a.size,
                        repeat=a.repeat, warmup=a.warmup, verify=a.verify and mode != "seq")
        print(f"[{i:2d}/{len(configs)}] {cfg.label():<22}", end="", flush=True)
        try:
            rep, _ = pfrunner.run(cfg)
        except pfrunner.PixelFlowError as e:
            print(f"FAILED\n{e}")
            continue
        if mode == "seq":
            baseline = rep["timings_ms"]["total"]
        row = to_row(rep, baseline or rep["timings_ms"]["total"], host)
        rows.append(row)
        check = ""
        if row["verified"]:
            check = "  output identical" if row["identical"] else "  OUTPUT MISMATCH"
        print(f"{row['total_ms']:10.1f} ms   speedup {row['speedup']:5.2f}x   "
              f"efficiency {100 * row['efficiency']:5.1f}%{check}")

    if not rows:
        print("no successful runs")
        return 1

    pfrunner.RESULTS_DIR.mkdir(exist_ok=True)
    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    out_csv = pfrunner.RESULTS_DIR / f"benchmark_{stamp}.csv"
    latest = pfrunner.RESULTS_DIR / "benchmark_latest.csv"
    for path in (out_csv, latest):
        with open(path, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=CSV_FIELDS)
            w.writeheader()
            w.writerows(rows)
    print(f"\nresults  : {out_csv}")

    best = max(rows, key=lambda r: r["speedup"])
    print(f"fastest  : {best['label']} - {best['total_ms']:.1f} ms, {best['speedup']:.2f}x speedup")

    if not a.no_plots:
        import plot_results
        for p in plot_results.make_all(latest, pfrunner.RESULTS_DIR / "figures"):
            print(f"figure   : {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
