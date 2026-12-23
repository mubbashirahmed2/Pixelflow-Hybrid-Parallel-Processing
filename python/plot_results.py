"""PixelFlow - plot_results.py

Turns a benchmark CSV into presentation-ready performance graphs:

  1. execution_time.png   - processing time of every configuration
  2. speedup.png          - speedup vs. number of workers (with ideal line)
  3. efficiency.png       - parallel efficiency vs. number of workers
  4. time_breakdown.png   - computation vs. communication per configuration
  5. dashboard.png        - all four on one page (for the report / slides)

Usage:  python python/plot_results.py [results/benchmark_latest.csv] [--out results/figures]
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent

MODE_NAMES = {"sequential": "Sequential", "openmp": "OpenMP", "mpi": "MPI", "hybrid": "Hybrid"}
matplotlib.rcParams["font.family"] = ["Segoe UI", "DejaVu Sans"]

# Two themes with the same hue order: Sequential blue, OpenMP cyan, MPI purple, Hybrid green.
# "light" is used for the saved PNG figures (report / slides), "dark" inside the desktop app.
# Both palettes were checked for colour-blind separation and contrast against their surface.
THEMES = {
    "light": dict(
        MODE_COLORS={"sequential": "#2F6BF0", "openmp": "#22B5E8", "mpi": "#8B5CF6", "hybrid": "#22B866"},
        SEGMENT_COLORS=["#2F6BF0", "#F59E0B", "#22B5E8", "#8B5CF6"],
        SURFACE="#FFFFFF", INK="#1E293B", INK_2="#64748B", GRID="#E2E8F0", AXIS="#CBD5E1", NEUTRAL="#94A3B8"),
    "dark": dict(
        MODE_COLORS={"sequential": "#3B82F6", "openmp": "#0AAFCB", "mpi": "#9F7AEA", "hybrid": "#1FB457"},
        SEGMENT_COLORS=["#3B82F6", "#F59E0B", "#0AAFCB", "#9F7AEA"],
        SURFACE="#263449", INK="#F8FAFC", INK_2="#CBD5E1", GRID="#334155", AXIS="#475569", NEUTRAL="#94A3B8"),
}
SEGMENT_NAMES = [("compute", "Filter computation"), ("stats", "Statistics (reduction)"),
                 ("halo", "Halo exchange"), ("transfer", "Scatter + reduce + gather")]

MODE_COLORS: dict = {}
SURFACE = INK = INK_2 = GRID = AXIS = NEUTRAL = ""
SEGMENTS: list = []


def set_theme(name: str) -> None:
    """Switch every plot in this module to the 'light' or 'dark' theme."""
    t = THEMES[name]
    g = globals()
    for k in ("MODE_COLORS", "SURFACE", "INK", "INK_2", "GRID", "AXIS", "NEUTRAL"):
        g[k] = t[k]
    g["SEGMENTS"] = [(k, n, c) for (k, n), c in zip(SEGMENT_NAMES, t["SEGMENT_COLORS"])]


set_theme("light")


def style_axes(ax, title: str, xlabel: str, ylabel: str) -> None:
    ax.set_facecolor(SURFACE)
    ax.set_title(title, loc="left", fontsize=12, color=INK, fontweight="bold", pad=10)
    ax.set_xlabel(xlabel, color=INK_2, fontsize=9)
    ax.set_ylabel(ylabel, color=INK_2, fontsize=9)
    ax.tick_params(colors=INK_2, labelsize=8, length=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def load_rows(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    num = ("processes", "threads", "workers", "total_ms", "compute_ms", "stats_ms", "scatter_ms", "halo_ms",
           "reduce_ms", "gather_ms", "comm_ms", "speedup", "efficiency", "throughput_mpix_s")
    for r in rows:
        for k in num:
            if k in r and r[k] != "":
                r[k] = float(r[k])
    return rows


def _series(rows: list[dict]) -> dict[str, list[dict]]:
    """Scaling series per mode, one point per worker count (best config at that count)."""
    out: dict[str, list[dict]] = {}
    for mode in ("openmp", "mpi", "hybrid"):
        best: dict[float, dict] = {}
        for r in rows:
            if r["mode"] == mode and (r["workers"] not in best or r["total_ms"] < best[r["workers"]]["total_ms"]):
                best[r["workers"]] = r
        if best:
            out[mode] = [best[w] for w in sorted(best)]
    return out


def _label_line_ends(ax, ends: list[tuple[float, float, str]]) -> None:
    """Direct labels (x, y, text) at line ends, nudged apart vertically so they never collide."""
    lo, hi = ax.get_ylim()
    # at least ~13 px between labels, however short the chart is
    min_gap = (hi - lo) * max(0.065, 13.0 / max(ax.bbox.height, 1.0))
    placed: list[float] = []
    for x, y, text in sorted(ends, key=lambda e: e[1]):
        ty = y if not placed or y - placed[-1] >= min_gap else placed[-1] + min_gap
        placed.append(ty)
        ax.annotate(text, xy=(x, ty), xytext=(9, 0), textcoords="offset points", va="center", fontsize=8,
                    color=INK, annotation_clip=False)


def plot_speedup(ax, rows: list[dict]) -> None:
    series = _series(rows)
    maxw = max([r["workers"] for r in rows] + [1])
    ax.plot([1, maxw], [1, maxw], color=NEUTRAL, linestyle=(0, (4, 3)), linewidth=1.5, label="Ideal (linear)")
    for mode, pts in series.items():
        xs, ys = [p["workers"] for p in pts], [p["speedup"] for p in pts]
        ax.plot(xs, ys, color=MODE_COLORS[mode], linewidth=2, marker="o", markersize=7,
                markeredgecolor=SURFACE, markeredgewidth=1.5, label=MODE_NAMES[mode])
    style_axes(ax, "Speedup vs. workers", "Workers (processes x threads)", "Speedup over sequential (x)")
    ax.set_xticks(sorted({int(r["workers"]) for r in rows}))
    ax.set_ylim(0, max(maxw, max((r["speedup"] for r in rows), default=1)) * 1.1)
    ax.legend(frameon=False, fontsize=8, loc="upper left", labelcolor=INK_2)
    ax.set_xlim(0.5, maxw * 1.18)
    _label_line_ends(ax, [(p[-1]["workers"], p[-1]["speedup"], f"{MODE_NAMES[m]} {p[-1]['speedup']:.2f}x")
                          for m, p in series.items()])


def plot_efficiency(ax, rows: list[dict]) -> None:
    series = _series(rows)
    ax.axhline(100, color=NEUTRAL, linestyle=(0, (4, 3)), linewidth=1.5, label="Ideal (100 %)")
    for mode, pts in series.items():
        ax.plot([p["workers"] for p in pts], [100 * p["efficiency"] for p in pts], color=MODE_COLORS[mode],
                linewidth=2, marker="o", markersize=7, markeredgecolor=SURFACE, markeredgewidth=1.5,
                label=MODE_NAMES[mode])
    style_axes(ax, "Parallel efficiency", "Workers (processes x threads)", "Efficiency (%)")
    ax.set_xticks(sorted({int(r["workers"]) for r in rows}))
    ax.set_ylim(0, 115)
    ax.legend(frameon=False, fontsize=8, loc="lower left", labelcolor=INK_2)
    maxw = max([r["workers"] for r in rows] + [1])
    ax.set_xlim(0.5, maxw * 1.18)
    _label_line_ends(ax, [(p[-1]["workers"], 100 * p[-1]["efficiency"],
                           f"{MODE_NAMES[m]} {100 * p[-1]['efficiency']:.0f}%") for m, p in series.items()])


def plot_execution_time(ax, rows: list[dict]) -> None:
    ordered = sorted(rows, key=lambda r: r["total_ms"], reverse=True)
    labels = [r["label"] for r in ordered]
    times = [r["total_ms"] for r in ordered]
    colors = [MODE_COLORS.get(r["mode"], NEUTRAL) for r in ordered]
    bars = ax.barh(labels, times, color=colors, height=0.62, edgecolor=SURFACE, linewidth=2)
    style_axes(ax, "Processing time per configuration", "Time (ms) - lower is better", "")
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.spines["bottom"].set_visible(False)
    ax.spines["left"].set_visible(True)
    ax.spines["left"].set_color(AXIS)
    for b, r in zip(bars, ordered):
        ax.text(b.get_width(), b.get_y() + b.get_height() / 2, f"  {r['total_ms']:.0f} ms  ({r['speedup']:.2f}x)",
                va="center", fontsize=8, color=INK)
    ax.set_xlim(0, max(times) * 1.32)
    handles = [plt.Rectangle((0, 0), 1, 1, color=MODE_COLORS[m]) for m in MODE_NAMES]
    ax.legend(handles, ["Sequential", "OpenMP", "MPI", "Hybrid"], frameon=False, fontsize=8, loc="upper right",
              labelcolor=INK_2)


def plot_breakdown(ax, rows: list[dict]) -> None:
    ordered = [r for r in rows if r["mode"] in ("sequential", "openmp")] + \
              [r for r in rows if r["mode"] in ("mpi", "hybrid")]
    labels = [r["label"] for r in ordered]
    parts = {
        "compute": [r["compute_ms"] for r in ordered],
        "stats": [r["stats_ms"] for r in ordered],
        "halo": [r["halo_ms"] for r in ordered],
        "transfer": [r["scatter_ms"] + r["reduce_ms"] + r["gather_ms"] for r in ordered],
    }
    left = [0.0] * len(ordered)
    for key, name, color in SEGMENTS:
        ax.barh(labels, parts[key], left=left, color=color, height=0.62, edgecolor=SURFACE, linewidth=2, label=name)
        left = [a + b for a, b in zip(left, parts[key])]
    for i, r in enumerate(ordered):
        share = 100 * r["comm_ms"] / r["total_ms"] if r["total_ms"] else 0
        if r["mode"] in ("mpi", "hybrid"):
            ax.text(left[i], i, f"  {share:.1f}% comm.", va="center", fontsize=8, color=INK)
    style_axes(ax, "Where the time goes", "Time (ms) - critical path per phase", "")
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.spines["bottom"].set_visible(False)
    ax.invert_yaxis()
    ax.set_xlim(0, max(left) * 1.3)
    ax.legend(frameon=False, fontsize=8, loc="lower right", labelcolor=INK_2)


PLOTS = {
    "execution_time": plot_execution_time,
    "speedup": plot_speedup,
    "efficiency": plot_efficiency,
    "time_breakdown": plot_breakdown,
}


def subtitle(rows: list[dict]) -> str:
    r = rows[0]
    return (f"Image {int(float(r['width']))} x {int(float(r['height']))}  |  pipeline {r['pipeline']}  |  "
            f"best of {r.get('repeats', '?')} runs  |  {r.get('host', '')}")


def render_dashboard(rows: list[dict], fig: Figure | None = None) -> Figure:
    fig = fig or plt.figure(figsize=(15, 10), dpi=110)
    fig.clear()
    fig.patch.set_facecolor(SURFACE)
    axes = fig.subplots(2, 2)
    plot_execution_time(axes[0][0], rows)
    plot_speedup(axes[0][1], rows)
    plot_efficiency(axes[1][0], rows)
    plot_breakdown(axes[1][1], rows)
    fig.text(0.01, 0.99, "PixelFlow performance: Sequential vs OpenMP vs MPI vs Hybrid", ha="left", va="top",
             fontsize=14, fontweight="bold", color=INK)
    fig.text(0.01, 0.935, subtitle(rows), ha="left", va="top", fontsize=9, color=INK_2)
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    return fig


def make_all(csv_path: Path, out_dir: Path) -> list[Path]:
    rows = load_rows(csv_path)
    if not rows:
        raise SystemExit(f"{csv_path} has no rows")
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for name, fn in PLOTS.items():
        fig, ax = plt.subplots(figsize=(8, 5), dpi=130)
        fn(ax, rows)
        fig.text(0.01, 0.005, subtitle(rows), fontsize=7, color=INK_2)
        fig.tight_layout(rect=(0, 0.03, 1, 1))
        p = out_dir / f"{name}.png"
        fig.savefig(p, facecolor="white")
        plt.close(fig)
        written.append(p)
    fig = render_dashboard(rows)
    p = out_dir / "dashboard.png"
    fig.savefig(p, facecolor="white")
    plt.close(fig)
    written.append(p)
    return written


def main() -> None:
    ap = argparse.ArgumentParser(description="Plot PixelFlow benchmark results")
    ap.add_argument("csv", nargs="?", default=str(ROOT / "results" / "benchmark_latest.csv"))
    ap.add_argument("--out", default=str(ROOT / "results" / "figures"))
    a = ap.parse_args()
    for p in make_all(Path(a.csv), Path(a.out)):
        print(f"wrote {p}")


if __name__ == "__main__":
    main()
