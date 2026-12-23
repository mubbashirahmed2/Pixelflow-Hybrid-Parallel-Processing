"""PixelFlow - pfrunner.py

Thin Python wrapper around the C ``pixelflow`` executable. Used by the GUI
and by the benchmark script: it locates the binary and ``mpiexec``, builds the
command line for each execution mode and returns the JSON report as a dict.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"

MODES = ("seq", "omp", "mpi", "hybrid")
MODE_LABELS = {"seq": "Sequential", "omp": "OpenMP", "mpi": "MPI", "hybrid": "Hybrid MPI+OpenMP"}
FILTERS = ("grayscale", "blur", "sharpen", "edge", "invert", "emboss")


class PixelFlowError(RuntimeError):
    """Raised when the executable is missing or a run fails."""


def find_executable() -> Path:
    """Locate the built pixelflow binary (override with PIXELFLOW_EXE)."""
    env = os.environ.get("PIXELFLOW_EXE")
    if env and Path(env).is_file():
        return Path(env)
    exe = "pixelflow.exe" if os.name == "nt" else "pixelflow"
    for cand in (ROOT / "build" / "bin" / "Release" / exe,
                 ROOT / "build" / "bin" / "RelWithDebInfo" / exe,
                 ROOT / "build" / "bin" / "Debug" / exe,
                 ROOT / "build" / "bin" / exe):
        if cand.is_file():
            return cand
    raise PixelFlowError("pixelflow executable not found - build it first with scripts\\build.ps1")


def find_mpiexec() -> str | None:
    """Locate mpiexec (PATH, MSMPI_BIN, default MS-MPI location)."""
    found = shutil.which("mpiexec")
    if found:
        return found
    cands = []
    if os.environ.get("MSMPI_BIN"):
        cands.append(Path(os.environ["MSMPI_BIN"]) / "mpiexec.exe")
    cands.append(Path(r"C:\Program Files\Microsoft MPI\Bin\mpiexec.exe"))
    for c in cands:
        if c.is_file():
            return str(c)
    return None


def build_info() -> dict:
    out = subprocess.run([str(find_executable()), "--info"], capture_output=True, text=True, timeout=60)
    if out.returncode != 0:
        raise PixelFlowError(out.stderr.strip() or "pixelflow --info failed")
    return json.loads(out.stdout)


@dataclass
class RunConfig:
    mode: str = "seq"
    processes: int = 1
    threads: int = 1
    filters: list[str] = field(default_factory=lambda: ["grayscale", "blur", "sharpen", "edge"])
    blur_size: int = 5
    schedule: str = "static"
    input_path: str | None = None
    generate: str | None = None          # e.g. "4096x4096"
    output_path: str | None = None
    repeat: int = 1
    warmup: int = 0
    verify: bool = False

    @property
    def workers(self) -> int:
        return self.processes * self.threads

    def label(self) -> str:
        if self.mode == "seq":
            return "Sequential"
        if self.mode == "omp":
            return f"OpenMP {self.threads}T"
        if self.mode == "mpi":
            return f"MPI {self.processes}P"
        return f"Hybrid {self.processes}Px{self.threads}T"


def build_command(cfg: RunConfig, report_path: str) -> list[str]:
    if cfg.mode not in MODES:
        raise PixelFlowError(f"unknown mode {cfg.mode}")
    exe = str(find_executable())
    args = [exe, "-m", cfg.mode, "-f", ",".join(cfg.filters), "-k", str(cfg.blur_size),
            "-s", cfg.schedule, "-r", str(cfg.repeat), "-w", str(cfg.warmup), "--report", report_path]
    if cfg.mode in ("omp", "hybrid"):
        args += ["-t", str(cfg.threads)]
    if cfg.generate:
        args += ["-g", cfg.generate]
    elif cfg.input_path:
        args += ["-i", cfg.input_path]
    else:
        raise PixelFlowError("no input image given")
    if cfg.output_path:
        args += ["-o", cfg.output_path]
    if cfg.verify:
        args.append("--verify")

    if cfg.mode in ("mpi", "hybrid"):
        mpiexec = find_mpiexec()
        if not mpiexec:
            raise PixelFlowError("mpiexec not found - install MS-MPI (runtime) to use MPI / Hybrid modes")
        args = [mpiexec, "-n", str(cfg.processes)] + args
    return args


def run(cfg: RunConfig, timeout: float = 3600) -> tuple[dict, str]:
    """Execute one configuration. Returns (report dict, console output)."""
    fd, report = tempfile.mkstemp(prefix="pixelflow_", suffix=".json")
    os.close(fd)
    try:
        cmd = build_command(cfg, report)
        flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, creationflags=flags)
        console = proc.stdout + (("\n" + proc.stderr) if proc.stderr.strip() else "")
        if proc.returncode not in (0, 2) or os.path.getsize(report) == 0:
            raise PixelFlowError(f"run failed (exit {proc.returncode}):\n{console.strip()}")
        with open(report, encoding="utf-8") as fh:
            data = json.load(fh)
        data["label"] = cfg.label()
        data["command"] = subprocess.list2cmdline(cmd)
        return data, console
    finally:
        try:
            os.remove(report)
        except OSError:
            pass
