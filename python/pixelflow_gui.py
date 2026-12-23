"""PixelFlow - desktop application (Tkinter + Matplotlib).

    python python/pixelflow_gui.py

* upload any image (PNG / JPEG / BMP / TIFF ...) or use a synthetic test image
* build a filter pipeline (grayscale, blur, sharpen, edge, invert, emboss)
* choose the execution mode, number of MPI processes and OpenMP threads
* see input vs processed image, execution time, speedup, efficiency and a mode comparison
* detailed results: statistics, histogram, timing breakdown, run history
* run the full benchmark and view the results table and performance graphs
"""
from __future__ import annotations

import csv
import os
import queue
import re
import subprocess
import sys
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageTk

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib  # noqa: E402

matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

import pfrunner  # noqa: E402
import plot_results  # noqa: E402
from pfrunner import MODE_LABELS, RunConfig  # noqa: E402

Image.MAX_IMAGE_PIXELS = None  # allow very large images
WORK_DIR = pfrunner.RESULTS_DIR / "gui"

# ------------------------------------------------------------------ palette
BG = "#EEF2F7"          # main background
CARD = "#FFFFFF"        # cards
NAVY = "#0F2C66"        # sidebar
NAVY_HOVER = "#1A3C80"
NAV_TEXT = "#DCE6F7"
NAV_MUTED = "#8FB0E6"
SIDE_CARD = "#F4F7FC"   # settings card in the sidebar
PRIMARY = "#2563EB"     # primary blue
PRIMARY_HOVER = "#1D4ED8"
TEXT = "#1E293B"
MUTED = "#64748B"
BORDER = "#DCE3EE"
FIELD_BORDER = "#CBD5E1"
SUCCESS = "#16A34A"
SUCCESS_DOT = "#22C55E"
WARNING = "#D97706"
PREVIEW_BG = "#F1F5F9"

FONT = "Segoe UI"
F_BODY = (FONT, 9)
F_BOLD = (FONT, 9, "bold")
F_HEAD = (FONT, 10, "bold")

plot_results.set_theme("light")
MODE_COLORS = plot_results.MODE_COLORS                      # keyed by report mode name
MODE_KEY = {"sequential": "seq", "openmp": "omp", "mpi": "mpi", "hybrid": "hybrid"}
REPORT_MODE = {v: k for k, v in MODE_KEY.items()}
MODE_TINT = {"seq": "#EEF3FE", "omp": "#EAF7FD", "mpi": "#F3EFFE", "hybrid": "#EAF8F0"}

# metric tiles: (tile background, icon colour)
TILE_TIME = ("#E8F0FE", "#2F6BF0")
TILE_SPEED = ("#E6F5FC", "#22B5E8")
TILE_EFF = ("#F1ECFE", "#8B5CF6")
TILE_OK = ("#E7F7EE", "#22B866")
TILE_WARN = ("#FEF3E2", "#F59E0B")

PHASES = [("compute", "Filter computation", plot_results.SEGMENTS[0][2]),
          ("stats", "Statistics (reduction)", plot_results.SEGMENTS[1][2]),
          ("halo", "MPI halo exchange", plot_results.SEGMENTS[2][2]),
          ("transfer", "MPI scatter + reduce + gather", plot_results.SEGMENTS[3][2])]
CHARTS = {"Speedup": "speedup", "Efficiency": "efficiency", "Execution time": "execution_time",
          "Time breakdown": "time_breakdown"}

# Segoe MDL2 Assets glyphs (ship with Windows 10/11)
ICONS = {"home": "\ue80f", "chart": "\ue9d2", "console": "\ue756", "about": "\ue946", "image": "\ueb9f",
         "results": "\ue9f9", "gauge": "\uec4a", "filter": "\ue71c", "gear": "\ue713", "play": "\ue768",
         "save": "\ue74e", "clock": "\ue823", "bolt": "\ue945", "pulse": "\ue9d9", "check": "\ue930",
         "warn": "\ue783", "open": "\ue8e5", "magic": "\ue91b"}
_ICON_FONT = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts" / "segmdl2.ttf"


# ================================================================ image helpers
def _ss_rounded(size: tuple[int, int], radius: int, fill: str, outline: str | None = None,
                bg: str | None = None, shadow: int = 0) -> Image.Image:
    """Anti-aliased rounded rectangle (optionally with a soft drop shadow), supersampled 4x."""
    s = 4
    w, h = size
    img = Image.new("RGBA", (w * s, h * s), bg or (0, 0, 0, 0))
    if shadow:
        sh = Image.new("RGBA", img.size, (0, 0, 0, 0))
        ImageDraw.Draw(sh).rounded_rectangle((shadow * s, (shadow + 1) * s, (w - shadow) * s - 1,
                                              (h - shadow + 2) * s - 1), radius=radius * s, fill=(15, 23, 42, 38))
        img = Image.alpha_composite(img, sh.filter(ImageFilter.GaussianBlur(shadow * s * 0.6)))
    m = shadow * s
    ImageDraw.Draw(img).rounded_rectangle((m, m, w * s - 1 - m, h * s - 1 - m), radius=radius * s, fill=fill,
                                          outline=outline, width=s if outline else 0)
    return img.resize((w, h), Image.LANCZOS)


def _glyph(img: Image.Image, char: str, color: str, size: int) -> Image.Image:
    """Draw an icon glyph centred on img."""
    if not _ICON_FONT.is_file():
        return img
    s = 4
    big = img.resize((img.width * s, img.height * s), Image.LANCZOS)
    font = ImageFont.truetype(str(_ICON_FONT), size * s)
    d = ImageDraw.Draw(big)
    l, t, r, b = d.textbbox((0, 0), char, font=font)
    d.text(((big.width - (r - l)) / 2 - l, (big.height - (b - t)) / 2 - t), char, font=font, fill=color)
    return big.resize(img.size, Image.LANCZOS)


def icon(name: str, color: str, size: int = 16) -> Image.Image:
    return _glyph(Image.new("RGBA", (size + 4, size + 4), (0, 0, 0, 0)), ICONS[name], color, size)


def pretty_pipeline(pipeline: str) -> str:
    out = []
    for tok in pipeline.split(","):
        m = re.fullmatch(r"([a-z]+)(\d*)", tok.strip())
        out.append(f"{m.group(1).capitalize()} {m.group(2)}x{m.group(2)}" if m and m.group(2) else tok.capitalize())
    return " > ".join(out)


def fmt_time(ms: float) -> str:
    return f"{ms / 1000:.2f} s" if ms >= 100 else f"{ms:.1f} ms"


# ================================================================== application
class PixelFlowApp(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title("PixelFlow - Hybrid Parallel & Distributed Image Processing")
        sw, sh = self.winfo_screenwidth(), self.winfo_screenheight()
        self.geometry(f"{min(1400, sw - 40)}x{min(880, sh - 80)}+10+10")
        self.minsize(1100, 680)
        if os.name == "nt" and sh < 900:
            self.state("zoomed")
        self.configure(bg=BG)
        WORK_DIR.mkdir(parents=True, exist_ok=True)

        self.events: queue.Queue = queue.Queue()
        self.busy = False
        self.src_image: Image.Image | None = None
        self.out_image: Image.Image | None = None
        self.src_path = ""
        self.input_bmp = WORK_DIR / "input.bmp"
        self.output_bmp = WORK_DIR / "output.bmp"
        self.history: list[dict] = []
        self.bench_rows: list[dict] = []
        self._tk_imgs: dict[str, ImageTk.PhotoImage] = {}
        self._keep: list[ImageTk.PhotoImage] = []   # keeps PhotoImages alive

        self.info = pfrunner.build_info()  # raises PixelFlowError if the engine is not built
        self.mpiexec = pfrunner.find_mpiexec()
        self.mpi_ok = bool(self.info["mpi"] and self.mpiexec)

        self._style()
        self._build_ui()
        self.show_page("images")
        self.after(100, self._poll_events)

    # ================================================================ style
    def _photo(self, img: Image.Image) -> ImageTk.PhotoImage:
        p = ImageTk.PhotoImage(img)
        self._keep.append(p)
        return p

    def _icon(self, name: str, color: str, size: int = 16) -> ImageTk.PhotoImage:
        return self._photo(icon(name, color, size))

    def _frame_style(self, name: str, fill: str, bg: str, radius: int = 10, outline: str | None = None,
                     shadow: int = 0) -> None:
        """ttk frame style drawn as a rounded 9-slice image (cards, tiles)."""
        size = 2 * (radius + shadow) + 24
        img = self._photo(_ss_rounded((size, size), radius, fill, outline, bg, shadow))
        elem = name.replace(".TFrame", ".bg")
        self.style.element_create(elem, "image", img, border=radius + shadow + 2, sticky="nsew")
        self.style.layout(name, [(elem, {"sticky": "nsew"})])
        self.style.configure(name, background=bg)

    def _button_style(self, name: str, fill: str, hover: str, press: str, disabled: str, fg: str, bg: str,
                      outline: str | None = None, font=F_BOLD, padding=(14, 6), anchor="center",
                      radius: int = 6) -> None:
        s = self.style
        imgs = [self._photo(_ss_rounded((28, 28), radius, c, outline, bg)) for c in (fill, hover, press, disabled)]
        elem = name.replace(".TButton", ".Button.border")
        s.element_create(elem, "image", imgs[0], ("disabled", imgs[3]), ("pressed", imgs[2]),
                         ("active", imgs[1]), border=radius + 2, padding=1, sticky="nsew")
        s.layout(name, [(elem, {"sticky": "nsew", "children": [
            ("Button.padding", {"sticky": "nsew", "children": [("Button.label", {"sticky": "nsew"})]})]})])
        s.configure(name, foreground=fg, background=bg, font=font, padding=padding, anchor=anchor)
        s.map(name, foreground=[("disabled", "#94A3B8")])

    def _style(self) -> None:
        s = self.style = ttk.Style(self)
        s.theme_use("clam")
        s.configure(".", background=BG, foreground=TEXT, font=F_BODY, bordercolor=FIELD_BORDER,
                    lightcolor=FIELD_BORDER, darkcolor=FIELD_BORDER, troughcolor=BG, focuscolor=PRIMARY,
                    selectbackground="#DBEAFE", selectforeground=TEXT)

        for prefix, bg in (("Side", SIDE_CARD), ("Card", CARD), ("Page", BG)):
            s.configure(f"{prefix}.TLabel", background=bg, foreground=TEXT)
            s.configure(f"{prefix}Muted.TLabel", background=bg, foreground=MUTED)
            for w in ("TCheckbutton", "TRadiobutton"):
                s.configure(f"{prefix}.{w}", background=bg, foreground=TEXT, indicatorbackground="white",
                            indicatorforeground="white", upperbordercolor="#94A3B8", lowerbordercolor="#94A3B8",
                            padding=(2, 1))
                s.map(f"{prefix}.{w}", background=[("active", bg)],
                      indicatorbackground=[("disabled", "#E2E8F0"), ("selected", PRIMARY), ("pressed", "#DBEAFE")],
                      upperbordercolor=[("selected", PRIMARY)], lowerbordercolor=[("selected", PRIMARY)],
                      foreground=[("disabled", "#94A3B8")])
        s.configure("Side.TSeparator", background=BORDER)

        for w in ("TEntry", "TSpinbox", "TCombobox"):
            s.configure(w, fieldbackground="white", background="white", foreground=TEXT, arrowcolor=MUTED,
                        bordercolor=FIELD_BORDER, lightcolor="white", darkcolor="white", padding=2)
            s.map(w, fieldbackground=[("disabled", "#F1F5F9"), ("readonly", "white")],
                  foreground=[("disabled", "#94A3B8")], bordercolor=[("focus", PRIMARY)],
                  background=[("active", "#F1F5F9")])
        s.map("TCombobox", selectbackground=[("readonly", "white")], selectforeground=[("readonly", TEXT)])
        self.option_add("*TCombobox*Listbox.selectBackground", PRIMARY)
        self.option_add("*TCombobox*Listbox.selectForeground", "white")
        self.option_add("*TCombobox*Listbox.font", F_BODY)

        s.configure("Treeview", background=CARD, fieldbackground=CARD, foreground=TEXT, rowheight=24,
                    bordercolor=BORDER, lightcolor=CARD, darkcolor=CARD, font=F_BODY)
        s.map("Treeview", background=[("selected", "#DBEAFE")], foreground=[("selected", TEXT)])
        s.configure("Treeview.Heading", background="#F8FAFC", foreground=TEXT, font=F_BOLD, relief="flat",
                    bordercolor=BORDER, lightcolor="#F8FAFC", darkcolor="#F8FAFC", padding=(6, 4))
        s.map("Treeview.Heading", background=[("active", "#EEF2F7")])
        s.configure("TScrollbar", background="#E2E8F0", troughcolor=CARD, bordercolor=CARD, arrowcolor=MUTED,
                    lightcolor="#E2E8F0", darkcolor="#E2E8F0")
        s.map("TScrollbar", background=[("active", FIELD_BORDER)])

        # rounded surfaces
        s.configure("Page.TFrame", background=BG)
        s.configure("Navy.TFrame", background=NAVY)
        self._frame_style("Card.TFrame", CARD, BG, radius=12, shadow=4)
        self._frame_style("SideCard.TFrame", SIDE_CARD, NAVY, radius=12)
        self._frame_style("Inner.TFrame", CARD, CARD, radius=10, outline=BORDER)
        for key, (tint, _) in {"Time": TILE_TIME, "Speed": TILE_SPEED, "Eff": TILE_EFF, "Ok": TILE_OK,
                               "Warn": TILE_WARN}.items():
            self._frame_style(f"Tile{key}.TFrame", tint, CARD, radius=10)

        # buttons
        self._button_style("Primary.TButton", PRIMARY, PRIMARY_HOVER, "#1E40AF", "#93B4F5", "white", SIDE_CARD,
                           font=(FONT, 10, "bold"), padding=(14, 7))
        self._button_style("PrimaryCard.TButton", PRIMARY, PRIMARY_HOVER, "#1E40AF", "#93B4F5", "white", CARD,
                           font=F_BOLD, padding=(14, 6))
        self._button_style("Soft.TButton", "#E2E8F0", "#D5DEEA", "#CBD5E1", "#EEF2F7", TEXT, SIDE_CARD,
                           font=F_BOLD, padding=(14, 5))
        self._button_style("Tool.TButton", CARD, "#F1F5F9", "#E2E8F0", "#F8FAFC", TEXT, CARD, outline=FIELD_BORDER,
                           font=F_BODY, padding=(10, 3))
        self._button_style("Nav.TButton", NAVY, NAVY_HOVER, NAVY_HOVER, NAVY, NAV_TEXT, NAVY, font=(FONT, 10),
                           padding=(12, 7), anchor="w", radius=8)
        self._button_style("NavSel.TButton", PRIMARY, PRIMARY, PRIMARY_HOVER, PRIMARY, "white", NAVY,
                           font=(FONT, 10, "bold"), padding=(12, 7), anchor="w", radius=8)
        self._button_style("Tab.TButton", CARD, "#F8FAFC", "#EEF2F7", CARD, TEXT, BG, outline=BORDER,
                           font=(FONT, 9), padding=(16, 6), radius=8)
        self._button_style("TabSel.TButton", PRIMARY, PRIMARY, PRIMARY_HOVER, PRIMARY, "white", BG,
                           font=(FONT, 9, "bold"), padding=(16, 6), radius=8)

    # =================================================================== UI
    def _build_ui(self) -> None:
        side = tk.Frame(self, bg=NAVY, width=258)
        side.pack(side="left", fill="y")
        side.pack_propagate(False)
        self._build_sidebar(side)

        main = tk.Frame(self, bg=BG)
        main.pack(side="left", fill="both", expand=True)
        self._build_topbar(main)
        self.page_host = tk.Frame(main, bg=BG)
        self.page_host.pack(fill="both", expand=True, padx=14, pady=(0, 12))
        self.page_host.rowconfigure(0, weight=1)
        self.page_host.columnconfigure(0, weight=1)
        self.pages: dict[str, tk.Frame] = {}
        for name, builder in (("images", self._build_home_page), ("results", self._build_results_page),
                              ("benchmark", self._build_benchmark_page), ("console", self._build_console_page),
                              ("about", self._build_about_page)):
            f = tk.Frame(self.page_host, bg=BG)
            f.grid(row=0, column=0, sticky="nsew")
            self.pages[name] = f
            builder(f)

    # ---------------------------------------------------------------- sidebar
    def _build_sidebar(self, side: tk.Frame) -> None:
        logo = tk.Frame(side, bg=NAVY)
        logo.pack(fill="x", padx=16, pady=(16, 12))
        mark = _ss_rounded((38, 38), 9, PRIMARY)
        grad = Image.linear_gradient("L").resize((38, 38)).rotate(45)
        mark = Image.composite(_ss_rounded((38, 38), 9, "#22B5E8"), mark, grad)
        d = ImageDraw.Draw(mark)
        d.text((19, 19), "P", fill="white", anchor="mm", font=ImageFont.truetype("segoeuib.ttf", 24)
               if Path(os.environ.get("WINDIR", r"C:\Windows"), "Fonts", "segoeuib.ttf").is_file()
               else ImageFont.load_default())
        tk.Label(logo, image=self._photo(mark), bg=NAVY).grid(row=0, column=0, rowspan=2, padx=(0, 10))
        tk.Label(logo, text="PixelFlow", bg=NAVY, fg="white", font=(FONT, 17, "bold")).grid(row=0, column=1,
                                                                                         sticky="sw")
        tk.Label(logo, text="Process. Parallelize. Perform.", bg=NAVY, fg=NAV_MUTED,
                 font=(FONT, 8, "italic")).grid(row=1, column=1, sticky="nw")

        nav = tk.Frame(side, bg=NAVY)
        nav.pack(fill="x", padx=12)
        self.nav_btns: dict[str, ttk.Button] = {}
        for page, text, ic in (("images", "Home", "home"), ("benchmark", "Benchmark", "chart"),
                               ("console", "Console", "console"), ("about", "About", "about")):
            b = ttk.Button(nav, text=f"  {text}", image=self._icon(ic, NAV_TEXT), compound="left",
                           style="Nav.TButton", command=lambda p=page: self.show_page(p))
            b.pack(fill="x", pady=1)
            self.nav_btns[page] = b

        card = ttk.Frame(side, style="SideCard.TFrame", padding=(14, 10, 14, 12))
        card.pack(side="bottom", fill="x", padx=10, pady=10)
        self._build_settings(card)

    def _side_heading(self, parent, row: int, text: str, ic: str) -> None:
        tk.Label(parent, text=f" {text}", image=self._icon(ic, TEXT, 14), compound="left", bg=SIDE_CARD, fg=TEXT,
                 font=F_HEAD).grid(row=row, column=0, columnspan=4, sticky="w", pady=(0, 3))

    def _build_settings(self, f: ttk.Frame) -> None:
        f.columnconfigure((0, 1, 2, 3), weight=1)
        # ---- filters
        self._side_heading(f, 0, "Filter Pipeline", "filter")
        self.filter_vars = {}
        defaults = {"grayscale": True, "blur": True, "sharpen": True, "edge": True}
        for i, name in enumerate(pfrunner.FILTERS):
            v = tk.BooleanVar(value=defaults.get(name, False))
            self.filter_vars[name] = v
            ttk.Checkbutton(f, text=name.capitalize(), variable=v, style="Side.TCheckbutton").grid(
                row=1 + i // 2, column=(i % 2) * 2, columnspan=2, sticky="w")
        ttk.Label(f, text="Blur Kernel:", style="Side.TLabel").grid(row=4, column=0, columnspan=2, sticky="w",
                                                                    pady=(4, 0))
        self.blur_size = tk.IntVar(value=5)
        ttk.Combobox(f, textvariable=self.blur_size, values=[3, 5, 7, 9, 11, 15, 21, 31], width=6,
                     state="readonly").grid(row=4, column=2, columnspan=2, sticky="ew", pady=(4, 0))
        ttk.Separator(f, style="Side.TSeparator").grid(row=5, column=0, columnspan=4, sticky="ew", pady=8)

        # ---- execution
        self._side_heading(f, 6, "Execution Mode", "gear")
        self.mode = tk.StringVar(value="omp")
        for i, m in enumerate(pfrunner.MODES):
            rb = ttk.Radiobutton(f, text=MODE_LABELS[m].replace("+", " + "), variable=self.mode, value=m,
                                 style="Side.TRadiobutton", command=self._update_mode_controls)
            rb.grid(row=7 + i, column=0, columnspan=4, sticky="w")
            if m in ("mpi", "hybrid") and not self.mpi_ok:
                rb.state(["disabled"])

        self.procs = tk.IntVar(value=2)
        self.threads = tk.IntVar(value=self.info["hardware_threads"])
        self.repeat = tk.IntVar(value=1)
        self.schedule = tk.StringVar(value="static")
        r = 11
        ttk.Label(f, text="Processes:", style="Side.TLabel").grid(row=r, column=0, sticky="w", pady=(5, 0))
        self.procs_spin = ttk.Spinbox(f, from_=1, to=64, textvariable=self.procs, width=4)
        self.procs_spin.grid(row=r, column=1, sticky="w", pady=(5, 0))
        ttk.Label(f, text="Threads:", style="Side.TLabel").grid(row=r, column=2, sticky="e", padx=(0, 4),
                                                                pady=(5, 0))
        self.threads_spin = ttk.Spinbox(f, from_=1, to=128, textvariable=self.threads, width=4)
        self.threads_spin.grid(row=r, column=3, sticky="e", pady=(5, 0))
        ttk.Label(f, text="Schedule:", style="Side.TLabel").grid(row=r + 1, column=0, sticky="w", pady=(5, 0))
        ttk.Combobox(f, textvariable=self.schedule, values=["static", "dynamic", "guided"], width=7,
                     state="readonly").grid(row=r + 1, column=1, sticky="w", pady=(5, 0))
        ttk.Label(f, text="Runs:", style="Side.TLabel").grid(row=r + 1, column=2, sticky="e", padx=(0, 4),
                                                             pady=(5, 0))
        ttk.Spinbox(f, from_=1, to=20, textvariable=self.repeat, width=4).grid(row=r + 1, column=3, sticky="e",
                                                                               pady=(5, 0))
        self.verify = tk.BooleanVar(value=True)
        ttk.Checkbutton(f, text="Verify vs sequential", variable=self.verify, style="Side.TCheckbutton").grid(
            row=r + 2, column=0, columnspan=4, sticky="w", pady=(6, 0))
        self._update_mode_controls()

        # ---- actions
        self.run_btn = ttk.Button(f, text="  Run PixelFlow", image=self._icon("play", "white", 14), compound="left",
                                  style="Primary.TButton", command=self.run_processing)
        self.run_btn.grid(row=r + 3, column=0, columnspan=4, sticky="ew", pady=(10, 0))
        ttk.Button(f, text="  Save Image", image=self._icon("save", TEXT, 14), compound="left", style="Soft.TButton",
                   command=self.save_output).grid(row=r + 4, column=0, columnspan=4, sticky="ew", pady=(6, 0))

    # ----------------------------------------------------------------- top bar
    def _build_topbar(self, main: tk.Frame) -> None:
        bar = tk.Frame(main, bg=BG)
        bar.pack(fill="x", padx=14, pady=(14, 10))
        self.tab_btns: dict[str, tuple[ttk.Button, ImageTk.PhotoImage, ImageTk.PhotoImage]] = {}
        for page, text, ic in (("images", "Images", "image"), ("results", "Results", "results"),
                               ("benchmark", "Benchmark", "gauge"), ("console", "Console", "console")):
            normal, sel = self._icon(ic, TEXT, 14), self._icon(ic, "white", 14)
            b = ttk.Button(bar, text=f" {text}", image=normal, compound="left", style="Tab.TButton",
                           command=lambda p=page: self.show_page(p))
            b.pack(side="left", padx=(0, 6))
            self.tab_btns[page] = (b, normal, sel)

        right = tk.Frame(bar, bg=BG)
        right.pack(side="right")
        self.dot = tk.Canvas(right, width=12, height=12, bg=BG, highlightthickness=0)
        self.dot.pack(side="left", padx=(0, 6))
        self._dot = self.dot.create_oval(1, 1, 11, 11, fill=SUCCESS_DOT, outline="")
        self.status = tk.StringVar(value="Engine Ready")
        tk.Label(right, textvariable=self.status, bg=BG, fg=TEXT, font=F_BODY).pack(side="left")

    def show_page(self, page: str) -> None:
        self.pages[page].tkraise()
        for p, (b, normal, sel) in self.tab_btns.items():
            on = p == page
            b.configure(style="TabSel.TButton" if on else "Tab.TButton", image=sel if on else normal)
        home = "images" if page in ("images", "results") else page
        for p, b in self.nav_btns.items():
            b.configure(style="NavSel.TButton" if p == home else "Nav.TButton")
        if page == "benchmark":
            self.after(50, self._draw_bench_chart)

    # ---------------------------------------------------------------- helpers
    def _card(self, parent, title: str | None = None, ic: str | None = None, **grid) -> tuple[ttk.Frame, tk.Frame]:
        """Rounded white card; returns (card, header frame or None)."""
        card = ttk.Frame(parent, style="Card.TFrame", padding=(16, 12, 16, 14))
        if grid:
            card.grid(**grid)
        head = None
        if title:
            head = tk.Frame(card, bg=CARD)
            head.pack(fill="x", pady=(0, 8))
            kw = {"image": self._icon(ic, TEXT, 15), "compound": "left"} if ic else {}
            tk.Label(head, text=f" {title}" if ic else title, bg=CARD, fg=TEXT, font=F_HEAD, **kw).pack(side="left")
        return card, head

    def _canvas(self, parent, fig: Figure) -> FigureCanvasTkAgg:
        c = FigureCanvasTkAgg(fig, master=parent)
        c.get_tk_widget().configure(bg=CARD, highlightthickness=0)
        c.get_tk_widget().pack(fill="both", expand=True)
        return c

    @staticmethod
    def _redraw(canvas: FigureCanvasTkAgg) -> None:
        # the Agg buffer can be a pixel shorter than the Tk image (inch rounding): blank the image first
        # so no stale row from an earlier, larger drawing survives at the bottom edge
        canvas._tkphoto.blank()
        canvas.draw_idle()

    @staticmethod
    def _placeholder(fig: Figure, text: str) -> None:
        fig.clear()
        fig.text(0.5, 0.5, text, ha="center", va="center", color=MUTED, fontsize=9, family=FONT)

    def _make_tree(self, parent, cols: list[tuple[str, str, int]], height: int) -> ttk.Treeview:
        box = tk.Frame(parent, bg=CARD)
        box.pack(fill="both", expand=True)
        tree = ttk.Treeview(box, columns=[c[0] for c in cols], show="headings", height=height)
        for key, head, width in cols:
            tree.heading(key, text=head, anchor="w" if key == "config" else "e")
            tree.column(key, width=width, anchor="w" if key == "config" else "e", stretch=key == "config")
        for m, tint in MODE_TINT.items():
            tree.tag_configure(m, background=tint)
        sb = ttk.Scrollbar(box, command=tree.yview)
        tree.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        tree.pack(side="left", fill="both", expand=True)
        return tree

    # ------------------------------------------------------------------ pages
    def _image_card(self, parent, col: int, title: str, ic: str) -> tuple[tk.Label, tk.StringVar, tk.Frame,
                                                                           tk.StringVar]:
        card, _ = self._card(parent, row=0, column=col, sticky="nsew", padx=(0, 6) if col == 0 else (6, 0))
        head = tk.Frame(card, bg=CARD)
        head.pack(fill="x", pady=(0, 8))
        cap = tk.StringVar(value=title)
        tk.Label(head, textvariable=cap, image=self._icon(ic, TEXT, 15), compound="left", bg=CARD, fg=TEXT,
                 font=F_HEAD, anchor="w").pack(side="left", fill="x", expand=True)
        note = tk.StringVar(value="")
        tk.Label(card, textvariable=note, bg=CARD, fg=MUTED, font=F_BODY, anchor="w").pack(side="bottom", fill="x",
                                                                                         pady=(6, 0))
        lbl = tk.Label(card, bg=PREVIEW_BG, fg=MUTED, text="No image", font=(FONT, 10), width=1, height=1)
        lbl.pack(fill="both", expand=True)
        lbl.bind("<Configure>", lambda _e: self._refresh_previews())
        return lbl, cap, head, note

    def _build_home_page(self, page: tk.Frame) -> None:
        page.columnconfigure((0, 1), weight=1, uniform="img")
        page.rowconfigure(0, weight=1)

        self.src_lbl, self.src_cap, head, self.src_note = self._image_card(page, 0, " Input Image", "image")
        self.src_kind = tk.StringVar(value="synthetic")
        self.gen_size = tk.StringVar(value="2048x2048")
        ttk.Button(head, text="Test pattern", style="Tool.TButton", command=self.use_synthetic).pack(side="right")
        ttk.Combobox(head, textvariable=self.gen_size, width=10, values=[
            "1024x1024", "2048x2048", "4096x4096", "8192x8192"]).pack(side="right", padx=6)
        ttk.Button(head, text="Open image...", style="Tool.TButton", command=self.open_image).pack(side="right")
        self.out_lbl, self.out_cap, _, self.out_note = self._image_card(page, 1, " Processed Image", "magic")
        self._on_source_change()

        # ---- performance results
        perf = ttk.Frame(page, style="Card.TFrame", padding=(16, 10, 16, 14))
        perf.grid(row=1, column=0, columnspan=2, sticky="nsew", pady=(12, 0))
        head = tk.Frame(perf, bg=CARD)
        head.pack(fill="x")
        tk.Label(head, text=" Performance Results", image=self._icon("chart", PRIMARY, 15), compound="left",
                 bg=CARD, fg=TEXT, font=F_HEAD).pack(side="left")
        self.perf_note = tk.StringVar(value="")
        tk.Label(head, textvariable=self.perf_note, bg=CARD, fg=MUTED, font=F_BODY).pack(side="right")
        tk.Frame(perf, bg=PRIMARY, height=2, width=150).pack(anchor="w", pady=(4, 0))
        tk.Frame(perf, bg=BORDER, height=1).pack(fill="x", pady=(0, 10))

        body = tk.Frame(perf, bg=CARD)
        body.pack(fill="both", expand=True)
        tiles = tk.Frame(body, bg=CARD)
        tiles.pack(side="left", fill="y")
        self.tile_vals: dict[str, tk.StringVar] = {}
        self.tile_widgets: dict[str, tuple[ttk.Frame, tk.Label, tk.Label, tk.Label]] = {}
        for i, (key, caption, ic, colors, style) in enumerate((
                ("time", "Execution Time", "clock", TILE_TIME, "TileTime"),
                ("speed", "Speedup", "bolt", TILE_SPEED, "TileSpeed"),
                ("eff", "Efficiency", "pulse", TILE_EFF, "TileEff"),
                ("status", "Status", "check", TILE_OK, "TileOk"))):
            self._tile(tiles, i // 2, i % 2, key, caption, ic, colors, style)
        tiles.rowconfigure((0, 1), weight=1)

        chart = ttk.Frame(body, style="Inner.TFrame", padding=(8, 6, 8, 6))
        chart.pack(side="left", fill="both", expand=True, padx=(12, 0))
        self.cmp_fig = Figure(figsize=(5, 2.2), dpi=100, facecolor=CARD, layout="tight")
        self.cmp_canvas = self._canvas(chart, self.cmp_fig)
        self._draw_compare_chart()

    def _tile(self, parent, row: int, col: int, key: str, caption: str, ic: str, colors: tuple[str, str],
              style: str) -> None:
        tint, accent = colors
        t = ttk.Frame(parent, style=f"{style}.TFrame", padding=(12, 10, 16, 10))
        t.grid(row=row, column=col, sticky="nsew", padx=(0, 10) if col == 0 else 0, pady=(0, 10) if row == 0 else 0)
        badge = self._photo(_glyph(_ss_rounded((38, 38), 9, accent, bg=tint), ICONS[ic], "white", 18))
        b = tk.Label(t, image=badge, bg=tint)
        b.grid(row=0, column=0, rowspan=2, padx=(0, 10))
        c = tk.Label(t, text=caption, bg=tint, fg=MUTED, font=F_BODY)
        c.grid(row=0, column=1, sticky="sw")
        var = tk.StringVar(value="-")
        v = tk.Label(t, textvariable=var, bg=tint, fg=TEXT, font=(FONT, 16, "bold"), width=9, anchor="w")
        v.grid(row=1, column=1, sticky="nw")
        self.tile_vals[key] = var
        self.tile_widgets[key] = (t, b, c, v)

    def _set_status_tile(self, text: str, ok: bool) -> None:
        tint, accent = TILE_OK if ok else TILE_WARN
        frame, badge_lbl, cap, val = self.tile_widgets["status"]
        frame.configure(style="TileOk.TFrame" if ok else "TileWarn.TFrame")
        badge = self._photo(_glyph(_ss_rounded((38, 38), 9, accent, bg=tint), ICONS["check" if ok else "warn"],
                                   "white", 18))
        for w in (badge_lbl, cap, val):
            w.configure(bg=tint)
        badge_lbl.configure(image=badge)
        val.configure(fg=SUCCESS if ok else WARNING)
        self.tile_vals["status"].set(text)

    def _build_results_page(self, page: tk.Frame) -> None:
        comp, head = self._card(page, "Run comparison", "results")
        comp.pack(side="bottom", fill="x", pady=(12, 0))
        tk.Label(head, text="   speedup is measured against the sequential reference of each run", bg=CARD,
                 fg=MUTED, font=F_BODY).pack(side="left")
        ttk.Button(head, text="Clear", style="Tool.TButton", command=self.clear_history).pack(side="right")
        self.hist_tree = self._make_tree(comp, [
            ("config", "Configuration", 200), ("workers", "Workers", 70), ("total", "Total (ms)", 100),
            ("compute", "Compute (ms)", 100), ("comm", "Comm. (ms)", 100), ("speedup", "Speedup", 80),
            ("eff", "Efficiency", 90), ("check", "Output", 110)], height=4)

        top = tk.Frame(page, bg=BG)
        top.pack(side="top", fill="both", expand=True)
        left, _ = self._card(top, "Last run", "about")
        left.pack(side="left", fill="y")
        box = tk.Frame(left, bg=CARD)
        box.pack(fill="y", expand=True)
        self.metrics = ttk.Treeview(box, columns=("v",), show="tree", height=8)
        self.metrics.column("#0", width=150)
        self.metrics.column("v", width=200)
        msb = ttk.Scrollbar(box, command=self.metrics.yview)
        self.metrics.configure(yscrollcommand=msb.set)
        msb.pack(side="right", fill="y")
        self.metrics.pack(side="left", fill="y", expand=True)

        right, _ = self._card(top)
        right.pack(side="left", fill="both", expand=True, padx=(12, 0))
        self.res_fig = Figure(figsize=(6, 3.6), dpi=100, facecolor=CARD, layout="tight")
        self.res_canvas = self._canvas(right, self.res_fig)
        self._placeholder(self.res_fig, "Run PixelFlow to see the histogram and timing breakdown.")

    def _build_benchmark_page(self, page: tk.Frame) -> None:
        tools, _ = self._card(page)
        tools.pack(fill="x")
        row = tk.Frame(tools, bg=CARD)
        row.pack(fill="x")

        def field(label: str, widget_factory) -> None:
            ttk.Label(row, text=label, style="Card.TLabel").pack(side="left")
            widget_factory().pack(side="left", padx=(4, 14))

        self.bench_size = tk.StringVar(value="3072x3072")
        self.bench_workers = tk.IntVar(value=self.info["hardware_threads"])
        self.bench_repeat = tk.IntVar(value=3)
        self.bench_verify = tk.BooleanVar(value=True)
        field("Image size", lambda: ttk.Combobox(row, textvariable=self.bench_size, width=11, values=[
            "2048x2048", "3072x3072", "4096x4096", "8192x8192"]))
        field("Max workers", lambda: ttk.Spinbox(row, from_=1, to=64, textvariable=self.bench_workers, width=5))
        field("Repetitions", lambda: ttk.Spinbox(row, from_=1, to=20, textvariable=self.bench_repeat, width=5))
        ttk.Checkbutton(row, text="Verify outputs", variable=self.bench_verify, style="Card.TCheckbutton").pack(
            side="left", padx=(0, 14))
        self.bench_btn = ttk.Button(row, text="  Run benchmark", image=self._icon("play", "white", 13),
                                    compound="left", style="PrimaryCard.TButton", command=self.run_benchmark)
        self.bench_btn.pack(side="left")
        ttk.Button(row, text="Open figures folder", style="Tool.TButton", command=self.open_figures).pack(
            side="right")
        ttk.Button(row, text="Load CSV...", style="Tool.TButton", command=self.load_csv).pack(side="right", padx=6)

        table, head = self._card(page, " ", None)
        table.pack(fill="x", pady=(12, 0))
        self.bench_title = tk.StringVar(value="Results - no benchmark loaded yet")
        for w in head.winfo_children():
            w.destroy()
        tk.Label(head, textvariable=self.bench_title, image=self._icon("results", TEXT, 15), compound="left",
                 bg=CARD, fg=TEXT, font=F_HEAD, anchor="w").pack(fill="x")
        self.bench_tree = self._make_tree(table, [
            ("config", "Configuration", 180), ("workers", "Workers", 70), ("total", "Time (ms)", 100),
            ("speedup", "Speedup", 80), ("eff", "Efficiency", 90), ("comm", "Comm. share", 100),
            ("imb", "Load imbalance", 110), ("check", "Output", 100)], height=6)

        chart, head = self._card(page, "Chart", "chart")
        chart.pack(fill="both", expand=True, pady=(12, 0))
        self.chart_kind = tk.StringVar(value="Speedup")
        cb = ttk.Combobox(head, textvariable=self.chart_kind, values=list(CHARTS), state="readonly", width=16)
        cb.pack(side="left", padx=10)
        cb.bind("<<ComboboxSelected>>", lambda _e: self._draw_bench_chart())
        self.bench_fig = Figure(figsize=(9, 4), dpi=100, facecolor=CARD, layout="tight")
        self.bench_canvas = self._canvas(chart, self.bench_fig)
        self._placeholder(self.bench_fig, "Run a benchmark or load a CSV to see the performance graphs.")
        self._resize_job = None

        def on_resize(_e) -> None:  # redraw (debounced) when the window size changes
            if self._resize_job:
                self.after_cancel(self._resize_job)
            self._resize_job = self.after(250, self._draw_bench_chart)

        self.bench_canvas.get_tk_widget().bind("<Configure>", on_resize, add="+")

        latest = pfrunner.RESULTS_DIR / "benchmark_latest.csv"
        if latest.is_file():
            self.after(300, lambda: self._show_benchmark(latest, quiet=True))

    def _build_console_page(self, page: tk.Frame) -> None:
        card, _ = self._card(page, "Engine console", "console")
        card.pack(fill="both", expand=True)
        box = tk.Frame(card, bg=CARD, highlightbackground=BORDER, highlightthickness=1)
        box.pack(fill="both", expand=True)
        self.console = tk.Text(box, bg="#F8FAFC", fg=TEXT, insertbackground=TEXT, font=("Consolas", 9),
                               relief="flat", padx=10, pady=8, borderwidth=0)
        sb = ttk.Scrollbar(box, command=self.console.yview)
        self.console.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        self.console.pack(fill="both", expand=True)

    def _build_about_page(self, page: tk.Frame) -> None:
        card, _ = self._card(page, "About PixelFlow", "about")
        card.pack(fill="both", expand=True)
        body = tk.Frame(card, bg=CARD)
        body.pack(fill="both", expand=True)
        tk.Label(body, text="Hybrid Parallel and Distributed Image Processing System", bg=CARD, fg=TEXT,
                 font=(FONT, 13, "bold")).pack(anchor="w", pady=(4, 6))
        text = ("PixelFlow applies image filters (grayscale, Gaussian blur, sharpen, Sobel edge, invert, emboss) "
                "with a C engine in four execution modes and measures how well each one scales.")
        tk.Label(body, text=text, bg=CARD, fg=MUTED, font=(FONT, 10), wraplength=900, justify="left").pack(
            anchor="w", pady=(0, 14))
        for mode, name, desc in (
                ("sequential", "Sequential", "single thread - the reference result and baseline time"),
                ("openmp", "OpenMP", "shared memory: rows are split between threads (static / dynamic / guided)"),
                ("mpi", "MPI", "distributed memory: row blocks scattered to processes, halo rows exchanged, "
                               "results gathered, statistics combined with MPI_Reduce"),
                ("hybrid", "Hybrid MPI + OpenMP", "MPI processes between nodes, OpenMP threads inside each one")):
            row = tk.Frame(body, bg=CARD)
            row.pack(anchor="w", pady=3)
            tk.Frame(row, bg=MODE_COLORS[mode], width=12, height=12).pack(side="left", padx=(0, 10))
            tk.Label(row, text=name, bg=CARD, fg=TEXT, font=F_BOLD, width=20, anchor="w").pack(side="left")
            tk.Label(row, text=desc, bg=CARD, fg=TEXT, font=(FONT, 10)).pack(side="left")

        tk.Frame(body, bg=BORDER, height=1).pack(fill="x", pady=16)
        tk.Label(body, text="Engine", bg=CARD, fg=TEXT, font=F_HEAD).pack(anchor="w", pady=(0, 6))
        grid = tk.Frame(body, bg=CARD)
        grid.pack(anchor="w")
        rows = (("Version", self.info["version"]),
                ("OpenMP", "available" if self.info["openmp"] else "not available"),
                ("MPI", f"available ({self.mpiexec})" if self.mpi_ok else "not available"),
                ("Hardware threads", str(self.info["hardware_threads"])),
                ("Image I/O", str(self.info.get("image_backend", "built-in"))),
                ("Executable", str(pfrunner.find_executable())))
        for i, (k, v) in enumerate(rows):
            tk.Label(grid, text=k, bg=CARD, fg=MUTED, font=F_BODY).grid(row=i, column=0, sticky="w", padx=(0, 24))
            ok = not v.startswith("not")
            tk.Label(grid, text=v, bg=CARD, fg=TEXT if ok else WARNING, font=F_BODY).grid(row=i, column=1,
                                                                                         sticky="w", pady=1)

    # ============================================================= state helpers
    def log(self, text: str) -> None:
        self.console.insert("end", text.rstrip() + "\n")
        self.console.see("end")

    def _set_status(self, msg: str, kind: str = "ok") -> None:
        """Top-right indicator: green = ready/done, amber = busy or problem."""
        self.status.set(msg)
        self.dot.itemconfigure(self._dot, fill=SUCCESS_DOT if kind == "ok" else "#F59E0B")

    def _on_source_change(self) -> None:
        if self.src_kind.get() == "synthetic":
            self.src_lbl.configure(image="", text=f"Synthetic {self.gen_size.get()} test pattern\n"
                                                  "(generated by the C engine)")
            self.src_note.set(f"Test pattern {self.gen_size.get()}  |  choose Open image... to process your own picture")
        self._refresh_previews()

    def use_synthetic(self) -> None:
        self.src_kind.set("synthetic")
        self._on_source_change()

    def _update_mode_controls(self) -> None:
        m = self.mode.get()
        self.procs_spin.state(["!disabled"] if m in ("mpi", "hybrid") else ["disabled"])
        self.threads_spin.state(["!disabled"] if m in ("omp", "hybrid") else ["disabled"])

    def _set_busy(self, busy: bool, msg: str = "", kind: str = "ok") -> None:
        self.busy = busy
        for b in (self.run_btn, self.bench_btn):
            b.state(["disabled"] if busy else ["!disabled"])
        if msg:
            self._set_status(msg, "busy" if busy else kind)

    def _fit(self, img: Image.Image, lbl: tk.Label) -> ImageTk.PhotoImage:
        w, h = max(lbl.winfo_width() - 8, 50), max(lbl.winfo_height() - 8, 50)
        im = img.copy()
        im.thumbnail((w, h), Image.LANCZOS)
        return ImageTk.PhotoImage(im)

    def _refresh_previews(self) -> None:
        src = self.src_image if self.src_kind.get() == "file" else None
        for key, img, lbl in (("src", src, self.src_lbl), ("out", self.out_image, self.out_lbl)):
            if img is not None:
                self._tk_imgs[key] = self._fit(img, lbl)
                lbl.configure(image=self._tk_imgs[key], text="")

    # ============================================================= actions
    def open_image(self) -> None:
        path = filedialog.askopenfilename(title="Open image", filetypes=[
            ("Images", "*.png *.jpg *.jpeg *.bmp *.tif *.tiff *.ppm *.pgm *.webp"), ("All files", "*.*")])
        if not path:
            return
        try:
            img = Image.open(path)
            img.load()
        except Exception as e:  # noqa: BLE001
            messagebox.showerror("PixelFlow", f"Could not open image:\n{e}")
            return
        self.src_path = path
        self.src_image = img.convert("L") if img.mode in ("L", "I;16", "I") else img.convert("RGB")
        self.src_kind.set("file")
        self.src_note.set(f"{Path(path).name}  |  {img.width} x {img.height}  |  {img.width * img.height / 1e6:.1f} MP")
        self._refresh_previews()
        self._set_status(f"Loaded {Path(path).name}")

    def _pipeline(self) -> list[str]:
        return [f for f in pfrunner.FILTERS if self.filter_vars[f].get()]

    def run_processing(self) -> None:
        if self.busy:
            return
        filters = self._pipeline()
        if not filters:
            messagebox.showwarning("PixelFlow", "Select at least one filter.")
            return
        mode = self.mode.get()
        try:
            procs = int(self.procs.get()) if mode in ("mpi", "hybrid") else 1
            threads = int(self.threads.get()) if mode in ("omp", "hybrid") else 1
            blur = int(self.blur_size.get())
            repeat = int(self.repeat.get())
        except (tk.TclError, ValueError):
            messagebox.showwarning("PixelFlow", "Processes, threads, blur size and runs must be numbers.")
            return
        cfg = RunConfig(mode=mode, processes=procs, threads=threads, filters=filters, blur_size=blur,
                        schedule=self.schedule.get(), output_path=str(self.output_bmp), repeat=repeat,
                        verify=self.verify.get())
        if self.src_kind.get() == "file":
            if self.src_image is None:
                messagebox.showwarning("PixelFlow", "Open an image first (or use the test pattern).")
                return
            cfg.input_path = str(self.input_bmp)
        else:
            cfg.generate = self.gen_size.get().strip()
        self._set_busy(True, f"Running {cfg.label()} ...")
        self.tile_vals["status"].set("Running...")
        self.show_page("images")

        def work() -> None:
            try:
                if cfg.input_path:  # the engine reads BMP natively - convert whatever the user opened
                    self.src_image.save(self.input_bmp)
                rep, console = pfrunner.run(cfg)
                with Image.open(self.output_bmp) as raw:  # 8-bit BMP opens as palette mode
                    out = raw.convert("L" if rep["channels_out"] == 1 else "RGB")
                self.events.put(("run_done", rep, console, out))
            except Exception as e:  # noqa: BLE001
                self.events.put(("error", str(e)))

        threading.Thread(target=work, daemon=True).start()

    def save_output(self) -> None:
        if self.out_image is None:
            messagebox.showinfo("PixelFlow", "Run PixelFlow first.")
            return
        path = filedialog.asksaveasfilename(defaultextension=".png", filetypes=[
            ("PNG", "*.png"), ("JPEG", "*.jpg"), ("BMP", "*.bmp"), ("TIFF", "*.tif")])
        if path:
            self.out_image.save(path)
            self._set_status(f"Saved {Path(path).name}")

    def clear_history(self) -> None:
        self.history.clear()
        self.hist_tree.delete(*self.hist_tree.get_children())
        self._draw_compare_chart()

    def run_benchmark(self) -> None:
        if self.busy:
            return
        cmd = [sys.executable, "-u", str(Path(__file__).with_name("benchmark.py")), "--size", self.bench_size.get(),
               "--max-workers", str(self.bench_workers.get()), "--repeat", str(self.bench_repeat.get()),
               "--filters", ",".join(self._pipeline() or ["grayscale", "blur", "sharpen", "edge"]),
               "--blur-size", str(self.blur_size.get())]
        if self.bench_verify.get():
            cmd.append("--verify")
        self._set_busy(True, "Benchmark running ...")
        self.show_page("console")
        self.log("$ " + subprocess.list2cmdline(cmd))

        def work() -> None:
            flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                    creationflags=flags)
            for line in proc.stdout:
                self.events.put(("log", line))
            self.events.put(("bench_done", proc.wait()))

        threading.Thread(target=work, daemon=True).start()

    def load_csv(self) -> None:
        path = filedialog.askopenfilename(initialdir=pfrunner.RESULTS_DIR, filetypes=[("CSV", "*.csv")])
        if path:
            self._show_benchmark(Path(path))

    def open_figures(self) -> None:
        d = pfrunner.RESULTS_DIR / "figures"
        d.mkdir(parents=True, exist_ok=True)
        if os.name == "nt":
            os.startfile(d)  # noqa: S606
        else:
            subprocess.Popen(["xdg-open", str(d)])

    # =========================================================== rendering
    def _show_run(self, rep: dict, console: str, out: Image.Image) -> None:
        self.log("$ " + rep["command"])
        self.log(console)
        self.out_image = out
        self.out_cap.set(f" Processed Image - {pretty_pipeline(rep['pipeline'])}")
        self.out_note.set(f"{rep['label']}  |  {rep['width']} x {rep['height']}  |  "
                          f"{'grayscale' if rep['channels_out'] == 1 else 'colour'} output")
        t, s, v = rep["timings_ms"], rep["stats"], rep["verification"]
        if self.src_kind.get() == "synthetic":
            self.src_lbl.configure(image="", text=f"Synthetic {rep['width']} x {rep['height']} test pattern\n"
                                                  "(generated by the C engine)")
            self.src_note.set(f"Test pattern {rep['width']} x {rep['height']}")
        self._refresh_previews()

        # ---- tiles
        self.tile_vals["time"].set(fmt_time(t["total"]))
        self.tile_vals["speed"].set(f"{v['speedup']:.2f}x" if v["performed"] else "-")
        self.tile_vals["eff"].set(f"{100 * v['efficiency']:.1f}%" if v["performed"] else "-")
        ok = not v["performed"] or v["image_identical"]
        self._set_status_tile("Completed" if ok else "Mismatch", ok)
        self.perf_note.set(f"{rep['label']}  |  {rep['workers']} workers  |  {rep['width']} x {rep['height']}"
                           + ("  |  output identical to sequential" if v["performed"] and ok else ""))

        # ---- details page
        m = self.metrics
        m.delete(*m.get_children())
        rows = [
            ("Configuration", rep["label"]),
            ("Processes x threads", f"{rep['processes']} x {rep['threads']} = {rep['workers']} workers"),
            ("Image", f"{rep['width']} x {rep['height']}  ({rep['width'] * rep['height'] / 1e6:.1f} MP)"),
            ("Pipeline", rep["pipeline"]),
            ("Total time", f"{t['total']:.2f} ms"),
            ("  computation", f"{t['compute']:.2f} ms"),
            ("  statistics", f"{t['stats']:.2f} ms"),
            ("  communication", f"{t['communication']:.2f} ms"),
            ("Throughput", f"{rep['throughput_mpix_s']:.2f} MPixel/s"),
        ]
        if rep["mode"] in ("mpi", "hybrid"):
            rows += [("Rows per rank", ", ".join(map(str, rep["rows_per_rank"]))),
                     ("Load imbalance", f"{rep['load_imbalance']:.3f}  (1.0 = perfect)"),
                     ("Data communicated", f"{rep['bytes_communicated'] / 1048576:.2f} MB")]
        rows += [("Pixels processed", f"{s['pixels']:,}"), ("Total intensity", f"{s['sum']:,}"),
                 ("Mean / std-dev", f"{s['mean']:.2f} / {s['stddev']:.2f}"),
                 ("Min / max", f"{s['min']} / {s['max']}"),
                 ("Bright pixels", f"{100 * s['bright_ratio']:.2f} %")]
        if v["performed"]:
            rows += [("Sequential time", f"{v['sequential_ms']:.2f} ms"), ("Speedup", f"{v['speedup']:.2f} x"),
                     ("Efficiency", f"{100 * v['efficiency']:.1f} %"),
                     ("Output check", "identical to sequential" if v["image_identical"] else
                      f"MISMATCH (max diff {v['max_pixel_diff']})")]
        for k, val in rows:
            m.insert("", "end", text=k, values=(val,))

        self._draw_run_charts(rep)
        self.history.append(rep)
        self.hist_tree.insert("", "end", tags=(MODE_KEY.get(rep["mode"], "seq"),), values=(
            rep["label"], rep["workers"], f"{t['total']:.1f}", f"{t['compute']:.1f}", f"{t['communication']:.1f}",
            f"{v['speedup']:.2f}x" if v["performed"] else "-",
            f"{100 * v['efficiency']:.0f}%" if v["performed"] else "-",
            ("identical" if v["image_identical"] else "MISMATCH") if v["performed"] else "-"))
        self._draw_compare_chart()

    def _draw_compare_chart(self) -> None:
        """Bar per execution mode: the latest run of each mode in this session."""
        fig = self.cmp_fig
        fig.clear()
        latest = {r["mode"]: r for r in self.history}
        ax = fig.add_subplot(111)
        modes = ["sequential", "openmp", "mpi", "hybrid"]
        names = [plot_results.MODE_NAMES[m] for m in modes]
        secs = [latest[m]["timings_ms"]["total"] / 1000 if m in latest else 0.0 for m in modes]
        bars = ax.bar(names, secs, color=[MODE_COLORS[m] for m in modes], width=0.58, edgecolor=CARD, linewidth=2)
        top = max(secs) if any(secs) else 1.0
        for b, m, sec in zip(bars, modes, secs):
            label = f"{sec:.2f}" if m in latest else "not run"
            ax.text(b.get_x() + b.get_width() / 2, sec + top * 0.03, label, ha="center", va="bottom", fontsize=8,
                    color=plot_results.INK if m in latest else MUTED, fontweight="bold" if m in latest else None)
        plot_results.style_axes(ax, "", "", "Time (seconds)")
        ax.set_title("Performance Comparison", fontsize=10, color=TEXT, fontweight="bold", pad=6)
        ax.set_ylim(0, top * 1.25)
        ax.tick_params(axis="x", colors=TEXT)
        handles = [Patch(color=MODE_COLORS[m]) for m in modes]
        ax.legend(handles, names, frameon=False, fontsize=8, loc="center left", bbox_to_anchor=(1.01, 0.5),
                  labelcolor=TEXT, handlelength=1.0, handleheight=1.0)
        if not latest:
            ax.text(0.5, 0.5, "Run PixelFlow in each mode to compare them", transform=ax.transAxes, ha="center",
                    va="center", fontsize=9, color=MUTED)
        self._redraw(self.cmp_canvas)

    def _draw_run_charts(self, rep: dict) -> None:
        fig = self.res_fig
        fig.clear()
        ax1, ax2 = fig.subplots(2, 1, gridspec_kw={"height_ratios": [3, 1.3]})
        ax1.bar(range(256), rep["stats"]["histogram"], width=1.0, color=MODE_COLORS["sequential"], linewidth=0)
        ax1.set_yscale("log")  # edge maps are dominated by black pixels
        plot_results.style_axes(ax1, "Output intensity histogram (computed by reduction)", "Intensity",
                                "Pixels (log scale)")
        ax1.set_xlim(-1, 256)

        t = rep["timings_ms"]
        parts = {"compute": t["compute"], "stats": t["stats"], "halo": t["halo"],
                 "transfer": t["scatter"] + t["reduce"] + t["gather"]}
        left = 0.0
        for key, name, color in PHASES:
            if parts[key] > 0:
                ax2.barh([0], [parts[key]], left=left, color=color, height=0.5, edgecolor=CARD, linewidth=2,
                         label=f"{name} {parts[key]:.1f} ms")
                left += parts[key]
        plot_results.style_axes(ax2, f"Time breakdown - total {t['total']:.1f} ms", "ms", "")
        ax2.set_yticks([])
        ax2.grid(axis="y", visible=False)
        ax2.grid(axis="x", color=plot_results.GRID)
        ax2.legend(frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.45), ncol=2,
                   labelcolor=TEXT)
        self._redraw(self.res_canvas)

    def _show_benchmark(self, csv_path: Path, quiet: bool = False) -> None:
        try:
            rows = plot_results.load_rows(csv_path)
            if not rows:
                raise ValueError("no rows")
        except (OSError, ValueError, KeyError, csv.Error) as e:
            if not quiet:
                messagebox.showerror("PixelFlow", f"Could not load {csv_path}:\n{e}")
            return
        self.bench_rows = rows
        r0 = rows[0]
        self.bench_title.set(f" Results - {int(float(r0['width']))} x {int(float(r0['height']))} image, "
                             f"{r0['pipeline']}, best of {r0.get('repeats', '?')} runs   ({csv_path.name})")
        tree = self.bench_tree
        tree.delete(*tree.get_children())
        for r in rows:
            share = 100 * r["comm_ms"] / r["total_ms"] if r["total_ms"] else 0.0
            verified = str(r.get("verified", "")).lower() == "true"
            identical = str(r.get("identical", "")).lower() == "true"
            imb = r.get("load_imbalance", "")
            tree.insert("", "end", tags=(MODE_KEY.get(r["mode"], "seq"),), values=(
                r["label"], int(r["workers"]), f"{r['total_ms']:.1f}", f"{r['speedup']:.2f}x",
                f"{100 * r['efficiency']:.0f}%", f"{share:.1f}%" if r["mode"] in ("mpi", "hybrid") else "-",
                f"{float(imb):.3f}" if imb not in ("", None) and r["mode"] in ("mpi", "hybrid") else "-",
                ("identical" if identical else "MISMATCH") if verified else "-"))
        self._draw_bench_chart()
        if not quiet:
            self._set_status(f"Loaded {csv_path.name}")

    def _draw_bench_chart(self) -> None:
        if not self.bench_rows:
            return
        fig = self.bench_fig
        fig.clear()
        ax = fig.add_subplot(111)
        fig.canvas.draw()  # finalise the layout first: the end labels need the axes' real height
        ax.clear()
        plot_results.PLOTS[CHARTS[self.chart_kind.get()]](ax, self.bench_rows)
        self._redraw(self.bench_canvas)

    def _poll_events(self) -> None:
        try:
            while True:
                ev = self.events.get_nowait()
                kind = ev[0]
                if kind == "run_done":
                    _, rep, console, out = ev
                    v = rep["verification"]
                    bad = v["performed"] and not v["image_identical"]
                    self._set_busy(False, f"{rep['label']}: output differs from sequential!" if bad else
                                   f"Completed - {rep['label']} in {fmt_time(rep['timings_ms']['total'])}",
                                   "warn" if bad else "ok")
                    self._show_run(rep, console, out)
                elif kind == "error":
                    self._set_busy(False, "Run failed - see Console", "warn")
                    self._set_status_tile("Failed", False)
                    self.log(ev[1])
                    messagebox.showerror("PixelFlow", ev[1])
                elif kind == "log":
                    self.log(ev[1])
                elif kind == "bench_done":
                    ok = ev[1] == 0
                    self._set_busy(False, "Benchmark finished" if ok else "Benchmark failed - see Console",
                                   "ok" if ok else "warn")
                    if ok:
                        self._show_benchmark(pfrunner.RESULTS_DIR / "benchmark_latest.csv")
                        self.show_page("benchmark")
        except queue.Empty:
            pass
        self.after(100, self._poll_events)


def main() -> None:
    try:
        app = PixelFlowApp()
    except pfrunner.PixelFlowError as e:
        root = tk.Tk()
        root.withdraw()
        messagebox.showerror("PixelFlow", f"{e}\n\nBuild the C engine first:  scripts\\build.ps1")
        root.destroy()
        return
    app.mainloop()


if __name__ == "__main__":
    main()
