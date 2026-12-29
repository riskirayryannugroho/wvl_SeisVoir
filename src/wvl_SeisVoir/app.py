"""The SEG-Y viewer window (Tkinter + matplotlib).

Left: open a file or a folder and pick a file. Centre: the gather (wiggle, colour or both)
under an optional header plot, with matplotlib's zoom / pan toolbar. Right: the display
tools (bandpass, AGC, polarity, normalisation, gain, trace order, header plot) and buttons
for the spectrum, the header tables and saving. The data side is :mod:`wvl_SeisVoir.model`.

Left-drag on the gather (zoom / pan tools off) draws a box. By default the box is a **zoom**:
the view goes to it (stopped at the gather's edges; Back / Home on the toolbar undo it). To
measure a box instead, click "Spectrum box" or "FK box" under Windows first; that mode stays
on until "Zoom box" is clicked or Esc is pressed.

- Spectrum: its spectrum opens in a new window. Drag a spectrum window's grip onto another
  spectrum window to overlay its curves there; each window normalises the curves to their own
  maximum, to the common maximum, or not at all.
- FK: its FK amplitude spectrum opens in a new window. The traces are put on a regular grid by
  their distance along the receivers (receiver X/Y), or taken as evenly spaced, or per trace;
  the window warns when the box crosses a gap or a receiver-line break. The aliasing guide
  repeats the spectrum beyond the spatial Nyquist wavenumber and draws typed velocities with
  their aliased branches.

Spectrum and FK boxes share one running number and colour.

Switching to another file keeps the zoomed view (cut to the new file's extent; "Full" shows
the whole gather). Up to two headers can be shown along the top axis: the first next to the
gather, the second above it.

Run: ``uv run wvl_SeisVoir [file-or-folder]``.
"""

from __future__ import annotations

import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import numpy as np
from matplotlib import patheffects
from matplotlib.backend_bases import MouseButton
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.collections import PolyCollection
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import FuncFormatter, MaxNLocator

from wvl_SeisVoir._helpers import default_save_dir, prepare_output
from wvl_SeisVoir.model import (
    FKBox,
    FKResult,
    Gather,
    SpectrumCurve,
    ViewSettings,
    alias_branches,
    amplitude_spectrum,
    filter_gather,
    header_label,
    header_mnemonic,
    list_segy,
    load_gather,
    measure_box_fk,
    measure_box_spectrum,
    normalize_spectra,
    processing_text,
    save_processed_segy,
    scale_gather,
    smooth_fk,
    trace_order,
    varying_headers,
)

__all__ = ["DISPLAY_MODES", "SegyViewer", "main"]

DISPLAY_MODES = ("wiggle", "color", "wiggle+color")
_FILE_ORDER = "(file order)"
_NO_HEADER = "(none)"
_TRACE_NUMBER = "(trace number in the file)"
_CHANNEL = "trace_number_within_the_original_field_record"
_SEARCH_DEPTH = 3            # sub-folder levels searched when a folder holds no SEG-Y itself
_SURFACE = "#fcfcfb"
_SERIES = "#2a78d6"
_GREY = "#8a8a86"
_CMAPS = {"Blue-white-red": "seismic", "Grey": "gray"}
_NORMALIZE = {"Per trace": "trace", "Global (percentile)": "global",
              "None (gather maximum)": "none"}
_MODES = {"Wiggle": "wiggle", "Colour": "color", "Wiggle + colour": "wiggle+color"}
_PX_PER_TRACE = 2.5          # wiggles: at most one trace per this many screen pixels
_ROWS_PER_PX = 2.0           # wiggles: at most this many samples per screen row
_MIN_BOX_PX = 5              # a smaller drag is a click, not a box
_DROP = "#2a78d6"            # border of the spectrum window a drag would drop on
# spectrum box n and its curve share a colour, by n in this fixed order (validated categorical
# palette); boxes 9-16 are dashed, 17-24 dotted, then the cycle repeats
_CURVES = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6",
           "#e34948")
_LINESTYLES = ("-", "--", ":")
_INK = "#0b0b0b"
_SPEC_NORM = {"Each to its own maximum": "each", "All to the common maximum": "common",
              "None (amplitude)": "none"}
_BOX_MODES = {"Zoom box": "Zoom", "Spectrum box": "Spectrum", "FK box": "FK"}
_FK_SPACING = {"Receiver X/Y grid": "xy", "Constant dx": "constant", "Per trace": "trace"}
_FK_CMAPS = {"Blue-green-yellow-red": "turbo", "Blue (light to dark)": "Blues", "Grey": "Greys"}
_FK_PADS = ("1x", "2x", "4x")
_FK_SMOOTH = ("Off", "1", "2", "3", "5")   # Gaussian sigma, cells of the unpadded grid
_WARN = "#b3261e"
# aliased velocity branches, by colour map (name, colour): orange vanishes in turbo's red end
_ALIAS = {"turbo": ("magenta", "#e3008c"), "Blues": ("orange", "#eb6834"),
          "Greys": ("orange", "#eb6834")}
# the zones beyond ±Nyquist (repeats): white haze on the light maps, a darker veil on turbo
# (white turned its colours grey-lilac)
_REPEAT_VEIL = {"turbo": ("black", 0.35), "Blues": ("white", 0.6), "Greys": ("white", 0.6)}


def _box_style(number: int) -> tuple[str, str]:
    """Colour and line style of spectrum box `number` (from 1), on the gather and its curve."""
    k = number - 1
    return (_CURVES[k % len(_CURVES)],
            _LINESTYLES[(k // len(_CURVES)) % len(_LINESTYLES)])


def _halo(width: float) -> list:
    """A white edge under a line, so it stays visible on the colour display."""
    return [patheffects.Stroke(linewidth=width + 2.4, foreground="white"), patheffects.Normal()]


def _shift_inside(lim: tuple[float, float], shift: float, low: float,
                  high: float) -> tuple[float, float]:
    """``lim`` moved by ``shift``, then pushed back inside ``[low, high]``; the span is kept
    (a span wider than the range is not moved at all)."""
    a, b = lim[0] + shift, lim[1] + shift
    if abs(b - a) >= high - low:
        return lim
    if min(a, b) < low:
        a, b = a + low - min(a, b), b + low - min(a, b)
    elif max(a, b) > high:
        a, b = a - (max(a, b) - high), b - (max(a, b) - high)
    return a, b


class SegyViewer:
    """The viewer window.

    Args:
        root: The Tk root window.
        path: A SEG-Y file or a folder to open at once; None = empty window.
    """

    def __init__(self, root: tk.Tk, path: str | Path | None = None) -> None:
        self.root = root
        root.title("wvl_SeisVoir - SEG-Y viewer")
        root.geometry("1600x950")
        self.files: list[Path] = []
        self.gather: Gather | None = None
        self.order = np.zeros(0, dtype=int)
        self.display = np.zeros((0, 0))            # processed, in display order
        self._filtered: np.ndarray | None = None
        self._filter_key: tuple | None = None
        self._wiggles: list = []
        self._pending: str | None = None
        self._busy = False
        self.ax = self.ax_h = None
        self.spectrum: _SpectrumWindow | None = None
        self.box_spectra: list[_BoxSpectrumWindow] = []
        self.fk_windows: list[_FKWindow] = []
        self._box: tuple | None = None             # box being drawn
        self._box_count = 0                         # spectrum and FK boxes share it
        self.box_mode = tk.StringVar(value="Zoom")       # left-drag: Zoom / Spectrum / FK

        self.mode = tk.StringVar(value="Wiggle + colour")
        self.cmap = tk.StringVar(value="Blue-white-red")
        self.normalize = tk.StringVar(value="Per trace")
        self.percentile = tk.StringVar(value="99")
        self.gain_db = tk.DoubleVar(value=0.0)
        self.invert = tk.BooleanVar(value=False)
        self.bp_on = tk.BooleanVar(value=False)
        self.bp_lo = tk.StringVar(value="5")
        self.bp_hi = tk.StringVar(value="50")
        self.agc_on = tk.BooleanVar(value=False)
        self.agc_ms = tk.StringVar(value="500")
        self.agc_power = tk.StringVar(value="1")
        self.sort_header = tk.StringVar(value=_FILE_ORDER)
        self.plot_header = tk.StringVar(value=_NO_HEADER)
        self.top_header = tk.StringVar(value=_NO_HEADER)
        self.top_header2 = tk.StringVar(value=_NO_HEADER)   # a second top axis, above the first
        self.font_size = tk.IntVar(value=12)
        self.folder = tk.StringVar()
        self._home_pushed = False
        self._first_load = True
        self._label_field: dict[str, str] = {}     # header-box label -> field name
        self._drag: tuple | None = None            # middle-button pan in progress
        self.t_min = tk.StringVar()
        self.t_max = tk.StringVar()
        self.status = tk.StringVar(value="Open a SEG-Y file or a folder.")
        self.cursor = tk.StringVar()

        self._build()
        root.bind("<Prior>", lambda _e: self.step_file(-1))
        root.bind("<Next>", lambda _e: self.step_file(1))
        root.bind("<Escape>", lambda _e: self.box_mode.set("Zoom"))
        if path is not None:
            self.open_path(path)

    # ------------------------------------------------------------------ layout
    def _build(self) -> None:
        root = self.root
        root.columnconfigure(1, weight=1)
        root.rowconfigure(0, weight=1)

        left = ttk.Frame(root, padding=6)
        left.grid(row=0, column=0, sticky="ns")
        ttk.Button(left, text="Open file…", command=self.ask_file).pack(fill="x")
        ttk.Button(left, text="Open folder…", command=self.ask_folder).pack(fill="x", pady=(4, 6))
        ttk.Label(left, text="Files (PgUp / PgDn)").pack(anchor="w")
        ttk.Label(left, textvariable=self.folder, wraplength=230, foreground="#5a5a56").pack(
            anchor="w")
        box = ttk.Frame(left)
        box.pack(fill="both", expand=True)
        self.file_list = tk.Listbox(box, width=34, exportselection=False, activestyle="none")
        scroll = ttk.Scrollbar(box, orient="vertical", command=self.file_list.yview)
        self.file_list.configure(yscrollcommand=scroll.set)
        self.file_list.pack(side="left", fill="both", expand=True)
        scroll.pack(side="left", fill="y")
        self.file_list.bind("<<ListboxSelect>>", lambda _e: self._file_selected())

        centre = ttk.Frame(root)
        centre.grid(row=0, column=1, sticky="nsew")
        centre.rowconfigure(0, weight=1)
        centre.columnconfigure(0, weight=1)
        self.fig = Figure(figsize=(10, 8), dpi=100, facecolor=_SURFACE)
        self.canvas = FigureCanvasTkAgg(self.fig, master=centre)
        self.canvas.get_tk_widget().grid(row=0, column=0, sticky="nsew")
        self.toolbar = NavigationToolbar2Tk(self.canvas, centre, pack_toolbar=False)
        self.toolbar.grid(row=1, column=0, sticky="ew")
        self.canvas.mpl_connect("motion_notify_event", self._on_motion)
        self.canvas.mpl_connect("scroll_event", self._on_scroll)
        self.canvas.mpl_connect("button_press_event", self._on_press)
        self.canvas.mpl_connect("button_release_event", self._on_release)
        self.canvas.mpl_connect("resize_event", lambda _e: self._set_margins())

        right = ttk.Frame(root, padding=6)
        right.grid(row=0, column=2, sticky="ns")
        self._build_tools(right)

        bar = ttk.Frame(root, padding=(6, 2))
        bar.grid(row=1, column=0, columnspan=3, sticky="ew")
        self.status_label = ttk.Label(bar, textvariable=self.status)
        self.status_label.pack(side="left")
        ttk.Label(bar, textvariable=self.cursor).pack(side="right")

    def _build_tools(self, parent: ttk.Frame) -> None:
        def group(title: str, side: str = "top") -> ttk.LabelFrame:
            frame = ttk.LabelFrame(parent, text=title, padding=5)
            frame.pack(side=side, fill="x", pady=3)
            return frame

        def entry(frame, var, width=7):
            widget = ttk.Entry(frame, textvariable=var, width=width)
            widget.bind("<Return>", lambda _e: self.refresh())
            widget.bind("<FocusOut>", lambda _e: self.refresh())
            return widget

        def combo(frame, var, values, command, width=30):
            widget = ttk.Combobox(frame, textvariable=var, values=list(values), state="readonly",
                                  width=width)
            widget.bind("<<ComboboxSelected>>", lambda _e: command())
            return widget

        # packed first, at the bottom, so a low window never cuts the Save buttons off
        frame = group("Save", side="bottom")
        ttk.Button(frame, text="Save figure…", command=self.ask_save_figure).pack(
            fill="x", pady=1)
        ttk.Button(frame, text="Save processed SEG-Y…", command=self.ask_save_segy).pack(
            fill="x", pady=1)

        frame = group("Display")
        combo(frame, self.mode, _MODES, self.redraw).pack(fill="x")
        combo(frame, self.cmap, _CMAPS, self.redraw).pack(fill="x", pady=(3, 0))
        row = ttk.Frame(frame)
        row.pack(fill="x", pady=(4, 0))
        ttk.Label(row, text="Time (ms)").pack(side="left")
        for var in (self.t_min, self.t_max):
            widget = ttk.Entry(row, textvariable=var, width=7)
            widget.pack(side="left", padx=2)
            widget.bind("<Return>", lambda _e: self.apply_time_range())
        ttk.Button(row, text="Full", width=5, command=self.full_view).pack(side="left", padx=2)
        row = ttk.Frame(frame)
        row.pack(fill="x", pady=(4, 0))
        ttk.Label(row, text="Font size").pack(side="left")
        ttk.Spinbox(row, from_=7, to=24, width=4, textvariable=self.font_size,
                    command=self.redraw).pack(side="left", padx=4)

        frame = group("Normalisation")
        combo(frame, self.normalize, _NORMALIZE, self.refresh).pack(fill="x")
        row = ttk.Frame(frame)
        row.pack(fill="x", pady=(3, 0))
        ttk.Label(row, text="Global percentile").pack(side="left")
        entry(row, self.percentile, 6).pack(side="left", padx=4)

        frame = group("Gain (amplitude)")
        row = ttk.Frame(frame)
        row.pack(fill="x")
        ttk.Button(row, text="−", width=3, command=lambda: self.step_gain(-3)).pack(side="left")
        ttk.Scale(row, from_=-40, to=40, variable=self.gain_db, orient="horizontal",
                  command=lambda _v: self._later(self.refresh, 150)).pack(
                      side="left", fill="x", expand=True, padx=3)
        ttk.Button(row, text="+", width=3, command=lambda: self.step_gain(3)).pack(side="left")
        self.gain_label = ttk.Label(frame, text="0 dB")
        self.gain_label.pack(anchor="w")

        frame = group("Polarity")
        ttk.Checkbutton(frame, text="Inverse polarity", variable=self.invert,
                        command=self.refresh).pack(anchor="w")

        frame = group("Bandpass (zero phase)")
        row = ttk.Frame(frame)
        row.pack(fill="x")
        ttk.Checkbutton(row, text="On", variable=self.bp_on, command=self.refresh).pack(side="left")
        entry(row, self.bp_lo, 6).pack(side="left", padx=(8, 2))
        ttk.Label(row, text="to").pack(side="left")
        entry(row, self.bp_hi, 6).pack(side="left", padx=2)
        ttk.Label(row, text="Hz").pack(side="left")

        frame = group("AGC")
        row = ttk.Frame(frame)
        row.pack(fill="x")
        ttk.Checkbutton(row, text="On", variable=self.agc_on, command=self.refresh).pack(
            side="left")
        entry(row, self.agc_ms, 6).pack(side="left", padx=(8, 2))
        ttk.Label(row, text="ms   power").pack(side="left")
        entry(row, self.agc_power, 4).pack(side="left", padx=2)

        frame = group("Sort traces by header")
        self.sort_box = combo(frame, self.sort_header, [_FILE_ORDER], self.refresh, 40)
        self.sort_box.pack(fill="x")

        frame = group("Top axis headers")
        ttk.Label(frame, text="1st (next to the gather)").pack(anchor="w")
        self.top_box = combo(frame, self.top_header, [_NO_HEADER, _TRACE_NUMBER], self.redraw, 40)
        self.top_box.pack(fill="x")
        ttk.Label(frame, text="2nd (above the 1st)").pack(anchor="w", pady=(2, 0))
        self.top_box2 = combo(frame, self.top_header2, [_NO_HEADER, _TRACE_NUMBER], self.redraw,
                              40)
        self.top_box2.pack(fill="x")

        frame = group("Plot header above the gather")
        self.plot_box = combo(frame, self.plot_header, [_NO_HEADER], self.redraw, 40)
        self.plot_box.pack(fill="x")

        frame = group("Windows")
        for text, command in (("Frequency spectrum…", self.show_spectrum),
                              ("Trace headers…", self.show_trace_headers),
                              ("File headers…", self.show_file_headers)):
            ttk.Button(frame, text=text, command=command).pack(fill="x", pady=1)
        ttk.Label(frame, text="Left-drag on the gather draws a:").pack(anchor="w", pady=(4, 0))
        row = ttk.Frame(frame)
        row.pack(fill="x")
        for text, value in _BOX_MODES.items():
            ttk.Radiobutton(row, text=text, value=value, variable=self.box_mode,
                            style="Toolbutton").pack(side="left", padx=(0, 4))
        ttk.Label(frame, text="Zoom by default; click Spectrum / FK box first to\nmeasure "
                  "a box (stays on; Esc = back to zoom).\nSpectrum: drag its grip onto another "
                  "spectrum\nwindow to overlay. FK: one window per box.",
                  foreground="#5a5a56").pack(anchor="w")

    # ------------------------------------------------------------------ messages
    def message(self, text: str, error: bool = False) -> None:
        """Show ``text`` in the status bar (red for an error)."""
        self.status.set(text)
        self.status_label.configure(foreground="#b3261e" if error else "")

    def _later(self, func, ms: int) -> None:
        """Run ``func`` after ``ms``, replacing a call still waiting (debounce)."""
        if self._pending is not None:
            self.root.after_cancel(self._pending)
        self._pending = self.root.after(ms, self._run_later, func)

    def _run_later(self, func) -> None:
        self._pending = None
        func()

    # ------------------------------------------------------------------ files
    def ask_file(self) -> None:
        """Open-file dialog."""
        name = filedialog.askopenfilename(
            title="Open SEG-Y file",
            filetypes=[("SEG-Y", "*.sgy *.segy *.SGY *.SEGY"), ("All files", "*")])
        if name:
            self.open_path(name)

    def ask_folder(self) -> None:
        """Open-folder dialog. Tk's folder dialog lists folders only, not the files in them."""
        name = filedialog.askdirectory(title="Open folder of SEG-Y files", mustexist=True)
        if name:
            self.open_path(name)

    def open_path(self, path: str | Path) -> None:
        """List a folder's SEG-Y files and show one of them.

        A folder: its own SEG-Y files, or, when it holds none, those of its sub-folders
        (three levels down); the first is shown. A file: its folder is listed and that file
        is shown.

        Args:
            path: File or folder.
        """
        path = Path(path).expanduser()
        if path.is_dir():
            folder, chosen = path, None
            files = list_segy(folder) or list_segy(folder, max_depth=_SEARCH_DEPTH)
            if not files:
                self.message(f"No .sgy / .segy file in {folder} or its sub-folders "
                             f"({_SEARCH_DEPTH} levels)", error=True)
                messagebox.showwarning(
                    "Open folder", f"No .sgy / .segy file found in\n{folder}\nor its sub-folders "
                    f"({_SEARCH_DEPTH} levels down).\n\nThe folder dialog shows folders only. "
                    "You can also use Open file and pick any SEG-Y file: its whole folder is "
                    "listed.", parent=self.root)
                return
        elif path.is_file():
            folder, chosen = path.parent, path
            files = list_segy(folder)
            if chosen not in files:                  # another suffix: show it on its own
                files = [chosen]
        else:
            self.message(f"Not found: {path}", error=True)
            return
        self.files = files
        self.folder.set(str(folder))
        self.file_list.delete(0, "end")
        for item in files:
            self.file_list.insert("end", str(item.relative_to(folder)))
        self.select_file(files.index(chosen) if chosen is not None else 0)

    def select_file(self, index: int) -> None:
        """Show file number ``index`` of the list."""
        if not 0 <= index < len(self.files):
            return
        self.file_list.selection_clear(0, "end")
        self.file_list.selection_set(index)
        self.file_list.see(index)
        self._load(self.files[index])

    def step_file(self, step: int) -> None:
        """Move ``step`` files down (or up) the list."""
        current = self.file_list.curselection()
        if self.files:
            self.select_file((current[0] if current else 0) + step)

    def _file_selected(self) -> None:
        current = self.file_list.curselection()
        if current and (self.gather is None or self.files[current[0]] != self.gather.path):
            self._load(self.files[current[0]])

    def _load(self, path: Path) -> None:
        self.message(f"Loading {path.name} …")
        self.root.update_idletasks()
        try:
            gather = load_gather(path)
        except Exception as exc:                          # noqa: BLE001 -- any unreadable file
            self.message(f"Cannot read {path.name}: {type(exc).__name__}: {exc}", error=True)
            return
        keep_view = self.gather is not None and self.ax is not None   # the zoom carries over
        self.gather = gather
        self._filter_key = None
        names = list(gather.headers.columns)
        vary = varying_headers(gather)
        ordered = vary + [n for n in names if n not in vary]
        labels = [header_label(n) for n in ordered]
        self._label_field = dict(zip(labels, ordered))
        self.sort_box.configure(values=[_FILE_ORDER, *labels])
        self.plot_box.configure(values=[_NO_HEADER, *labels])
        self.top_box.configure(values=[_NO_HEADER, _TRACE_NUMBER, *labels])
        self.top_box2.configure(values=[_NO_HEADER, _TRACE_NUMBER, *labels])
        for var, keep, default in ((self.sort_header, (), _FILE_ORDER),
                                   (self.plot_header, (), _NO_HEADER),
                                   (self.top_header, (_TRACE_NUMBER,), _NO_HEADER),
                                   (self.top_header2, (_TRACE_NUMBER,), _NO_HEADER)):
            field = self._field(var.get())
            if field in ordered:
                var.set(header_label(field))         # a field name given directly -> its label
            elif var.get() not in keep:
                var.set(default)
        if self._first_load and _CHANNEL in vary:    # a useful start: channels along the top
            self.top_header.set(header_label(_CHANNEL))
        self._first_load = False
        times = gather.times_ms
        self.t_min.set(f"{times[0]:g}")
        self.t_max.set(f"{times[-1]:g}")
        self.refresh(keep_view=keep_view)
        if keep_view and self.ax is not None:          # the time boxes show the kept view
            lo, hi = sorted(self.ax.get_ylim())
            self.t_min.set(f"{lo:.0f}")
            self.t_max.set(f"{hi:.0f}")

    def _label_boxes(self) -> None:
        """Show a header box set to a bare field name (from a script) as its label."""
        names = set(self._label_field.values())
        for var in (self.sort_header, self.plot_header, self.top_header, self.top_header2):
            if var.get() in names:
                var.set(header_label(var.get()))

    def _field(self, value: str) -> str:
        """Trace-header field of a header-box value: its label, or a field name as is (also
        the ``(none)`` / ``(file order)`` / trace-number choices)."""
        return self._label_field.get(value, value)

    # ------------------------------------------------------------------ settings
    def settings(self) -> ViewSettings:
        """The tools panel as :class:`ViewSettings`.

        Raises:
            ValueError: If a box does not hold a number.
        """
        def number(var: tk.StringVar, what: str) -> float:
            try:
                return float(var.get())
            except ValueError:
                raise ValueError(f"{what}: {var.get()!r} is not a number") from None

        return ViewSettings(
            polarity=-1 if self.invert.get() else 1,
            bandpass=((number(self.bp_lo, "Bandpass low cut"),
                       number(self.bp_hi, "Bandpass high cut")) if self.bp_on.get() else None),
            agc_ms=number(self.agc_ms, "AGC window") if self.agc_on.get() else None,
            agc_power=number(self.agc_power, "AGC power"),
            normalize=_NORMALIZE[self.normalize.get()],
            global_percentile=number(self.percentile, "Percentile"),
            gain_db=round(float(self.gain_db.get()), 1))

    def step_gain(self, db: float) -> None:
        """Change the gain by ``db`` decibels."""
        self.gain_db.set(float(np.clip(self.gain_db.get() + db, -40, 40)))
        self.refresh()

    # ------------------------------------------------------------------ drawing
    def refresh(self, keep_view: bool = True) -> None:
        """Recompute the processed gather (if a setting changed) and redraw.

        Args:
            keep_view: Keep the current zoom; False = the whole gather.
        """
        if self.gather is None:
            return
        self._label_boxes()
        self.gain_label.configure(text=f"{self.gain_db.get():+.1f} dB")
        try:
            settings = self.settings()
            key = (settings.polarity, settings.bandpass, settings.agc_ms, settings.agc_power)
            if key != self._filter_key or self._filtered is None:
                self.message("Processing …")
                self.root.update_idletasks()
                self._filtered = filter_gather(self.gather, settings)
                self._filter_key = key
            header = self._field(self.sort_header.get())
            self.order = trace_order(self.gather, None if header == _FILE_ORDER else header)
            self.display = scale_gather(self._filtered, settings)[self.order]
        except ValueError as exc:
            self.message(str(exc), error=True)
            return
        self.redraw(keep_view)
        gather = self.gather
        self.message(f"{gather.path.name}: {gather.data.shape[0]} traces x {gather.data.shape[1]} "
                     f"samples, {1000 * gather.dt_s:g} ms, first sample {gather.t0_ms:g} ms.  "
                     f"{processing_text(settings).capitalize()}")
        if self.spectrum is not None and self.spectrum.winfo_exists():
            self.spectrum.refresh()

    def redraw(self, keep_view: bool = True) -> None:
        """Redraw the figure from the processed gather (no reprocessing)."""
        if self.gather is None or self.display.size == 0:
            return
        self._label_boxes()
        view = None
        if keep_view and self.ax is not None:
            view = (self.ax.get_xlim(), self.ax.get_ylim())
        gather, n = self.gather, self.display.shape[0]
        times = gather.times_ms
        half = 500.0 * gather.dt_s
        mode = _MODES[self.mode.get()]
        try:
            size = int(np.clip(self.font_size.get(), 7, 24))
        except tk.TclError:                          # the box is being edited
            size = 12
        self._busy = True
        self.fig.clear()
        self._wiggles = []
        name = self._field(self.plot_header.get())
        if name != _NO_HEADER:
            grid = self.fig.add_gridspec(2, 1, height_ratios=[1, 6], hspace=0.04)
            self.ax_h = self.fig.add_subplot(grid[0])
            self.ax = self.fig.add_subplot(grid[1], sharex=self.ax_h)
            values = gather.headers[name].to_numpy()[self.order]
            self.ax_h.plot(np.arange(1, n + 1), values, color=_SERIES, linewidth=1.2)
            self.ax_h.text(0.005, 0.93, header_label(name), transform=self.ax_h.transAxes, va="top",
                           ha="left", fontsize=size - 2, bbox={
                               "facecolor": _SURFACE, "edgecolor": "none", "alpha": 0.8, "pad": 1})
            self.ax_h.tick_params(labelbottom=False, labelsize=size)
            self.ax_h.grid(True, color="#e1e0d9", linewidth=0.6)
            self.ax_h.set_facecolor(_SURFACE)
        else:
            self.ax_h = None
            self.ax = self.fig.add_subplot(111)
        ax = self.ax
        ax.set_facecolor("white")
        if mode in ("color", "wiggle+color"):
            ax.imshow(np.clip(self.display, -1, 1).T, aspect="auto", cmap=_CMAPS[self.cmap.get()],
                      vmin=-1, vmax=1, interpolation="none",
                      extent=(0.5, n + 0.5, times[-1] + half, times[0] - half))
        if times[0] < 0 < times[-1]:
            ax.axhline(0, color="#0b0b0b", linestyle="--", linewidth=0.7)
        ax.set_xlim(0, n + 1)
        ax.set_ylim(times[-1] + half, times[0] - half)          # time increases downward
        if view is not None:                         # kept view, cut to this gather's extent
            x_lo, x_hi = max(min(view[0]), 0.0), min(max(view[0]), n + 1.0)
            t_lo = max(min(view[1]), times[0] - half)
            t_hi = min(max(view[1]), times[-1] + half)
            if x_lo < x_hi:
                ax.set_xlim(x_lo, x_hi)
            if t_lo < t_hi:
                ax.set_ylim(t_hi, t_lo)
        sort = self._field(self.sort_header.get())
        if sort == _FILE_ORDER:
            ax.set_xlabel("Trace (file order)", fontsize=size + 1)
        else:
            ax.xaxis.set_major_formatter(self._value_formatter(sort))
            ax.set_xlabel(f"{header_mnemonic(sort)} (traces sorted by it)", fontsize=size + 1)
        ax.xaxis.set_major_locator(MaxNLocator(nbins="auto", integer=True))
        ax.set_ylabel("Time (ms)", fontsize=size + 1)
        ax.tick_params(labelsize=size)
        tops = [h for h in (self._field(self.top_header.get()),
                            self._field(self.top_header2.get())) if h != _NO_HEADER]
        self._n_top = len(tops)
        for k, top in enumerate(tops):              # trace axes along the top, 2nd above 1st
            axis = (self.ax_h or ax).secondary_xaxis("top")
            if k:
                axis.spines["top"].set_position(("outward", self._top_step(size)))
            axis.xaxis.set_major_locator(MaxNLocator(nbins="auto", integer=True))
            axis.xaxis.set_major_formatter(self._value_formatter(top))
            label = "Trace number in the file" if top == _TRACE_NUMBER else header_mnemonic(top)
            axis.set_xlabel(label, fontsize=self._fit(label, size + 1))
            axis.tick_params(labelsize=size)
        title = self.title_text()
        self.fig.suptitle(title, x=0.01, y=0.995, ha="left", va="top",
                          fontsize=self._fit(title, size, 0.98))
        self._font_size = size
        self._set_margins()
        self._home_pushed = False
        ax.callbacks.connect("xlim_changed", self._on_view_change)
        ax.callbacks.connect("ylim_changed", self._on_view_change)
        self._busy = False
        self._scale_header_panel()
        self.draw_wiggles()
        self.toolbar.update()                       # the old zoom history belongs to old axes

    def _value_formatter(self, header: str) -> FuncFormatter:
        """Tick formatter: the value of ``header`` for the trace at a display position."""
        if header == _TRACE_NUMBER:
            values = self.order + 1
        else:
            values = self.gather.headers[header].to_numpy()[self.order]
        n = len(values)
        return FuncFormatter(
            lambda x, _p: f"{values[int(round(x)) - 1]:g}" if 1 <= round(x) <= n else "")

    def _fit(self, text: str, size: float, share: float = 0.9) -> float:
        """``size``, or a smaller font size at which ``text`` fits ``share`` of the figure
        width (about 0.6 of the font size per character)."""
        width = self.fig.get_size_inches()[0] * 72.0 * share
        return max(6.0, min(size, width / (0.6 * max(len(text), 1))))

    @staticmethod
    def _top_step(size: float) -> float:
        """Height of one top axis (tick labels + its label), points."""
        return 3.2 * size + 8

    def _set_margins(self) -> None:
        """Fit the plot margins to the font size, the top axes and the window size."""
        if self.ax is None:
            return
        size = getattr(self, "_font_size", 12)
        width, height = self.fig.get_size_inches() * 72.0          # points
        left = (5.0 * size + 16) / width
        bottom = (3.2 * size + 14) / height
        top = 1.8 * size + 10 + getattr(self, "_n_top", 0) * self._top_step(size)
        self.fig.subplots_adjust(left=min(left, 0.3), right=0.99, bottom=min(bottom, 0.3),
                                 top=max(1 - top / height, 0.6))

    def title_text(self) -> str:
        """File name and settings, as written above the figure."""
        if self.gather is None:
            return ""
        try:
            text = processing_text(self.settings()).lower()
        except ValueError:
            text = ""
        return (f"{self.gather.path.name}   |   {text}   |   normalisation: "
                f"{self.normalize.get().lower()}   |   {self.mode.get().lower()}")

    def _visible(self) -> tuple[int, int, int, int]:
        """Traces (display positions, 0-based, inclusive) and samples (slice) in view."""
        n, npts = self.display.shape
        x0, x1 = sorted(self.ax.get_xlim())
        y0, y1 = sorted(self.ax.get_ylim())
        times = self.gather.times_ms
        i0 = int(np.clip(np.floor(x0) - 1, 0, n - 1))
        i1 = int(np.clip(np.ceil(x1) - 1, 0, n - 1))
        j0 = int(np.clip(np.searchsorted(times, y0) - 1, 0, npts - 1))
        j1 = int(np.clip(np.searchsorted(times, y1, side="right") + 1, j0 + 1, npts))
        return i0, i1, j0, j1

    def draw_wiggles(self) -> None:
        """Draw the wiggles of the traces and samples in view (thinned to the screen)."""
        for artist in self._wiggles:
            artist.remove()
        self._wiggles = []
        mode = _MODES[self.mode.get()]
        if self.gather is not None and self.ax is not None and mode != "color":
            i0, i1, j0, j1 = self._visible()
            box = self.ax.get_window_extent()
            step = max(1, int(np.ceil((i1 - i0 + 1) / max(box.width / _PX_PER_TRACE, 1))))
            pos = np.arange(i0, i1 + 1, step)
            part = self.display[pos, j0:j1]
            times = self.gather.times_ms[j0:j1]
            bin_size = int(np.ceil(part.shape[1] / max(_ROWS_PER_PX * box.height, 100)))
            if bin_size > 1:                         # keep each bin's largest value
                nb = part.shape[1] // bin_size
                cut = part[:, : nb * bin_size].reshape(len(pos), nb, bin_size)
                pick = np.abs(cut).argmax(axis=2)[..., None]
                part = np.take_along_axis(cut, pick, axis=2)[..., 0]
                times = times[: nb * bin_size].reshape(nb, bin_size).mean(axis=1)
            part = step * np.clip(part, -1, 1)
            m = part.shape[1]
            if mode == "wiggle":                     # variable area: fill the positive lobe
                lobes = np.empty((len(pos), m + 2, 2))   # one polygon per trace
                lobes[:, :m, 0] = pos[:, None] + 1.0 + np.maximum(part, 0)
                lobes[:, :m, 1] = times
                lobes[:, m:, 0] = pos[:, None] + 1.0     # back along the trace's base line
                lobes[:, m, 1], lobes[:, m + 1, 1] = times[-1], times[0]
                fill = PolyCollection(lobes, facecolors="black", linewidths=0)
                self.ax.add_collection(fill, autolim=False)
                self._wiggles.append(fill)
            x = np.full((len(pos), m + 1), np.nan)   # the NaN breaks the line between traces
            x[:, :m] = pos[:, None] + 1.0 + part
            t = np.tile(np.append(times, times[-1]), (len(pos), 1))
            x, t = x.ravel(), t.ravel()
            line = Line2D(x, t, color="black", linewidth=0.5 if mode == "wiggle" else 0.35)
            self.ax.add_line(line)
            self._wiggles.append(line)
        self.canvas.draw_idle()

    def _on_view_change(self, _ax) -> None:
        if not self._busy:
            self._later(self._view_changed, 80)

    def _scale_header_panel(self) -> None:
        """Fit the header plot's value axis to the traces in view."""
        if self.ax_h is None:
            return
        i0, i1, _, _ = self._visible()
        field = self._field(self.plot_header.get())
        values = self.gather.headers[field].to_numpy()[self.order][i0: i1 + 1]
        lo, hi = float(np.min(values)), float(np.max(values))
        pad = 0.08 * (hi - lo) or max(abs(hi), 1.0) * 0.05
        self.ax_h.set_ylim(lo - pad, hi + pad)

    def _view_changed(self) -> None:
        self._scale_header_panel()
        self.draw_wiggles()
        lo, hi = sorted(self.ax.get_ylim())
        self.t_min.set(f"{lo:.0f}")
        self.t_max.set(f"{hi:.0f}")

    def apply_time_range(self) -> None:
        """Zoom the time axis to the two time boxes."""
        if self.ax is None:
            return
        try:
            lo, hi = float(self.t_min.get()), float(self.t_max.get())
        except ValueError:
            self.message("Time range: give two numbers (ms)", error=True)
            return
        if not lo < hi:
            self.message("Time range: the first value must be the smaller", error=True)
            return
        self.ax.set_ylim(hi, lo)
        self.canvas.draw_idle()

    def full_view(self) -> None:
        """Show the whole gather."""
        self.redraw(keep_view=False)
        if self.gather is not None:
            times = self.gather.times_ms
            self.t_min.set(f"{times[0]:g}")
            self.t_max.set(f"{times[-1]:g}")

    # ------------------------------------------------------------------ mouse
    def _on_motion(self, event) -> None:
        if self._box is not None:
            self._grow_box(event)
            return
        if self._drag is not None:
            self._pan(event)
            return
        if self.gather is None or event.inaxes is not self.ax or event.xdata is None:
            self.cursor.set("")
            return
        n, npts = self.display.shape
        pos = int(round(event.xdata))
        j = int(round((event.ydata - self.gather.t0_ms) / (1000 * self.gather.dt_s)))
        if not (1 <= pos <= n and 0 <= j < npts):
            self.cursor.set("")
            return
        index = int(self.order[pos - 1])
        sort = self._field(self.sort_header.get())
        extra = ("" if sort == _FILE_ORDER
                 else f"   {header_mnemonic(sort)} {self.gather.headers[sort].iloc[index]}")
        self.cursor.set(f"trace {index + 1}{extra}   time {event.ydata:.0f} ms   "
                        f"amplitude {self.gather.data[index, j]:.4g}")

    def _on_press(self, event) -> None:
        """Middle button down over the gather or its header plot: start dragging the view.
        Left button down over the gather: start a box -- zoom, or spectrum / FK when that
        mode was clicked (not while the toolbar's zoom / pan is on)."""
        if self.ax is None or self.gather is None:
            return
        if event.button == MouseButton.LEFT:
            self._start_box(event)
            return
        if event.button != MouseButton.MIDDLE:
            return
        box = self.ax.get_window_extent()
        if self.ax_h is not None:                    # the header plot drags the traces too
            box = box.union([box, self.ax_h.get_window_extent()])
        if not (box.x0 <= event.x <= box.x1 and box.y0 <= event.y <= box.y1):
            return
        self.toolbar.push_current()                  # Back returns to here
        inner = self.ax.get_window_extent()
        self._drag = (event.x, event.y, self.ax.get_xlim(), self.ax.get_ylim(),
                      inner.width, inner.height)
        self.canvas.get_tk_widget().configure(cursor="fleur")

    def _pan(self, event) -> None:
        """Move the view with the mouse; it stops at the gather's edges."""
        x0, y0, xlim, ylim, width, height = self._drag
        n = self.display.shape[0]
        times = self.gather.times_ms
        half = 500.0 * self.gather.dt_s
        dx = (event.x - x0) * (xlim[1] - xlim[0]) / width
        dy = (event.y - y0) * (ylim[1] - ylim[0]) / height
        self.ax.set_xlim(_shift_inside(xlim, -dx, 0.0, n + 1.0))
        self.ax.set_ylim(_shift_inside(ylim, -dy, times[0] - half, times[-1] + half))
        self.canvas.draw_idle()

    def _on_release(self, event) -> None:
        """Middle button up: end the drag and redraw the wiggles for the new view. Left
        button up: finish the box (zoom, spectrum or FK)."""
        if self._box is not None and event.button == MouseButton.LEFT:
            self._end_box(event)
            return
        if self._drag is None or event.button != MouseButton.MIDDLE:
            return
        self._drag = None
        self.canvas.get_tk_widget().configure(cursor="")
        self.toolbar.push_current()
        self._view_changed()

    def _on_scroll(self, event) -> None:
        """Mouse wheel: zoom about the cursor. Over the gather = both axes; above or below
        it (the trace axes, the header plot) = the trace axis only; left of it (the time
        axis) = the time axis only. The zoom stops at the gather's edges."""
        if self.ax is None or self.gather is None:
            return
        box = self.ax.get_window_extent()
        in_x, in_y = box.x0 <= event.x <= box.x1, box.y0 <= event.y <= box.y1
        if in_x and in_y:
            zoom_traces = zoom_time = True
        elif in_x:
            zoom_traces, zoom_time = True, False
        elif in_y and event.x < box.x0:
            zoom_traces, zoom_time = False, True
        else:
            return
        x, y = self.ax.transData.inverted().transform(
            (np.clip(event.x, box.x0, box.x1), np.clip(event.y, box.y0, box.y1)))
        factor = 0.8 if event.button == "up" else 1.25
        if not self._home_pushed:                    # so the toolbar's Home / Back still work
            self.toolbar.push_current()
            self._home_pushed = True
        self._busy = True                            # one redraw for both axes
        if zoom_traces:
            n = self.display.shape[0]
            lo, hi = self.ax.get_xlim()
            self.ax.set_xlim(max(x + (lo - x) * factor, 0), min(x + (hi - x) * factor, n + 1))
        if zoom_time:
            times = self.gather.times_ms
            half = 500.0 * self.gather.dt_s
            bottom, top = self.ax.get_ylim()         # time runs downward: bottom > top
            self.ax.set_ylim(min(y + (bottom - y) * factor, times[-1] + half),
                             max(y + (top - y) * factor, times[0] - half))
        self._busy = False
        self.toolbar.push_current()
        self._view_changed()

    # ------------------------------------------------------------------ spectrum boxes
    def _to_data(self, event) -> tuple[float, float]:
        """Trace position and time (ms) under the mouse, held inside the gather's axes."""
        box = self.ax.get_window_extent()
        px = float(np.clip(event.x, box.x0, box.x1))
        py = float(np.clip(event.y, box.y0, box.y1))
        x, y = self.ax.transData.inverted().transform((px, py))
        return float(x), float(y)

    def _start_box(self, event) -> None:
        mode = self.box_mode.get()
        if mode not in _BOX_MODES.values() or self.toolbar.mode:  # toolbar zoom / pan in use
            return
        box = self.ax.get_window_extent()
        if not (box.x0 <= event.x <= box.x1 and box.y0 <= event.y <= box.y1):
            return
        x, y = self._to_data(event)
        colour = (_INK if mode == "Zoom"
                  else _box_style(self._box_count + 1)[0])        # the box it will become
        patch = Rectangle((x, y), 0, 0, fill=False, edgecolor=colour, linestyle="--",
                          linewidth=1.4, zorder=5, path_effects=_halo(1.4))
        self.ax.add_patch(patch)
        self._box = (event.x, event.y, x, y, patch, mode)

    def _grow_box(self, event) -> None:
        _, _, x0, y0, patch, _ = self._box
        x, y = self._to_data(event)
        patch.set_bounds(min(x0, x), min(y0, y), abs(x - x0), abs(y - y0))
        self.canvas.draw_idle()

    def _end_box(self, event) -> None:
        px, py, x0, y0, patch, mode = self._box
        self._box = None
        patch.remove()
        if abs(event.x - px) >= _MIN_BOX_PX and abs(event.y - py) >= _MIN_BOX_PX:
            x1, y1 = self._to_data(event)
            if mode == "Zoom":
                self.zoom_box((x0, x1), (y0, y1))
            elif mode == "FK":
                self.box_fk((x0, x1), (y0, y1))
            else:
                self.box_spectrum((x0, x1), (y0, y1))
        self.canvas.draw_idle()

    def zoom_box(self, x_range: tuple[float, float], t_range: tuple[float, float]) -> None:
        """Zoom the gather to a box (trace positions, ms), held inside the gather; the
        toolbar's Back returns to the view before."""
        if self.ax is None or self.gather is None:
            return
        n = self.display.shape[0]
        times = self.gather.times_ms
        half = 500.0 * self.gather.dt_s
        x0, x1 = max(min(x_range), 0.0), min(max(x_range), n + 1.0)
        t0, t1 = max(min(t_range), times[0] - half), min(max(t_range), times[-1] + half)
        if not (x0 < x1 and t0 < t1):
            return
        if not self._home_pushed:                    # so the toolbar's Home / Back still work
            self.toolbar.push_current()
            self._home_pushed = True
        self._busy = True                            # one redraw for both axes
        self.ax.set_xlim(x0, x1)
        self.ax.set_ylim(t1, t0)                     # time runs downward
        self._busy = False
        self.toolbar.push_current()
        self._view_changed()
        self.canvas.draw_idle()

    def _box_context(self) -> tuple[ViewSettings, np.ndarray, str]:
        """Settings, the processed gather without normalisation (file order) and the trace
        order as text, for measuring a box. Raises ValueError on a bad setting."""
        settings = self.settings()
        sort = self._field(self.sort_header.get())
        order_by = "file order" if sort == _FILE_ORDER else f"sorted by {header_mnemonic(sort)}"
        return settings, scale_gather(self._filtered, settings, normalize=False), order_by

    def _outline_box(self, x_range: tuple[float, float], t_range: tuple[float, float],
                     number: int, tag: str = "") -> None:
        """Outline box ``number`` on the gather with its label (until the next redraw)."""
        if self.ax is None:
            return
        (x0, x1), (t0, t1) = sorted(x_range), sorted(t_range)
        colour, style = _box_style(number)
        self.ax.add_patch(Rectangle((x0, t0), x1 - x0, t1 - t0, fill=False,
                                    edgecolor=colour, linestyle=style, linewidth=2.0,
                                    zorder=5, path_effects=_halo(2.0)))
        self.ax.text(x0, t0, f" #{number}{tag}", ha="left", va="top", color=_INK,
                     fontsize=getattr(self, "_font_size", 12), fontweight="bold",
                     zorder=6, clip_on=True,
                     bbox={"facecolor": "white", "alpha": 0.9, "edgecolor": colour,
                           "linewidth": 2.0, "pad": 2})
        self.canvas.draw_idle()

    def box_fk(self, x_range: tuple[float, float],
               t_range: tuple[float, float]) -> _FKWindow | None:
        """Take the traces and samples inside a box on the gather and show their FK spectrum
        in a new window.

        The box is outlined on the gather as ``#n FK`` until the next redraw. The window
        keeps a snapshot: later changes of file or settings do not change it.

        Args:
            x_range: The box's edges on the trace axis (display positions, trace k at x = k).
            t_range: The box's edges on the time axis, ms.

        Returns:
            The new window, or None if the box could not be measured (the reason is in the
            status bar).
        """
        if self.gather is None or self._filtered is None:
            return None
        try:
            settings, processed, order_by = self._box_context()
            box = measure_box_fk(self.gather, processed, self.order, x_range, t_range,
                                 number=self._box_count + 1, order_by=order_by,
                                 processing=processing_text(settings))
        except ValueError as exc:
            self.message(f"FK box: {exc}", error=True)
            return None
        self._box_count += 1
        self._outline_box(x_range, t_range, box.number, " FK")
        window = _FKWindow(self, box)
        self.fk_windows.append(window)
        self.message(f"FK box {box.describe()}")
        return window

    def box_spectrum(self, x_range: tuple[float, float],
                     t_range: tuple[float, float]) -> _BoxSpectrumWindow | None:
        """Measure the spectrum inside a box on the gather and show it in a new window.

        The box is outlined on the gather with its number until the next redraw. The
        spectrum is a snapshot: later changes of file or settings do not change it.

        Args:
            x_range: The box's edges on the trace axis (display positions, trace k at x = k).
            t_range: The box's edges on the time axis, ms.

        Returns:
            The new window, or None if the box could not be measured (the reason is in the
            status bar).
        """
        if self.gather is None or self._filtered is None:
            return None
        try:
            settings, processed, order_by = self._box_context()
            curve = measure_box_spectrum(
                self.gather, processed, self.order, x_range, t_range,
                number=self._box_count + 1, order_by=order_by,
                processing=processing_text(settings))
        except ValueError as exc:
            self.message(f"Spectrum box: {exc}", error=True)
            return None
        self._box_count += 1
        self._outline_box(x_range, t_range, curve.number)
        window = _BoxSpectrumWindow(self, [curve])
        self.box_spectra.append(window)
        self.message(f"Spectrum box {curve.describe()}")
        return window

    def spectrum_windows(self) -> list[_BoxSpectrumWindow]:
        """The spectrum-box windows still open, oldest first."""
        self.box_spectra = [w for w in self.box_spectra if w.winfo_exists()]
        return list(self.box_spectra)

    def open_fk_windows(self) -> list[_FKWindow]:
        """The FK windows still open, oldest first."""
        self.fk_windows = [w for w in self.fk_windows if w.winfo_exists()]
        return list(self.fk_windows)

    def spectrum_window_at(self, x_root: int, y_root: int,
                           exclude: _BoxSpectrumWindow | None = None) -> _BoxSpectrumWindow | None:
        """The spectrum-box window under a screen point (a drop target).

        Args:
            x_root: Screen x, pixels.
            y_root: Screen y, pixels.
            exclude: A window that is never the answer (the one being dragged); when it
                covers the point, there is no target.

        Returns:
            The window shown at that point, or None.
        """
        windows = self.spectrum_windows()
        try:
            widget = self.root.winfo_containing(x_root, y_root)
        except (tk.TclError, KeyError):              # a Tk-internal widget without a name
            widget = None
        if widget is not None:
            top = widget.winfo_toplevel()
            return next((w for w in windows if w is top and w is not exclude), None)
        try:                                          # by geometry, topmost window first
            order = [str(name) for name in
                     self.root.tk.splitlist(self.root.tk.call("wm", "stackorder", "."))]
        except tk.TclError:
            order = []
        rank = {name: i for i, name in enumerate(order)}
        for window in sorted(windows, key=lambda w: -rank.get(str(w), -1)):
            x, y = window.winfo_rootx(), window.winfo_rooty()
            if x <= x_root < x + window.winfo_width() and y <= y_root < y + window.winfo_height():
                return None if window is exclude else window
        return None

    # ------------------------------------------------------------------ windows
    def show_spectrum(self) -> None:
        """Open (or raise) the frequency-spectrum window."""
        if self.gather is None:
            return
        if self.spectrum is None or not self.spectrum.winfo_exists():
            self.spectrum = _SpectrumWindow(self)
        self.spectrum.lift()
        self.spectrum.refresh()

    def show_trace_headers(self) -> _TraceHeaderWindow | None:
        """Open the trace-header table."""
        return _TraceHeaderWindow(self) if self.gather is not None else None

    def show_file_headers(self) -> tk.Toplevel | None:
        """Open the textual and binary file headers."""
        if self.gather is None:
            return None
        win = tk.Toplevel(self.root)
        win.title(f"File headers: {self.gather.path.name}")
        win.geometry("980x760")
        book = ttk.Notebook(win)
        book.pack(fill="both", expand=True)
        text = tk.Text(book, font=("TkFixedFont", 10), wrap="none")
        text.insert("1.0", "\n".join(self.gather.textual))
        text.configure(state="disabled")
        book.add(text, text="Textual header")
        table = ttk.Treeview(book, columns=("field", "value"), show="headings")
        table.heading("field", text="Field")
        table.heading("value", text="Value")
        table.column("field", width=560)
        for field, value in self.gather.binary.items():
            table.insert("", "end", values=(field, value))
        book.add(table, text="Binary header")
        return win

    # ------------------------------------------------------------------ saving
    def _ask_save(self, title: str, default: str, types: list[tuple[str, str]]) -> Path | None:
        name = filedialog.asksaveasfilename(title=title, initialdir=str(default_save_dir()),
                                            initialfile=default, filetypes=types,
                                            defaultextension=types[0][1].lstrip("*"))
        return Path(name) if name else None

    def ask_save_figure(self) -> None:
        """Save-figure dialog (PNG or PDF)."""
        if self.gather is None:
            return
        path = self._ask_save("Save figure", f"{self.gather.path.stem}.png",
                              [("PNG", "*.png"), ("PDF", "*.pdf")])
        if path is not None:
            self.save_figure(path)

    def save_figure(self, path: str | Path, dpi: int = 200) -> Path | None:
        """Save the current view.

        Args:
            path: ``.png`` or ``.pdf`` file.
            dpi: Resolution of a PNG.

        Returns:
            The path, or None if it was refused (the reason is in the status bar).
        """
        try:
            path = prepare_output(path)
            self.fig.savefig(path, dpi=dpi, facecolor=_SURFACE)
        except (OSError, ValueError) as exc:
            self.message(str(exc), error=True)
            return None
        self.message(f"Figure saved: {path}")
        return path

    def ask_save_segy(self) -> None:
        """Save-SEG-Y dialog."""
        if self.gather is None:
            return
        path = self._ask_save("Save processed SEG-Y", f"{self.gather.path.stem}_VIEW.sgy",
                              [("SEG-Y", "*.sgy")])
        if path is not None:
            self.save_segy(path)

    def save_segy(self, path: str | Path) -> Path | None:
        """Write the gather with polarity, bandpass, AGC and gain applied (not the
        normalisation).

        Args:
            path: Output file.

        Returns:
            The path, or None if it was refused (the reason is in the status bar).
        """
        try:
            out = save_processed_segy(self.gather, path, self.settings())
        except (OSError, ValueError) as exc:
            self.message(str(exc), error=True)
            return None
        self.message(f"SEG-Y saved: {out}  (normalisation is display only, not written)")
        return out


class _SpectrumWindow(tk.Toplevel):
    """Mean amplitude spectrum of the traces and time range in view: processed over input."""

    def __init__(self, viewer: SegyViewer) -> None:
        super().__init__(viewer.root)
        self.viewer = viewer
        self.title("Frequency spectrum")
        self.geometry("820x560")
        self.scale = tk.StringVar(value="dB")
        self.f_max = tk.StringVar(value="125")
        bar = ttk.Frame(self, padding=4)
        bar.pack(fill="x")
        for name in ("dB", "Linear"):
            ttk.Radiobutton(bar, text=name, value=name, variable=self.scale,
                            command=self.refresh).pack(side="left")
        ttk.Label(bar, text="   Max frequency (Hz)").pack(side="left")
        box = ttk.Entry(bar, textvariable=self.f_max, width=7)
        box.pack(side="left", padx=4)
        box.bind("<Return>", lambda _e: self.refresh())
        ttk.Button(bar, text="Refresh (current view)", command=self.refresh).pack(
            side="left", padx=8)
        self.fig = Figure(figsize=(8, 5), dpi=100, facecolor=_SURFACE)
        self.canvas = FigureCanvasTkAgg(self.fig, master=self)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)

    def refresh(self) -> None:
        """Recompute for the main window's current view and redraw."""
        viewer = self.viewer
        gather = viewer.gather
        if gather is None or viewer.ax is None:
            return
        i0, i1, j0, j1 = viewer._visible()
        traces = viewer.order[i0: i1 + 1]
        samples = slice(j0, j1)
        try:
            settings = viewer.settings()
            f_max = float(self.f_max.get())
            freqs, raw = amplitude_spectrum(gather.data, gather.dt_s, traces=traces,
                                            samples=samples)
            _, done = amplitude_spectrum(scale_gather(viewer._filtered, settings, normalize=False),
                                         gather.dt_s, traces=traces, samples=samples)
        except (ValueError, TypeError) as exc:
            viewer.message(f"Spectrum: {exc}", error=True)
            return
        self.fig.clear()
        ax = self.fig.add_subplot(111)
        ax.set_facecolor(_SURFACE)
        for values, colour, label, width in ((raw, _GREY, "Input", 1.4),
                                             (done, _SERIES, "Processed", 1.8)):
            top = float(values.max())
            values = values / top if top > 0 else values
            if self.scale.get() == "dB":
                values = 20 * np.log10(np.maximum(values, 1e-6))
            ax.plot(freqs, values, color=colour, linewidth=width, label=label)
        ax.set_xlim(0, min(f_max, freqs[-1]))
        if self.scale.get() == "dB":
            ax.set_ylim(-80, 3)
            ax.set_ylabel("Amplitude (dB re own peak)")
        else:
            ax.set_ylabel("Amplitude / own peak")
        ax.set_xlabel("Frequency (Hz)")
        ax.grid(True, color="#e1e0d9", linewidth=0.6)
        ax.legend(frameon=False, fontsize=9)
        t = gather.times_ms
        ax.set_title(f"{gather.path.name}: mean of {len(traces)} traces, "
                     f"{t[j0]:.0f} to {t[j1 - 1]:.0f} ms   ({processing_text(settings).lower()})",
                     loc="left", fontsize=9)
        self.fig.tight_layout()
        self.canvas.draw_idle()


class _BoxSpectrumWindow(tk.Toplevel):
    """Spectra of boxes drawn on gathers. Drag the grip onto another such window (or use
    Overlay onto) to overlay this window's curves there.

    Args:
        viewer: The viewer.
        curves: The spectra shown at first.
    """

    def __init__(self, viewer: SegyViewer, curves: list[SpectrumCurve]) -> None:
        super().__init__(viewer.root)
        self.viewer = viewer
        self.curves: list[SpectrumCurve] = []
        self.geometry("900x660")
        self.data = tk.StringVar(value="Processed")
        self.norm = tk.StringVar(value="Each to its own maximum")
        self.scale = tk.StringVar(value="dB")
        self.f_max = tk.StringVar(value="125")
        self._ghost: tk.Toplevel | None = None
        self._target: _BoxSpectrumWindow | None = None

        self.frame = tk.Frame(self, highlightthickness=3)
        self.frame.pack(fill="both", expand=True)
        self._edge = self.frame.cget("background")
        self.frame.configure(highlightbackground=self._edge, highlightcolor=self._edge)
        bar = ttk.Frame(self.frame, padding=4)
        bar.pack(fill="x")
        self.grip = tk.Label(bar, text="  Drag here onto another spectrum window to overlay  ",
                             relief="raised", borderwidth=2, cursor="fleur", padx=4, pady=3)
        self.grip.pack(side="left")
        self.grip.bind("<ButtonPress-1>", self._drag_start)
        self.grip.bind("<B1-Motion>", self._drag_move)
        self.grip.bind("<ButtonRelease-1>", self._drag_end)
        self.menu = tk.Menu(self, tearoff=False, postcommand=self._fill_menu)
        ttk.Menubutton(bar, text="Overlay onto", menu=self.menu).pack(side="left", padx=6)
        ttk.Button(bar, text="Save figure…", command=self.ask_save).pack(side="right")

        row = ttk.Frame(self.frame, padding=(4, 0))
        row.pack(fill="x")
        ttk.Label(row, text="Normalise:").pack(side="left")
        for name in _SPEC_NORM:
            ttk.Radiobutton(row, text=name, value=name, variable=self.norm,
                            command=self.refresh).pack(side="left", padx=3)
        row = ttk.Frame(self.frame, padding=4)
        row.pack(fill="x")
        ttk.Label(row, text="Spectrum of:").pack(side="left")
        for name in ("Processed", "Input"):
            ttk.Radiobutton(row, text=name, value=name, variable=self.data,
                            command=self.refresh).pack(side="left", padx=3)
        ttk.Label(row, text="    Scale:").pack(side="left")
        for name in ("dB", "Linear"):
            ttk.Radiobutton(row, text=name, value=name, variable=self.scale,
                            command=self.refresh).pack(side="left", padx=3)
        ttk.Label(row, text="    Max frequency (Hz)").pack(side="left")
        box = ttk.Entry(row, textvariable=self.f_max, width=7)
        box.pack(side="left", padx=4)
        box.bind("<Return>", lambda _e: self.refresh())

        bottom = ttk.Frame(self.frame, padding=4)
        bottom.pack(side="bottom", fill="x")
        self.listing = tk.Listbox(bottom, height=4, selectmode="extended",
                                  exportselection=False)
        self.listing.pack(side="left", fill="x", expand=True)
        ttk.Button(bottom, text="Remove selected", command=self.remove_selected).pack(
            side="left", padx=4)
        self.fig = Figure(figsize=(8, 5), dpi=100, facecolor=_SURFACE)
        self.canvas = FigureCanvasTkAgg(self.fig, master=self.frame)
        toolbar = NavigationToolbar2Tk(self.canvas, self.frame, pack_toolbar=False)
        toolbar.pack(side="bottom", fill="x")
        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        self.add_curves(curves)

    # ------------------------------------------------------------------ curves
    def add_curves(self, curves: list[SpectrumCurve]) -> int:
        """Overlay ``curves`` (a curve already shown is not added twice) and redraw.

        Returns:
            How many were added.
        """
        have = {c.number for c in self.curves}
        new = [c for c in curves if c.number not in have]
        self.curves += new
        self.title("Spectrum " + " + ".join(f"#{c.number}" for c in self.curves))
        self.listing.delete(0, "end")
        for curve in self.curves:
            self.listing.insert("end", curve.describe())
        self.refresh()
        return len(new)

    def remove_selected(self) -> None:
        """Take the curves selected in the list out (the window closes with the last)."""
        drop = set(self.listing.curselection())
        if not drop:
            return
        keep = [c for i, c in enumerate(self.curves) if i not in drop]
        if not keep:
            self.destroy()
            return
        self.curves = []
        self.add_curves(keep)

    def overlay_onto(self, target: _BoxSpectrumWindow) -> int:
        """Overlay this window's curves onto ``target``; this window stays open.

        Returns:
            How many curves ``target`` gained.
        """
        added = target.add_curves(self.curves)
        target.lift()
        self.viewer.message(
            f"Overlaid {', '.join(f'#{c.number}' for c in self.curves)} onto "
            f"{target.title()}" + ("" if added else " (already there)"))
        return added

    def _fill_menu(self) -> None:
        self.menu.delete(0, "end")
        others = [w for w in self.viewer.spectrum_windows() if w is not self]
        for window in others:
            self.menu.add_command(label=window.title(),
                                  command=lambda w=window: self.overlay_onto(w))
        if not others:
            self.menu.add_command(label="(no other spectrum window)", state="disabled")

    # ------------------------------------------------------------------ drag and drop
    def highlight(self, on: bool) -> None:
        """Mark this window as the drop target (a blue border)."""
        colour = _DROP if on else self._edge
        self.frame.configure(highlightbackground=colour, highlightcolor=colour)

    def _drag_start(self, event) -> None:
        self._ghost = tk.Toplevel(self)
        self._ghost.overrideredirect(True)
        try:
            self._ghost.attributes("-topmost", True)
        except tk.TclError:
            pass
        tk.Label(self._ghost, text=" + ".join(f"#{c.number}" for c in self.curves),
                 background=_DROP, foreground="white", padx=6, pady=2).pack()
        self._drag_move(event)

    def _drag_move(self, event) -> None:
        if self._ghost is not None:                  # beside the pointer, not under it
            self._ghost.geometry(f"+{event.x_root + 14}+{event.y_root + 14}")
        target = self.viewer.spectrum_window_at(event.x_root, event.y_root, exclude=self)
        if target is not self._target:
            if self._target is not None and self._target.winfo_exists():
                self._target.highlight(False)
            if target is not None:
                target.highlight(True)
            self._target = target

    def _drag_end(self, event) -> None:
        if self._ghost is not None:
            self._ghost.destroy()
            self._ghost = None
        if self._target is not None and self._target.winfo_exists():
            self._target.highlight(False)
        self._target = None
        target = self.viewer.spectrum_window_at(event.x_root, event.y_root, exclude=self)
        if target is not None:
            self.overlay_onto(target)

    # ------------------------------------------------------------------ drawing
    def refresh(self) -> None:
        """Redraw the curves with the chosen data, normalisation and scale."""
        if not self.curves:
            return
        try:
            f_max = float(self.f_max.get())
        except ValueError:
            self.viewer.message(f"Max frequency: {self.f_max.get()!r} is not a number",
                                error=True)
            return
        mode = _SPEC_NORM[self.norm.get()]
        processed = self.data.get() == "Processed"
        values = normalize_spectra([c.processed if processed else c.input for c in self.curves],
                                   mode)
        db = self.scale.get() == "dB"
        top = max(float(v.max()) for v in values)
        floor = (top if top > 0 else 1.0) * 1e-6
        self.fig.clear()
        ax = self.fig.add_subplot(111)
        ax.set_facecolor(_SURFACE)
        f_end = min(f_max, max(float(c.freqs[-1]) for c in self.curves))
        peaks = []
        for curve, v in zip(self.curves, values):
            y = 20 * np.log10(np.maximum(v, floor)) if db else v
            colour, style = _box_style(curve.number)        # the colour of its box on the gather
            ax.plot(curve.freqs, y, color=colour, linestyle=style, linewidth=1.8,
                    label=curve.label)
            band = curve.freqs <= f_end
            peaks.append(float(np.max(y[band] if band.any() else y)))
        ax.set_xlim(0, f_end)
        if db:
            ax.set_ylim(max(peaks) - 80, max(peaks) + 3)
        else:
            ax.set_ylim(0, 1.05 * max(peaks) if max(peaks) > 0 else 1)
        ax.set_ylabel({("each", True): "Amplitude (dB re own maximum)",
                       ("each", False): "Amplitude / own maximum",
                       ("common", True): "Amplitude (dB re the largest maximum)",
                       ("common", False): "Amplitude / largest maximum",
                       ("none", True): "Amplitude (dB re 1 data unit)",
                       ("none", False): "Amplitude (data units)"}[mode, db])
        ax.set_xlabel("Frequency (Hz)")
        ax.grid(True, color="#e1e0d9", linewidth=0.6)
        what = "processed" if processed else "input"
        if len(self.curves) > 1:
            ax.legend(frameon=False, fontsize=9)
            title = (f"{len(self.curves)} spectra overlaid ({what}; "
                     f"{self.norm.get().lower()}); mean amplitude spectrum of each box")
        else:
            title = f"{self.curves[0].describe()}  [{what}]"
        width = self.fig.get_size_inches()[0] * 72.0 * 0.95       # points
        ax.set_title(title, loc="left", fontsize=max(6.0, min(9.0, width / (0.6 * len(title)))))
        self.fig.tight_layout()
        self.canvas.draw_idle()

    # ------------------------------------------------------------------ saving
    def ask_save(self) -> None:
        """Save-figure dialog (PNG or PDF)."""
        name = filedialog.asksaveasfilename(
            parent=self, title="Save spectrum figure", initialdir=str(default_save_dir()),
            initialfile="spectrum_" + "_".join(str(c.number) for c in self.curves) + ".png",
            filetypes=[("PNG", "*.png"), ("PDF", "*.pdf")], defaultextension=".png")
        if name:
            self.save_figure(name)

    def save_figure(self, path: str | Path, dpi: int = 200) -> Path | None:
        """Save the figure.

        Args:
            path: ``.png`` or ``.pdf`` file.
            dpi: Resolution of a PNG.

        Returns:
            The path, or None if it was refused (the reason is in the viewer's status bar).
        """
        try:
            path = prepare_output(path)
            self.fig.savefig(path, dpi=dpi, facecolor=_SURFACE)
        except (OSError, ValueError) as exc:
            self.viewer.message(str(exc), error=True)
            return None
        self.viewer.message(f"Spectrum figure saved: {path}")
        return path


class _FKWindow(tk.Toplevel):
    """FK amplitude spectrum of one box drawn on a gather (a snapshot of its samples).

    Spacing, padding, taper and the data shown recompute from the snapshot; the dB range,
    maximum frequency, colours and aliasing guide only redraw.

    Args:
        viewer: The viewer.
        box: The box's samples (:func:`wvl_SeisVoir.model.measure_box_fk`).
    """

    def __init__(self, viewer: SegyViewer, box: FKBox) -> None:
        super().__init__(viewer.root)
        self.viewer = viewer
        self.box = box
        self.title(box.label)
        self.geometry("1040x840")
        spacing = box.median_spacing
        nyquist = 0.5 / box.dt_s
        self.data = tk.StringVar(value="Processed")
        self.spacing = tk.StringVar(value="Receiver X/Y grid")
        self.dx = tk.StringVar(value=f"{spacing:.4g}" if spacing else "")
        self.pad = tk.StringVar(value="1x")
        self.taper = tk.StringVar(value="10")
        self.balance = tk.BooleanVar(value=True)
        self.smooth = tk.StringVar(value="1")
        self.db_range = tk.StringVar(value="60")
        self.f_max = tk.StringVar(value=f"{min(125.0, nyquist):g}")
        self.cmap = tk.StringVar(value="Blue-green-yellow-red")
        self.guide = tk.BooleanVar(value=True)
        self.velocities = tk.StringVar(value="")
        self.readout = tk.StringVar()
        self.result: FKResult | None = None
        self.ax = None
        self._key: tuple | None = None
        self._db = self._freqs = self._k = None     # the principal band as drawn, for the readout

        def entry(parent, var, width):
            widget = ttk.Entry(parent, textvariable=var, width=width)
            widget.bind("<Return>", lambda _e: self.refresh())
            return widget

        def combo(parent, var, values, width):
            widget = ttk.Combobox(parent, textvariable=var, values=list(values),
                                  state="readonly", width=width)
            widget.bind("<<ComboboxSelected>>", lambda _e: self.refresh())
            return widget

        row = ttk.Frame(self, padding=(4, 4, 4, 0))
        row.pack(fill="x")
        ttk.Label(row, text="Spectrum of:").pack(side="left")
        for name in ("Processed", "Input"):
            ttk.Radiobutton(row, text=name, value=name, variable=self.data,
                            command=self.refresh).pack(side="left", padx=2)
        ttk.Label(row, text="   Spacing:").pack(side="left")
        combo(row, self.spacing, _FK_SPACING, 17).pack(side="left", padx=2)
        ttk.Label(row, text="dx (m)").pack(side="left", padx=(6, 0))
        entry(row, self.dx, 7).pack(side="left", padx=2)
        ttk.Label(row, text="   Zero padding").pack(side="left")
        combo(row, self.pad, _FK_PADS, 4).pack(side="left", padx=2)
        ttk.Label(row, text="   Taper (%)").pack(side="left")
        entry(row, self.taper, 4).pack(side="left", padx=2)
        ttk.Checkbutton(row, text="Balance traces", variable=self.balance,
                        command=self.refresh).pack(side="left", padx=(10, 2))
        ttk.Label(row, text="   Smooth (cells)").pack(side="left")
        combo(row, self.smooth, _FK_SMOOTH, 4).pack(side="left", padx=2)

        row = ttk.Frame(self, padding=4)
        row.pack(fill="x")
        ttk.Label(row, text="dB range").pack(side="left")
        entry(row, self.db_range, 5).pack(side="left", padx=2)
        ttk.Label(row, text="   Max frequency (Hz)").pack(side="left")
        entry(row, self.f_max, 6).pack(side="left", padx=2)
        ttk.Label(row, text="   Colours").pack(side="left")
        combo(row, self.cmap, _FK_CMAPS, 20).pack(side="left", padx=2)
        ttk.Checkbutton(row, text="Aliasing guide", variable=self.guide,
                        command=self.refresh).pack(side="left", padx=(10, 2))
        ttk.Label(row, text="velocities").pack(side="left")
        entry(row, self.velocities, 16).pack(side="left", padx=2)
        ttk.Button(row, text="Save figure…", command=self.ask_save).pack(side="right")

        bottom = ttk.Frame(self, padding=4)
        bottom.pack(side="bottom", fill="x")
        self.description = ttk.Label(bottom, wraplength=1000, justify="left")
        self.description.pack(anchor="w")
        self.warning = ttk.Label(bottom, wraplength=1000, justify="left", foreground=_WARN)
        self.warning.pack(anchor="w")
        ttk.Label(self, textvariable=self.readout, padding=(4, 0)).pack(side="bottom", anchor="w")
        self.fig = Figure(figsize=(9, 6), dpi=100, facecolor=_SURFACE)
        self.canvas = FigureCanvasTkAgg(self.fig, master=self)
        toolbar = NavigationToolbar2Tk(self.canvas, self, pack_toolbar=False)
        toolbar.pack(side="bottom", fill="x")
        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        self.canvas.mpl_connect("motion_notify_event", self._on_motion)
        self.refresh()

    # ------------------------------------------------------------------ settings
    @staticmethod
    def _number(var: tk.StringVar, what: str) -> float:
        try:
            return float(var.get())
        except ValueError:
            raise ValueError(f"{what}: {var.get()!r} is not a number") from None

    def velocity_list(self) -> list[float]:
        """The typed velocities (m/s, or traces/s per trace), as positive numbers.

        Raises:
            ValueError: If an item is not a number or is 0.
        """
        out = []
        for item in self.velocities.get().replace(",", " ").split():
            try:
                value = abs(float(item))
            except ValueError:
                raise ValueError(f"velocities: {item!r} is not a number") from None
            if value == 0:
                raise ValueError("velocities: 0 is not a velocity")
            out.append(value)
        return out

    # ------------------------------------------------------------------ drawing
    def refresh(self) -> None:
        """Recompute (when spacing, padding, taper or data changed) and redraw."""
        try:
            spacing = _FK_SPACING[self.spacing.get()]
            text = self.dx.get().strip()
            dx = self._number(self.dx, "dx") if text and spacing != "trace" else None
            pad = int(self.pad.get().rstrip("x"))
            taper = self._number(self.taper, "Taper") / 100.0
            which = "processed" if self.data.get() == "Processed" else "input"
            balance = self.balance.get()
            key = (spacing, dx, pad, taper, which, balance)
            if key != self._key or self.result is None:
                self.result = self.box.compute(spacing, dx, pad=pad, taper=taper, which=which,
                                               balance=balance)
                self._key = key
            smooth = 0.0 if self.smooth.get() == "Off" else float(self.smooth.get())
            db_range = self._number(self.db_range, "dB range")
            f_max = self._number(self.f_max, "Max frequency")
            if not (db_range > 0 and f_max > 0):
                raise ValueError("dB range and max frequency must be positive")
            velocities = self.velocity_list()
        except ValueError as exc:
            self.warning.configure(text=str(exc))
            self.viewer.message(f"FK #{self.box.number}: {exc}", error=True)
            return
        self._draw(db_range, f_max, velocities, smooth * pad)

    def _draw(self, db_range: float, f_max: float, velocities: list[float],
              smooth_bins: float = 0.0) -> None:
        r = self.result
        metres = r.unit == "m"
        scale = 1000.0 if metres else 1.0              # cycles/km, or cycles/trace
        k, k_n = r.k * scale, r.k_nyquist * scale
        dk = float(k[1] - k[0]) if len(k) > 1 else 1.0
        rows = r.freqs <= f_max
        rows[: 2] = True
        freqs = r.freqs[rows]
        df = float(freqs[1] - freqs[0])
        amp = smooth_fk(r.amp, smooth_bins, smooth_bins) if smooth_bins else r.amp
        top = float(amp.max())
        db = 20 * np.log10(np.maximum(amp[rows] / (top if top > 0 else 1.0), 1e-12))
        db = np.maximum(db, -db_range)
        self._db, self._freqs, self._k = db, freqs, k
        guide = self.guide.get()
        cmap = _FK_CMAPS[self.cmap.get()]
        alias_name, alias = _ALIAS[cmap]
        veil, veil_alpha = _REPEAT_VEIL[cmap]

        self.fig.clear()
        ax = self.ax = self.fig.add_subplot(111)
        ax.set_facecolor("white")
        if guide:                                      # the spectrum is periodic in k: 2·k_N
            image = np.concatenate([db, db, db], axis=1)
            k_img = np.concatenate([k - 2 * k_n, k, k + 2 * k_n])
        else:
            image, k_img = db, k
        im = ax.imshow(image, origin="lower", aspect="auto", cmap=cmap,
                       vmin=-db_range, vmax=0, interpolation="nearest",
                       extent=(k_img[0] - dk / 2, k_img[-1] + dk / 2,
                               freqs[0] - df / 2, freqs[-1] + df / 2))
        f_top = float(freqs[-1])
        ax.set_ylim(0, f_top)
        notes = []
        if guide:
            ax.set_xlim(-2 * k_n, 2 * k_n)
            for lo, hi in ((-2 * k_n, -k_n), (k_n, 2 * k_n)):
                ax.axvspan(lo, hi, facecolor=veil, alpha=veil_alpha, linewidth=0, zorder=2)
            for sign in (-1, 1):
                ax.axvline(sign * k_n, color=_INK, linestyle="--", linewidth=1.2, zorder=4,
                           path_effects=_halo(1.2))
                ax.text(sign * (k_n + 0.02 * k_n), 0.985 * f_top,
                        f"{'+' if sign > 0 else '−'}Nyquist", ha="left" if sign > 0 else "right",
                        va="top", fontsize=9, color=_INK, zorder=6,
                        bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "none",
                              "pad": 1.5})
            for i, v in enumerate(velocities):
                f_alias = v * r.k_nyquist
                if f_alias < f_top:
                    notes.append(f"{v:g} > {f_alias:.1f} Hz")
                for sign in (-1, 1):
                    kk = np.array([0.0, sign * 2 * k_n])          # the true line, unwrapped
                    ax.plot(kk, v * np.abs(kk) / scale, color=_INK, linewidth=1.1, zorder=5,
                            path_effects=_halo(1.1))
                    for n, kb, fb in alias_branches(sign * v, r.dx, f_top):
                        if n:
                            ax.plot(kb * scale, fb, color=alias, linestyle=":", linewidth=1.8,
                                    zorder=5, path_effects=_halo(1.8))
                # label on the k > 0 line, inside the axes, at staggered points along it
                k_end = min(f_top / v * scale, 2 * k_n)
                share = 0.9 - 0.13 * (i % 5)
                ax.text(share * k_end, share * v * k_end / scale, f" {v:g}", ha="left",
                        va="top", fontsize=9, color=_INK, zorder=6, clip_on=True,
                        bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "none",
                              "pad": 1})
        else:
            ax.set_xlim(-k_n, k_n)
        unit = "cycles/km" if metres else "cycles/trace"
        ax.set_xlabel(f"Wavenumber k ({unit});  k > 0: later toward the right of the display")
        ax.set_ylabel("Frequency (Hz)")
        self.fig.colorbar(im, ax=ax, pad=0.015, label="Amplitude (dB re maximum)")
        what = "processed" if self.data.get() == "Processed" else "input"
        extra = [s for s, on in (("balanced", self.balance.get()),
                                 (f"smoothed {self.smooth.get()}", self.smooth.get() != "Off"))
                 if on]
        title = (f"{self.box.label}  [{', '.join([what, *extra])}]   {r.spacing_text()}")
        if guide and velocities:
            unit = "m/s" if metres else "traces/s"
            where = ", ".join(notes) if notes else f"none below {f_top:.0f} Hz"
            title += (f"\nvelocity ({unit}), solid = true line, {alias_name} dotted = aliased; "
                      f"aliases above: {where}")
        width = self.fig.get_size_inches()[0] * 72.0 * 0.95
        longest = max(len(line) for line in title.split("\n"))
        ax.set_title(title, loc="left", fontsize=max(6.0, min(10.0, width / (0.6 * longest))))
        bottom = 0.0
        if r.warnings:                                 # on the figure, so a saved PNG keeps them
            text = "\n".join(r.warnings)
            self.fig.text(0.01, 0.006, text, ha="left", va="bottom", color=_WARN, fontsize=9,
                          wrap=True)
            height = self.fig.get_size_inches()[1] * 72.0
            bottom = min(0.3, (12.5 * (text.count("\n") + 1) + 8) / height)
        self.fig.tight_layout(rect=(0, bottom, 1, 1))
        self.canvas.draw_idle()
        self.description.configure(text=self.box.describe())
        self.warning.configure(text="")

    def _on_motion(self, event) -> None:
        """Cursor readout: frequency, wavenumber, wavelength, apparent velocity, amplitude."""
        if self.ax is None or event.inaxes is not self.ax or event.xdata is None:
            self.readout.set("")
            return
        r = self.result
        metres = r.unit == "m"
        scale = 1000.0 if metres else 1.0
        f, k = float(event.ydata), float(event.xdata) / scale
        k_n = r.k_nyquist
        k_band = (k + k_n) % (2 * k_n) - k_n           # the same point in the principal band
        i = int(np.argmin(np.abs(self._freqs - f)))
        j = int(np.argmin(np.abs(self._k / scale - k_band)))
        unit, k_unit = ("m", "cycles/km") if metres else ("traces", "cycles/trace")
        text = f"f {f:.1f} Hz   k {k * scale:+.3g} {k_unit}"
        if k != 0:
            v = f / k
            text += (f"   wavelength {1 / abs(k):.4g} {unit}   apparent velocity {v:+.4g} "
                     f"{unit}/s (aliases above {abs(v) * k_n:.1f} Hz)")
        text += f"   {self._db[i, j]:.1f} dB"
        if abs(k) > k_n:
            text += f"   [beyond Nyquist: repeat of k = {k_band * scale:+.3g}]"
        self.readout.set(text)

    # ------------------------------------------------------------------ saving
    def ask_save(self) -> None:
        """Save-figure dialog (PNG or PDF)."""
        name = filedialog.asksaveasfilename(
            parent=self, title="Save FK figure", initialdir=str(default_save_dir()),
            initialfile=f"fk_{self.box.number}_{self.box.path.stem}.png",
            filetypes=[("PNG", "*.png"), ("PDF", "*.pdf")], defaultextension=".png")
        if name:
            self.save_figure(name)

    def save_figure(self, path: str | Path, dpi: int = 200) -> Path | None:
        """Save the figure.

        Args:
            path: ``.png`` or ``.pdf`` file.
            dpi: Resolution of a PNG.

        Returns:
            The path, or None if it was refused (the reason is in the viewer's status bar).
        """
        try:
            path = prepare_output(path)
            self.fig.savefig(path, dpi=dpi, facecolor=_SURFACE)
        except (OSError, ValueError) as exc:
            self.viewer.message(str(exc), error=True)
            return None
        self.viewer.message(f"FK figure saved: {path}")
        return path


class _TraceHeaderWindow(tk.Toplevel):
    """Trace headers as a table: one row per trace (display order), chosen columns."""

    def __init__(self, viewer: SegyViewer) -> None:
        super().__init__(viewer.root)
        self.viewer = viewer
        gather = viewer.gather
        self.title(f"Trace headers: {gather.path.name}")
        self.geometry("1250x700")
        vary = varying_headers(gather)
        self.names = vary + [n for n in gather.headers.columns if n not in vary]
        self.frame = gather.headers.iloc[viewer.order]

        left = ttk.Frame(self, padding=4)
        left.pack(side="left", fill="y")
        ttk.Label(left, text="Header fields (Ctrl / Shift + click)").pack(anchor="w")
        box = ttk.Frame(left)
        box.pack(fill="both", expand=True)
        self.fields = tk.Listbox(box, selectmode="extended", width=72, exportselection=False)
        scroll = ttk.Scrollbar(box, orient="vertical", command=self.fields.yview)
        self.fields.configure(yscrollcommand=scroll.set)
        self.fields.pack(side="left", fill="both", expand=True)
        scroll.pack(side="left", fill="y")
        for name in self.names:
            self.fields.insert("end", header_label(name))
        self.fields.selection_set(0, max(len(vary) - 1, 0))
        ttk.Button(left, text="Show selected", command=self.fill).pack(fill="x", pady=(4, 1))
        ttk.Button(left, text="Save table as CSV…", command=self.ask_save).pack(fill="x")

        right = ttk.Frame(self)
        right.pack(side="left", fill="both", expand=True)
        self.table = ttk.Treeview(right, show="headings")
        ys = ttk.Scrollbar(right, orient="vertical", command=self.table.yview)
        xs = ttk.Scrollbar(right, orient="horizontal", command=self.table.xview)
        self.table.configure(yscrollcommand=ys.set, xscrollcommand=xs.set)
        ys.pack(side="right", fill="y")
        xs.pack(side="bottom", fill="x")
        self.table.pack(fill="both", expand=True)
        self.fill()

    def selected(self) -> list[str]:
        """The header fields chosen in the list."""
        return [self.names[i] for i in self.fields.curselection()]

    def fill(self) -> None:
        """Rebuild the table with the chosen columns."""
        names = self.selected()
        self.table.delete(*self.table.get_children())
        self.table.configure(columns=["trace", *names])
        self.table.heading("trace", text="trace")
        self.table.column("trace", width=60, stretch=False, anchor="e")
        for name in names:
            self.table.heading(name, text=header_mnemonic(name))
            self.table.column(name, width=max(90, 11 * len(header_mnemonic(name))),
                              stretch=False, anchor="e")
        for index, row in zip(self.frame.index, self.frame[names].itertuples(index=False)):
            self.table.insert("", "end", values=(index + 1, *row))

    def ask_save(self) -> None:
        """Save the shown columns as CSV."""
        name = filedialog.asksaveasfilename(
            parent=self, title="Save trace headers", initialdir=str(default_save_dir()),
            initialfile=f"{self.viewer.gather.path.stem}_headers.csv",
            filetypes=[("CSV", "*.csv")], defaultextension=".csv")
        if name:
            self.save(name)

    def save(self, path: str | Path) -> Path | None:
        """Write the shown columns to ``path``.

        Args:
            path: The CSV file.

        Returns:
            The path, or None if it was refused.
        """
        names = self.selected()
        table = self.frame[names].copy()
        table.columns = [header_mnemonic(n) for n in names]
        table.insert(0, "trace", self.frame.index + 1)
        try:
            path = prepare_output(path)
            table.to_csv(path, index=False)
        except (OSError, ValueError) as exc:
            messagebox.showerror("Save trace headers", str(exc), parent=self)
            return None
        self.viewer.message(f"Trace headers saved: {path}")
        return path


def main(path: str | Path | None = None) -> None:
    """Open the viewer window and run until it is closed.

    Args:
        path: A SEG-Y file or a folder to open at once.
    """
    root = tk.Tk()
    SegyViewer(root, path)
    root.mainloop()
