"""wvl_SeisVoir: an interactive SEG-Y viewer.

:mod:`wvl_SeisVoir.model` is the data side (no window) and :mod:`wvl_SeisVoir.app` the
Tkinter + matplotlib window. Run: ``uv run wvl_SeisVoir [file-or-folder]``.
"""

from wvl_SeisVoir.model import (
    Gather,
    SpectrumCurve,
    ViewSettings,
    amplitude_spectrum,
    list_segy,
    load_gather,
    measure_box_fk,
    measure_box_spectrum,
    normalize_spectra,
    process,
    save_processed_segy,
    trace_order,
)

__all__ = [
    "Gather",
    "SpectrumCurve",
    "ViewSettings",
    "amplitude_spectrum",
    "list_segy",
    "load_gather",
    "measure_box_fk",
    "measure_box_spectrum",
    "normalize_spectra",
    "process",
    "save_processed_segy",
    "trace_order",
]
