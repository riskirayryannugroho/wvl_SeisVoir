"""The SEG-Y viewer's data side, without any window: load a gather with its headers, run the
display chain (polarity, bandpass, AGC, normalisation, gain), measure a spectrum (of the view
or of a box drawn on the gather, with the overlay normalisations), measure the FK spectrum of a
box (traces put on a regular grid along the receivers), order the traces by a header and save
the processed gather. :mod:`wvl_SeisVoir.app` draws it.
"""

from __future__ import annotations

import re
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from obspy import Stream, read
from obspy.io.segy.header import TRACE_HEADER_FORMAT
from scipy.ndimage import gaussian_filter
from scipy.signal.windows import tukey

from wvl_SeisVoir._helpers import agc, bandpass_rows, insert_line, prepare_output

__all__ = [
    "FK_SPACINGS",
    "HEADER_BYTES",
    "HEADER_MNEMONICS",
    "NORMALIZATIONS",
    "SPECTRUM_NORMALIZATIONS",
    "FKBox",
    "FKResult",
    "Gather",
    "SpectrumCurve",
    "ViewSettings",
    "alias_branches",
    "amplitude_spectrum",
    "balance_traces",
    "box_positions",
    "box_samples",
    "filter_gather",
    "fk_spectrum",
    "grid_traces",
    "header_label",
    "header_mnemonic",
    "list_segy",
    "load_gather",
    "measure_box_fk",
    "measure_box_spectrum",
    "normalize_spectra",
    "process",
    "processing_text",
    "receiver_distance",
    "save_processed_segy",
    "scale_gather",
    "smooth_fk",
    "trace_order",
    "varying_headers",
]

NORMALIZATIONS = ("trace", "global", "none")
SPECTRUM_NORMALIZATIONS = ("each", "common", "none")
FK_SPACINGS = ("xy", "constant", "trace")
_MAX_NODES = 20000           # an FK grid longer than this means a wrong coordinate scalar
_BREAK_FACTOR = 5.0          # a step above this many spacings: a receiver-line break
_FK_DATA = ("processed", "input")
_SPECTRUM_SCALINGS = ("raw", "amplitude")
_SKIP_FIELDS = ("endian", "unpacked_header", "unassigned")
_SEGY_SUFFIXES = (".sgy", ".segy")

# Short trace-header names (ProMAX / SeisSpace style where one exists), by obspy field name.
HEADER_MNEMONICS = {
    "trace_sequence_number_within_line": "TRACENO",
    "trace_sequence_number_within_segy_file": "SEQ_FILE",
    "original_field_record_number": "FFID",
    "trace_number_within_the_original_field_record": "CHAN",
    "energy_source_point_number": "SOURCE",
    "ensemble_number": "CDP",
    "trace_number_within_the_ensemble": "SEQNO",
    "trace_identification_code": "TRC_TYPE",
    "number_of_vertically_summed_traces_yielding_this_trace": "VSTACK",
    "number_of_horizontally_stacked_traces_yielding_this_trace": "HSTACK",
    "data_use": "DATA_USE",
    "distance_from_center_of_the_source_point_to_the_center_of_the_receiver_group": "OFFSET",
    "receiver_group_elevation": "REC_ELEV",
    "surface_elevation_at_source": "SOU_ELEV",
    "source_depth_below_surface": "SOU_DEPTH",
    "datum_elevation_at_receiver_group": "REC_DATUM",
    "datum_elevation_at_source": "SOU_DATUM",
    "water_depth_at_source": "SOU_H2OD",
    "water_depth_at_group": "REC_H2OD",
    "scalar_to_be_applied_to_all_elevations_and_depths": "ELEV_SCAL",
    "scalar_to_be_applied_to_all_coordinates": "COORD_SCAL",
    "source_coordinate_x": "SOU_X",
    "source_coordinate_y": "SOU_Y",
    "group_coordinate_x": "REC_X",
    "group_coordinate_y": "REC_Y",
    "coordinate_units": "COORD_UNIT",
    "weathering_velocity": "WEATH_VEL",
    "subweathering_velocity": "SUBW_VEL",
    "uphole_time_at_source_in_ms": "UPHOLE_S",
    "uphole_time_at_group_in_ms": "UPHOLE_R",
    "source_static_correction_in_ms": "SOU_STAT",
    "group_static_correction_in_ms": "REC_STAT",
    "total_static_applied_in_ms": "TOT_STAT",
    "lag_time_A": "LAG_A",
    "lag_time_B": "LAG_B",
    "delay_recording_time": "DELAY",
    "mute_time_start_time_in_ms": "MUTE_STRT",
    "mute_time_end_time_in_ms": "MUTE_END",
    "number_of_samples_in_this_trace": "NUMSMP",
    "sample_interval_in_ms_for_this_trace": "SAMP_INT",
    "gain_type_of_field_instruments": "GAIN_TYPE",
    "instrument_gain_constant": "GAIN_CONST",
    "instrument_early_or_initial_gain": "GAIN_INIT",
    "correlated": "CORREL",
    "sweep_frequency_at_start": "SWP_F_STRT",
    "sweep_frequency_at_end": "SWP_F_END",
    "sweep_length_in_ms": "SWP_LEN",
    "sweep_type": "SWP_TYPE",
    "sweep_trace_taper_length_at_start_in_ms": "SWP_TAP_S",
    "sweep_trace_taper_length_at_end_in_ms": "SWP_TAP_E",
    "taper_type": "TAPER_TYPE",
    "alias_filter_frequency": "ALIAS_F",
    "alias_filter_slope": "ALIAS_SLP",
    "notch_filter_frequency": "NOTCH_F",
    "notch_filter_slope": "NOTCH_SLP",
    "low_cut_frequency": "LOCUT_F",
    "high_cut_frequency": "HICUT_F",
    "low_cut_slope": "LOCUT_SLP",
    "high_cut_slope": "HICUT_SLP",
    "year_data_recorded": "YEAR",
    "day_of_year": "DAY",
    "hour_of_day": "HOUR",
    "minute_of_hour": "MINUTE",
    "second_of_minute": "SECOND",
    "time_basis_code": "TIME_BASIS",
    "trace_weighting_factor": "TRC_WEIGHT",
    "geophone_group_number_of_roll_switch_position_one": "GRP_ROLL1",
    "geophone_group_number_of_trace_number_one": "GRP_FIRST",
    "geophone_group_number_of_last_trace": "GRP_LAST",
    "gap_size": "GAP_SIZE",
    "over_travel_associated_with_taper": "OVERTRAVEL",
    "x_coordinate_of_ensemble_position_of_this_trace": "CDP_X",
    "y_coordinate_of_ensemble_position_of_this_trace": "CDP_Y",
    "for_3d_poststack_data_this_field_is_for_in_line_number": "ILINE_NO",
    "for_3d_poststack_data_this_field_is_for_cross_line_number": "XLINE_NO",
    "shotpoint_number": "SP_NUM",
    "scalar_to_be_applied_to_the_shotpoint_number": "SP_SCAL",
    "trace_value_measurement_unit": "TRC_UNIT",
    "transduction_constant_mantissa": "TRANSD_MAN",
    "transduction_constant_exponent": "TRANSD_EXP",
    "transduction_units": "TRANSD_UNT",
    "device_trace_identifier": "DEVICE_ID",
    "scalar_to_be_applied_to_times": "TIME_SCAL",
    "source_type_orientation": "SOU_ORIENT",
    "source_energy_direction_mantissa": "SOU_DIR_M",
    "source_energy_direction_exponent": "SOU_DIR_E",
    "source_measurement_mantissa": "SOU_MEAS_M",
    "source_measurement_exponent": "SOU_MEAS_E",
    "source_measurement_unit": "SOU_MEAS_U",
}


def _byte_ranges() -> dict[str, str]:
    """``field -> "first-last"`` (1-based trace-header bytes), from obspy's header layout."""
    ranges, first = {}, 1
    for length, name, *_ in TRACE_HEADER_FORMAT:
        ranges[name] = f"{first}-{first + length - 1}"
        first += length
    return ranges


HEADER_BYTES = _byte_ranges()


def header_mnemonic(field: str) -> str:
    """Short name of a trace-header field, e.g. ``'CHAN'``, ``'OFFSET'``, ``'SOU_ELEV'``.

    Args:
        field: obspy trace-header field name.

    Returns:
        The mnemonic; an unknown field gives its own name in capitals.
    """
    return HEADER_MNEMONICS.get(field, field.upper())


def header_label(field: str) -> str:
    """Mnemonic, bytes and full name, for selection lists.

    Args:
        field: obspy trace-header field name.

    Returns:
        e.g. ``'CHAN (13-16)  trace_number_within_the_original_field_record'``.
    """
    where = HEADER_BYTES.get(field)
    return f"{header_mnemonic(field)} ({where})  {field}" if where else header_mnemonic(field)


@dataclass
class Gather:
    """One SEG-Y file in memory.

    Attributes:
        path: The file.
        data: Samples, ``(n_traces, npts)``, float32, in file order.
        dt_s: Sample interval, s.
        t0_ms: Time of the first sample, ms (delay recording time, bytes 109-110).
        headers: One row per trace (file order), one column per trace-header field.
        textual: The textual file header, 40 lines of at most 80 characters.
        binary: The binary file header, field -> value.
        stream: The obspy Stream as read (kept for saving with every header).
    """

    path: Path
    data: np.ndarray
    dt_s: float
    t0_ms: float
    headers: pd.DataFrame
    textual: list[str]
    binary: dict
    stream: Stream

    @property
    def times_ms(self) -> np.ndarray:
        """Time of every sample, ms."""
        return self.t0_ms + 1000.0 * self.dt_s * np.arange(self.data.shape[1])


@dataclass
class ViewSettings:
    """Display processing of a gather.

    Attributes:
        polarity: +1, or −1 to invert.
        bandpass: ``(fmin, fmax)`` Hz, zero-phase; None = off.
        agc_ms: AGC window, ms; None = off.
        agc_power: AGC strength, 0 < power <= 1 (1 = full).
        normalize: ``'trace'`` (each trace by its own peak), ``'global'`` (all by the
            ``global_percentile`` of abs(x)) or ``'none'`` (all by the gather's maximum).
        global_percentile: Percentile for ``'global'``, in (0, 100].
        gain_db: Gain applied last, dB (+6 doubles the amplitude).
    """

    polarity: int = 1
    bandpass: tuple[float, float] | None = None
    agc_ms: float | None = None
    agc_power: float = 1.0
    normalize: str = "trace"
    global_percentile: float = 99.0
    gain_db: float = 0.0


def list_segy(folder: str | Path, *, max_depth: int = 0) -> list[Path]:
    """SEG-Y files of a folder (``.sgy`` / ``.segy``, any case), in natural order.

    Args:
        folder: The folder.
        max_depth: Levels of sub-folders searched as well (0 = the folder itself only).

    Returns:
        The files; numbers in the names sort as numbers (``…2.sgy`` before ``…10.sgy``).
        Sub-folders' files follow the folder's own, folder by folder.
    """
    def key(path: Path):
        return [int(part) if part.isdigit() else part.lower()
                for part in re.split(r"(\d+)", path.name)]

    folder = Path(folder)
    try:
        entries = list(folder.iterdir())
    except OSError:
        return []
    files = sorted((p for p in entries if p.is_file() and p.suffix.lower() in _SEGY_SUFFIXES),
                   key=key)
    if max_depth > 0:
        for sub in sorted((p for p in entries if p.is_dir()), key=key):
            files += list_segy(sub, max_depth=max_depth - 1)
    return files


def load_gather(path: str | Path) -> Gather:
    """Read one SEG-Y file with its trace, textual and binary headers.

    Args:
        path: The file.

    Returns:
        The :class:`Gather`. Traces of unequal length are cut to the shortest.

    Raises:
        ValueError: If the file holds no trace.
    """
    path = Path(path)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        st = read(str(path), format="SEGY", unpack_trace_headers=True)
    if len(st) == 0:
        raise ValueError(f"{path.name} holds no trace")
    npts = min(tr.stats.npts for tr in st)
    data = np.array([tr.data[:npts] for tr in st], dtype=np.float32)
    rows = [{k: v for k, v in dict(tr.stats.segy.trace_header).items()
             if k not in _SKIP_FIELDS} for tr in st]
    headers = pd.DataFrame(rows)
    text = st.stats.textual_file_header.decode("ascii", errors="replace")
    textual = [text[i: i + 80].rstrip() for i in range(0, min(len(text), 3200), 80)]
    binary = {k: v for k, v in dict(st.stats.binary_file_header).items()
              if not isinstance(v, bytes) and k != "endian"}
    return Gather(path=path, data=data, dt_s=float(st[0].stats.delta),
                  t0_ms=float(headers["delay_recording_time"].iloc[0]), headers=headers,
                  textual=textual, binary=binary, stream=st)


def filter_gather(gather: Gather, settings: ViewSettings) -> np.ndarray:
    """First half of the display chain: polarity, bandpass, AGC (the slow part).

    Args:
        gather: The gather; it is not changed.
        settings: What to apply.

    Returns:
        ``(n_traces, npts)`` float64, in file order.

    Raises:
        ValueError: On a bandpass outside 0 < fmin < fmax < Nyquist, or a bad AGC window or
            power.
    """
    data = np.asarray(gather.data, dtype=np.float64)
    if settings.polarity < 0:
        data = -data
    if settings.bandpass is not None:
        data = bandpass_rows(data, 1.0 / gather.dt_s, settings.bandpass)
    if settings.agc_ms is not None:
        data = agc(data, settings.agc_ms, 1000.0 * gather.dt_s, power=settings.agc_power)
    return data


def scale_gather(data: np.ndarray, settings: ViewSettings, *, normalize: bool = True) -> np.ndarray:
    """Second half of the display chain: normalisation, then gain.

    Args:
        data: Output of :func:`filter_gather`.
        settings: What to apply.
        normalize: False leaves the normalisation out (gain still applies).

    Returns:
        A new array, same shape.

    Raises:
        ValueError: On an unknown ``normalize`` or a percentile outside (0, 100].
    """
    if settings.normalize not in NORMALIZATIONS:
        raise ValueError(f"normalize={settings.normalize!r}: use one of {NORMALIZATIONS}")
    if not 0 < settings.global_percentile <= 100:
        raise ValueError(f"percentile={settings.global_percentile}: need 0 < p <= 100")
    if normalize:
        if settings.normalize == "trace":
            peak = np.abs(data).max(axis=1, keepdims=True)
            data = np.divide(data, peak, out=np.zeros_like(data), where=peak > 0)
        else:
            mag = np.abs(data)
            scale = (float(mag.max()) if settings.normalize == "none"
                     else float(np.percentile(mag, settings.global_percentile)))
            data = data / scale if scale > 0 else np.zeros_like(data)
    return data * 10.0 ** (settings.gain_db / 20.0)


def process(gather: Gather, settings: ViewSettings, *, normalize: bool = True) -> np.ndarray:
    """Run the display chain: polarity, bandpass, AGC, normalisation, gain.

    Args:
        gather: The gather; it is not changed.
        settings: What to apply.
        normalize: False leaves the normalisation step out (for saving and spectra); the
            other steps, gain included, still run.

    Returns:
        ``(n_traces, npts)`` float64, in file order.

    Raises:
        ValueError: As :func:`filter_gather` and :func:`scale_gather`.
    """
    return scale_gather(filter_gather(gather, settings), settings, normalize=normalize)


def trace_order(gather: Gather, header: str | None) -> np.ndarray:
    """Trace indices sorted by a header (stable, so ties keep the file order).

    Args:
        gather: The gather.
        header: Trace-header field; None = file order.

    Returns:
        Index array into the file-order traces.

    Raises:
        ValueError: If the header is not a trace-header field.
    """
    if header is None:
        return np.arange(len(gather.headers))
    if header not in gather.headers:
        raise ValueError(f"{header!r} is not a trace-header field")
    return np.argsort(gather.headers[header].to_numpy(), kind="stable")


def varying_headers(gather: Gather) -> list[str]:
    """Trace-header fields that differ between traces, in header order.

    Args:
        gather: The gather.

    Returns:
        The field names (empty for a one-trace file).
    """
    return [c for c in gather.headers.columns if gather.headers[c].nunique() > 1]


def amplitude_spectrum(
    data: np.ndarray,
    dt_s: float,
    *,
    traces: np.ndarray | slice | None = None,
    samples: slice | None = None,
    scaling: str = "raw",
) -> tuple[np.ndarray, np.ndarray]:
    """Mean amplitude spectrum over some traces and a sample window (Hann taper).

    Args:
        data: ``(n_traces, npts)``.
        dt_s: Sample interval, s.
        traces: Traces to include (indices or a slice); None = all.
        samples: Sample window; None = the whole trace.
        scaling: ``'raw'`` = abs(FFT) as is (its level grows with the window length);
            ``'amplitude'`` = ``2·abs(FFT) / sum(taper)``, in data units, so a sine of
            amplitude A peaks at about A whatever the window length (broadband noise
            still falls as the window grows, as 1/sqrt(length)).

    Returns:
        ``(freqs_hz, amplitude)``; dead traces are left out of the mean.

    Raises:
        ValueError: If the selection holds fewer than 2 samples or no trace, or
            ``scaling`` is unknown.
    """
    if scaling not in _SPECTRUM_SCALINGS:
        raise ValueError(f"scaling={scaling!r}; expected one of {_SPECTRUM_SCALINGS}")
    part = np.asarray(data, dtype=np.float64)
    part = part if traces is None else part[traces]
    part = part if samples is None else part[:, samples]
    if part.ndim != 2 or part.shape[0] == 0 or part.shape[1] < 2:
        raise ValueError("the selection holds no trace or fewer than 2 samples")
    live = part.any(axis=1)
    if live.any():
        part = part[live]
    part = part - part.mean(axis=1, keepdims=True)
    taper = np.hanning(part.shape[1])
    spec = np.abs(np.fft.rfft(part * taper, axis=1)).mean(axis=0)
    if scaling == "amplitude" and taper.sum() > 0:
        spec = 2.0 * spec / taper.sum()
    return np.fft.rfftfreq(part.shape[1], dt_s), spec


@dataclass
class SpectrumCurve:
    """The spectrum of one box drawn on a gather: a snapshot, kept when the gather or the
    settings change afterwards.

    Attributes:
        number: Running number of the box in the session (``#1``, ``#2``, ...).
        path: The gather's file.
        freqs: Frequencies, Hz.
        input: Mean amplitude spectrum of the input samples (``'amplitude'`` scaling,
            data units).
        processed: The same after polarity, bandpass, AGC and gain (not the display
            normalisation).
        positions: First and last display position in the box (1-based, inclusive).
        n_traces: Traces measured.
        t_ms: Time of the first and the last sample in the box, ms.
        order_by: How the traces were ordered on screen (``'file order'`` or a header's
            short name), for the description.
        processing: The processing as one line (:func:`processing_text`).
    """

    number: int
    path: Path
    freqs: np.ndarray
    input: np.ndarray
    processed: np.ndarray
    positions: tuple[int, int]
    n_traces: int
    t_ms: tuple[float, float]
    order_by: str = "file order"
    processing: str = "NO PROCESSING"

    @property
    def label(self) -> str:
        """Short name for legends: ``'#3 cc_3.100100.1.sgy'``."""
        return f"#{self.number} {self.path.name}"

    def describe(self) -> str:
        """One line: which traces and times were measured, and the processing."""
        p0, p1 = self.positions
        where = f"trace {p0}" if p0 == p1 else f"traces {p0}-{p1}"
        return (f"{self.label}: {self.n_traces} trace(s), {where} ({self.order_by}), "
                f"{self.t_ms[0]:g} to {self.t_ms[1]:g} ms; {self.processing.lower()}")


def box_positions(x_range: tuple[float, float], n: int) -> tuple[int, int]:
    """Display positions inside a box drawn across the trace axis.

    Args:
        x_range: The box's two edges on the trace axis (trace k is drawn at x = k).
        n: Traces on display.

    Returns:
        First and last position (1-based, inclusive) whose trace lies inside the box; a
        box narrower than one trace spacing takes the nearest trace.
    """
    lo, hi = sorted(float(x) for x in x_range)
    p0, p1 = max(int(np.ceil(lo)), 1), min(int(np.floor(hi)), n)
    if p0 > p1:
        p0 = p1 = int(np.clip(round((lo + hi) / 2), 1, n))
    return p0, p1


def box_samples(times_ms: np.ndarray, t_range: tuple[float, float]) -> slice:
    """Samples inside a box drawn across the time axis.

    Args:
        times_ms: Time of every sample, ms (increasing).
        t_range: The box's two edges, ms, in any order.

    Returns:
        The slice of the samples from the first to the last one inside the box.
    """
    lo, hi = sorted(float(t) for t in t_range)
    return slice(int(np.searchsorted(times_ms, lo, side="left")),
                 int(np.searchsorted(times_ms, hi, side="right")))


def measure_box_spectrum(
    gather: Gather,
    processed: np.ndarray,
    order: np.ndarray,
    x_range: tuple[float, float],
    t_range: tuple[float, float],
    *,
    number: int,
    order_by: str = "file order",
    processing: str = "NO PROCESSING",
) -> SpectrumCurve:
    """Mean amplitude spectrum of the traces and samples inside a box on the display.

    Args:
        gather: The gather.
        processed: The gather after the display processing, without the normalisation
            (``process(..., normalize=False)``), in file order.
        order: File index of every display position (:func:`trace_order`).
        x_range: The box's edges on the trace axis (display positions, trace k at x = k).
        t_range: The box's edges on the time axis, ms.
        number: Running number given to the box.
        order_by: How the traces are ordered on screen, for the description.
        processing: The processing as one line, for the description.

    Returns:
        The :class:`SpectrumCurve` (input and processed, ``'amplitude'`` scaling).

    Raises:
        ValueError: If the box holds fewer than 2 samples.
    """
    p0, p1 = box_positions(x_range, len(order))
    traces = np.asarray(order)[p0 - 1: p1]
    times = gather.times_ms
    samples = box_samples(times, t_range)
    if samples.stop - samples.start < 2:
        raise ValueError("the box holds fewer than 2 samples; draw it taller")
    freqs, raw = amplitude_spectrum(gather.data, gather.dt_s, traces=traces, samples=samples,
                                    scaling="amplitude")
    _, done = amplitude_spectrum(processed, gather.dt_s, traces=traces, samples=samples,
                                 scaling="amplitude")
    return SpectrumCurve(
        number=number, path=gather.path, freqs=freqs, input=raw, processed=done,
        positions=(p0, p1), n_traces=len(traces),
        t_ms=(float(times[samples.start]), float(times[samples.stop - 1])),
        order_by=order_by, processing=processing)


def normalize_spectra(values: list[np.ndarray], mode: str) -> list[np.ndarray]:
    """Scale overlaid spectra for comparison.

    Args:
        values: One amplitude array per curve.
        mode: ``'each'`` = every curve by its own maximum (compares shapes: every peak is
            1); ``'common'`` = every curve by the largest maximum of them all (keeps the
            level differences; the loudest peak is 1); ``'none'`` = as measured.

    Returns:
        The scaled arrays (float64), in the same order. A curve that is all zero stays zero.

    Raises:
        ValueError: If ``mode`` is unknown.
    """
    if mode not in SPECTRUM_NORMALIZATIONS:
        raise ValueError(f"mode={mode!r}; expected one of {SPECTRUM_NORMALIZATIONS}")
    values = [np.asarray(v, dtype=np.float64) for v in values]
    if mode == "none" or not values:
        return values
    if mode == "each":
        return [v / v.max() if v.size and v.max() > 0 else v for v in values]
    top = max((float(v.max()) for v in values if v.size), default=0.0)
    return [v / top if top > 0 else v for v in values]


def receiver_distance(gather: Gather, traces: np.ndarray) -> np.ndarray | None:
    """Distance along the receivers, in the order given, from the receiver X/Y headers.

    Args:
        gather: The gather.
        traces: File indices of the traces, in display order.

    Returns:
        Metres from the first trace: the running sum of the straight steps between
        consecutive receivers (bytes 81-88, coordinate scalar bytes 71-72: negative =
        divide, positive = multiply, 0 = 1). None when a receiver has X = Y = 0 (unknown)
        or all receivers sit at one point.
    """
    h = gather.headers
    names = ("group_coordinate_x", "group_coordinate_y",
             "scalar_to_be_applied_to_all_coordinates")
    if any(name not in h for name in names):
        return None
    idx = np.asarray(traces, dtype=int)
    x = h[names[0]].to_numpy(dtype=np.float64)[idx]
    y = h[names[1]].to_numpy(dtype=np.float64)[idx]
    s = h[names[2]].to_numpy(dtype=np.float64)[idx]
    factor = np.where(s < 0, 1.0 / np.where(s < 0, -s, 1.0), np.where(s > 0, s, 1.0))
    x, y = x * factor, y * factor
    if np.any((x == 0) & (y == 0)):
        return None
    step = np.hypot(np.diff(x), np.diff(y))
    if not np.any(step > 0):
        return None
    return np.concatenate([[0.0], np.cumsum(step)])


def grid_traces(data: np.ndarray, distance: np.ndarray,
                dx: float) -> tuple[np.ndarray, np.ndarray]:
    """Put traces on a regular grid by their distance (nearest node).

    Args:
        data: ``(n_traces, npts)``.
        distance: Distance of every trace, m (any origin).
        dx: Grid spacing, m.

    Returns:
        ``(gridded, filled)``: ``(n_nodes, npts)`` with the traces of a node averaged and
        empty nodes zero, and a boolean per node (True = holds at least one trace).

    Raises:
        ValueError: If ``dx`` is not positive, the lengths differ, or the grid would have
            more than 20 000 nodes (a wrong coordinate scalar or spacing).
    """
    data = np.asarray(data, dtype=np.float64)
    d = np.asarray(distance, dtype=np.float64)
    if not (np.isfinite(dx) and dx > 0):
        raise ValueError(f"spacing {dx!r}: need a positive number of metres")
    if data.ndim != 2 or len(d) != data.shape[0]:
        raise ValueError("need one distance per trace")
    node = np.rint((d - d.min()) / dx).astype(int)
    n = int(node.max()) + 1
    if n > _MAX_NODES:
        raise ValueError(f"{n} grid nodes at {dx:g} m: check the spacing or the coordinates")
    out = np.zeros((n, data.shape[1]))
    count = np.zeros(n)
    np.add.at(out, node, data)
    np.add.at(count, node, 1.0)
    filled = count > 0
    out[filled] /= count[filled, None]
    return out, filled


def fk_spectrum(data: np.ndarray, dt_s: float, dx: float, *, taper: float = 0.1,
                pad: int = 1) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """FK amplitude spectrum of regularly spaced traces.

    Each trace is demeaned, a Tukey taper is applied along time and along the traces, both
    axes are zero-padded ``pad`` times, then FFT over time (positive frequencies) and over
    the traces.

    Sign convention: a plane wave that arrives later at larger trace positions (time =
    position / v, v > 0) peaks at ``f = v·k`` with **k > 0**; one that arrives earlier at
    larger positions has k < 0.

    Args:
        data: ``(n_traces, npts)``, traces in position order, ``dx`` apart.
        dt_s: Sample interval, s.
        dx: Trace spacing (m, or 1 for cycles per trace).
        taper: Tukey fraction, 0 (none) to 1 (Hann), on both axes.
        pad: Zero-padding factor, an integer >= 1.

    Returns:
        ``(freqs, k, amp)``: frequencies (Hz, increasing from 0), wavenumbers (cycles per
        unit of ``dx``, increasing, from about -1/(2·dx) to +1/(2·dx)) and ``|F|`` with shape
        ``(len(freqs), len(k))``.

    Raises:
        ValueError: On fewer than 2 traces or samples, a taper outside [0, 1], ``pad`` < 1
            or a non-positive ``dx`` / ``dt_s``.
    """
    data = np.asarray(data, dtype=np.float64)
    if data.ndim != 2 or data.shape[0] < 2 or data.shape[1] < 2:
        raise ValueError("need at least 2 traces and 2 samples")
    if not 0 <= taper <= 1:
        raise ValueError(f"taper={taper}: need 0 <= taper <= 1")
    if int(pad) != pad or pad < 1:
        raise ValueError(f"pad={pad}: need an integer >= 1")
    if not (dx > 0 and dt_s > 0):
        raise ValueError("dx and dt_s must be positive")
    nx, nt = data.shape
    part = data - data.mean(axis=1, keepdims=True)
    part = part * tukey(nt, taper)[None, :] * tukey(nx, taper)[:, None]
    n_t, n_x = int(pad) * nt, int(pad) * nx
    spec = np.fft.fft(np.fft.rfft(part, n=n_t, axis=1), n=n_x, axis=0)
    k = -np.fft.fftfreq(n_x, dx)                 # numpy's e^{-i2πkx} would flip the dip sign
    order = np.argsort(k, kind="stable")
    return np.fft.rfftfreq(n_t, dt_s), k[order], np.abs(spec[order]).T


def alias_branches(v: float, dx: float, f_max: float,
                   n_wraps: int = 3) -> list[tuple[int, np.ndarray, np.ndarray]]:
    """Where the line ``f = v·k`` falls inside the principal band ``|k| <= 1/(2·dx)``.

    Above ``f = |v|/(2·dx)`` the line leaves the band and comes back shifted by a multiple of
    ``1/dx`` (spatial aliasing).

    Args:
        v: Apparent velocity (m/s, or traces/s with ``dx = 1``); its sign sets the dip.
        dx: Trace spacing.
        f_max: Highest frequency drawn, Hz.
        n_wraps: Shifts tried on each side.

    Returns:
        ``[(n, k, f), ...]``: one straight segment per shift ``n`` (0 = the true line, others
        aliased), each as two-point arrays of wavenumber and frequency, low frequency first.

    Raises:
        ValueError: If ``v`` is 0 or ``dx`` / ``f_max`` is not positive.
    """
    if v == 0 or not (dx > 0 and f_max > 0):
        raise ValueError("need v != 0, dx > 0 and f_max > 0")
    k_n = 0.5 / dx
    out = []
    for n in range(-n_wraps, n_wraps + 1):
        # the true k = f/v lies in [(2n-1)·k_N, (2n+1)·k_N] while this branch is in the band
        f_a, f_b = sorted((v * (2 * n - 1) * k_n, v * (2 * n + 1) * k_n))
        f_lo, f_hi = max(f_a, 0.0), min(f_b, f_max)
        if f_hi <= f_lo:
            continue
        f = np.array([f_lo, f_hi])
        out.append((n, f / v - 2 * n * k_n, f))
    return out


def balance_traces(data: np.ndarray) -> np.ndarray:
    """Each trace divided by its own RMS (dead traces stay zero).

    Before an FK transform this keeps a few loud traces from dominating: one strong trace
    alone has a flat spectrum in k and paints horizontal bands over the image.

    Args:
        data: ``(n_traces, npts)``.

    Returns:
        A new float64 array of the same shape.
    """
    data = np.asarray(data, dtype=np.float64)
    rms = np.sqrt(np.mean(data ** 2, axis=1, keepdims=True))
    return np.divide(data, rms, out=np.zeros_like(data), where=rms > 0)


def smooth_fk(amp: np.ndarray, sigma_f: float, sigma_k: float) -> np.ndarray:
    """Smooth an FK amplitude spectrum with a Gaussian, in power.

    A single-window FK spectrum is speckled: every cell fluctuates by about its own size.
    Averaging neighbouring cells (in power) steadies the level at the cost of resolution.
    The wavenumber axis wraps around (the spectrum is periodic in k).

    Args:
        amp: ``|F|``, ``(n_freqs, n_k)``.
        sigma_f: Gaussian sigma along frequency, in bins (0 = none).
        sigma_k: Gaussian sigma along wavenumber, in bins (0 = none).

    Returns:
        The smoothed amplitude, same shape.

    Raises:
        ValueError: On a negative sigma.
    """
    if sigma_f < 0 or sigma_k < 0:
        raise ValueError("sigma must be >= 0")
    power = np.asarray(amp, dtype=np.float64) ** 2
    if sigma_f == 0 and sigma_k == 0:
        return np.sqrt(power)
    return np.sqrt(gaussian_filter(power, (sigma_f, sigma_k), mode=("nearest", "wrap")))


@dataclass
class FKResult:
    """One FK spectrum of an :class:`FKBox`.

    Attributes:
        freqs: Frequencies, Hz.
        k: Wavenumbers, cycles per m (``unit='m'``) or per trace (``unit='trace'``).
        amp: ``|F|``, ``(len(freqs), len(k))``.
        dx: Spacing used (m, or 1 trace).
        unit: ``'m'`` or ``'trace'``.
        spacing: What was used: ``'xy'``, ``'constant'`` or ``'trace'``.
        n_nodes: Traces in the transform (grid nodes for ``'xy'``).
        n_empty: Empty grid nodes (zero traces).
        warnings: Plain-language warnings (gaps, line breaks, missing coordinates).
    """

    freqs: np.ndarray
    k: np.ndarray
    amp: np.ndarray
    dx: float
    unit: str
    spacing: str
    n_nodes: int
    n_empty: int = 0
    warnings: list[str] = field(default_factory=list)

    @property
    def k_nyquist(self) -> float:
        """The spatial Nyquist wavenumber, ``1/(2·dx)``."""
        return 0.5 / self.dx

    def spacing_text(self) -> str:
        """The spacing as one line, e.g. ``'receiver X/Y grid, dx 26.7 m, 76 nodes (2 empty)'``."""
        if self.spacing == "trace":
            return f"per trace, {self.n_nodes} traces"
        if self.spacing == "constant":
            return f"constant dx {self.dx:g} m, {self.n_nodes} traces"
        return (f"receiver X/Y grid, dx {self.dx:.4g} m, {self.n_nodes} nodes"
                f" ({self.n_empty} empty)")


@dataclass
class FKBox:
    """A box drawn on the gather for an FK spectrum: a snapshot of its samples, kept when
    the gather or the settings change afterwards.

    Attributes:
        number: Running number of the box in the session (shared with spectrum boxes).
        path: The gather's file.
        positions: First and last display position in the box (1-based, inclusive).
        traces: File index of every trace in the box, in display order.
        t_ms: Time of the first and the last sample in the box, ms.
        dt_s: Sample interval, s.
        input: The input samples, ``(n_traces, n_samples)``.
        processed: The same after polarity, bandpass, AGC and gain (not the normalisation).
        distance: Distance along the receivers, m (:func:`receiver_distance`), or None.
        order_by: How the traces were ordered on screen, for the description.
        processing: The processing as one line (:func:`processing_text`).
    """

    number: int
    path: Path
    positions: tuple[int, int]
    traces: np.ndarray
    t_ms: tuple[float, float]
    dt_s: float
    input: np.ndarray
    processed: np.ndarray
    distance: np.ndarray | None
    order_by: str = "file order"
    processing: str = "NO PROCESSING"

    @property
    def n_traces(self) -> int:
        """Traces in the box."""
        return len(self.traces)

    @property
    def label(self) -> str:
        """Short name: ``'#3 FK cc_3.100100.1.sgy'``."""
        return f"#{self.number} FK {self.path.name}"

    @property
    def median_spacing(self) -> float | None:
        """Median distance between consecutive receivers (co-located ones left out), m."""
        if self.distance is None:
            return None
        step = np.diff(self.distance)
        step = step[step > 0]
        return float(np.median(step)) if step.size else None

    def describe(self) -> str:
        """One line: which traces and times were measured, and the processing."""
        p0, p1 = self.positions
        return (f"{self.label}: {self.n_traces} traces, positions {p0}-{p1} ({self.order_by}), "
                f"{self.t_ms[0]:g} to {self.t_ms[1]:g} ms; {self.processing.lower()}")

    def compute(self, spacing: str = "xy", dx: float | None = None, *, pad: int = 1,
                taper: float = 0.1, which: str = "processed",
                balance: bool = False) -> FKResult:
        """FK spectrum of the box.

        Args:
            spacing: ``'xy'`` = traces put on a regular grid by their distance along the
                receivers (nearest node; empty nodes are zero traces); ``'constant'`` = the
                traces as they are, ``dx`` apart; ``'trace'`` = cycles per trace.
            dx: Spacing, m: needed for ``'constant'``; for ``'xy'`` None = the median spacing.
            pad: Zero-padding factor (:func:`fk_spectrum`).
            taper: Tukey fraction (:func:`fk_spectrum`).
            which: ``'processed'`` or ``'input'``.
            balance: Divide each trace by its RMS over the box first
                (:func:`balance_traces`), so a few loud traces don't dominate.

        Returns:
            The :class:`FKResult`. ``'xy'`` without usable coordinates falls back to
            ``'trace'`` with a warning.

        Raises:
            ValueError: On an unknown ``spacing`` / ``which``, a missing or bad ``dx``, or
                the errors of :func:`grid_traces` / :func:`fk_spectrum`.
        """
        if spacing not in FK_SPACINGS:
            raise ValueError(f"spacing={spacing!r}; expected one of {FK_SPACINGS}")
        if which not in _FK_DATA:
            raise ValueError(f"which={which!r}; expected one of {_FK_DATA}")
        data = self.processed if which == "processed" else self.input
        if balance:
            data = balance_traces(data)
        notes: list[str] = []
        if spacing == "xy" and (self.distance is None or self.median_spacing is None):
            notes.append("No receiver coordinates in the headers: spacing is per trace.")
            spacing = "trace"
        if spacing == "trace":
            freqs, k, amp = fk_spectrum(data, self.dt_s, 1.0, taper=taper, pad=pad)
            return FKResult(freqs, k, amp, 1.0, "trace", "trace", len(data), 0, notes)
        if dx is None:
            if spacing == "constant":
                raise ValueError("constant spacing needs dx (m)")
            dx = self.median_spacing
        if not (np.isfinite(dx) and dx > 0):
            raise ValueError(f"dx={dx!r}: need a positive number of metres")
        if spacing == "constant":
            freqs, k, amp = fk_spectrum(data, self.dt_s, dx, taper=taper, pad=pad)
            return FKResult(freqs, k, amp, float(dx), "m", "constant", len(data), 0, notes)
        step = np.diff(self.distance)
        p0 = self.positions[0]
        for i in np.flatnonzero(step > _BREAK_FACTOR * dx):
            notes.append(f"The box crosses a jump of {step[i]:.0f} m between positions "
                         f"{p0 + i} and {p0 + i + 1} (a receiver-line break?): FK across it is "
                         "not meaningful; draw the box within one line.")
        grid, filled = grid_traces(data, self.distance, dx)
        n_empty = int((~filled).sum())
        if n_empty:
            gaps = step[step > 1.5 * dx]
            largest = f"; largest gap {gaps.max():.0f} m" if gaps.size else ""
            notes.append(f"{n_empty} empty grid node(s) filled with zero traces{largest}.")
        shared = self.n_traces - int(filled.sum())
        if shared:
            notes.append(f"{shared} trace(s) share a grid node with another (averaged).")
        freqs, k, amp = fk_spectrum(grid, self.dt_s, dx, taper=taper, pad=pad)
        return FKResult(freqs, k, amp, float(dx), "m", "xy", len(grid), n_empty, notes)


def measure_box_fk(
    gather: Gather,
    processed: np.ndarray,
    order: np.ndarray,
    x_range: tuple[float, float],
    t_range: tuple[float, float],
    *,
    number: int,
    order_by: str = "file order",
    processing: str = "NO PROCESSING",
) -> FKBox:
    """Snapshot of the traces and samples inside a box on the display, for an FK spectrum.

    Args:
        gather: The gather.
        processed: The gather after the display processing, without the normalisation
            (``process(..., normalize=False)``), in file order.
        order: File index of every display position (:func:`trace_order`).
        x_range: The box's edges on the trace axis (display positions, trace k at x = k).
        t_range: The box's edges on the time axis, ms.
        number: Running number given to the box.
        order_by: How the traces are ordered on screen, for the description.
        processing: The processing as one line, for the description.

    Returns:
        The :class:`FKBox`; call :meth:`FKBox.compute` for the spectrum.

    Raises:
        ValueError: If the box holds fewer than 3 traces or 4 samples.
    """
    p0, p1 = box_positions(x_range, len(order))
    traces = np.asarray(order)[p0 - 1: p1]
    if len(traces) < 3:
        raise ValueError("the box holds fewer than 3 traces; draw it wider")
    times = gather.times_ms
    samples = box_samples(times, t_range)
    if samples.stop - samples.start < 4:
        raise ValueError("the box holds fewer than 4 samples; draw it taller")
    return FKBox(
        number=number, path=gather.path, positions=(p0, p1), traces=traces,
        t_ms=(float(times[samples.start]), float(times[samples.stop - 1])), dt_s=gather.dt_s,
        input=np.asarray(gather.data, dtype=np.float64)[traces, samples].copy(),
        processed=np.asarray(processed, dtype=np.float64)[traces, samples].copy(),
        distance=receiver_distance(gather, traces), order_by=order_by, processing=processing)


def processing_text(settings: ViewSettings) -> str:
    """The processing steps as one line (figure titles and the textual header).

    Args:
        settings: The settings.

    Returns:
        e.g. ``"POLARITY INVERTED, BANDPASS 5-50 HZ, AGC 500 MS, GAIN +6 DB"``; ``"NO
        PROCESSING"`` when nothing is applied. Normalisation is not listed (display only).
    """
    parts = []
    if settings.polarity < 0:
        parts.append("POLARITY INVERTED")
    if settings.bandpass is not None:
        parts.append(f"BANDPASS {settings.bandpass[0]:g}-{settings.bandpass[1]:g} HZ")
    if settings.agc_ms is not None:
        power = "" if settings.agc_power == 1 else f" POWER {settings.agc_power:g}"
        parts.append(f"AGC {settings.agc_ms:g} MS{power}")
    if settings.gain_db:
        parts.append(f"GAIN {settings.gain_db:+g} DB")
    return ", ".join(parts) or "NO PROCESSING"


def save_processed_segy(gather: Gather, out: str | Path, settings: ViewSettings) -> Path:
    """Write the gather with polarity, bandpass, AGC and gain applied; headers kept.

    Normalisation is a display choice and is **not** written. One line naming the steps is
    added to the textual header.

    Args:
        gather: The gather.
        out: Output file; must not be the input. Its folder is created if needed.
        settings: The processing to apply.

    Returns:
        The path written.

    Raises:
        ValueError: If ``out`` is the input file.
    """
    out = Path(out)
    if out.resolve() == gather.path.resolve():
        raise ValueError(f"would overwrite the input {gather.path.name}")
    out = prepare_output(out)
    data = process(gather, settings, normalize=False)
    st = gather.stream.copy()
    for tr, row in zip(st, data):
        tr.data = row.astype(np.float32)
    st.stats = gather.stream.stats.copy()
    st.stats.textual_file_header = insert_line(
        gather.stream.stats.textual_file_header,
        f"WVL_SEISVOIR: {processing_text(settings)}"[:76])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        st.write(str(out), format="SEGY", data_encoding=5, byteorder=">",
                 textual_header_encoding="EBCDIC")
    return out
