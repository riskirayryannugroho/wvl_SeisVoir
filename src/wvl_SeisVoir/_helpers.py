"""Small signal, textual-header and output-path helpers used by the viewer."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
from obspy.signal.filter import bandpass as _obspy_bandpass
from obspy.signal.invsim import cosine_taper
from scipy.ndimage import uniform_filter1d

__all__ = ["agc", "bandpass_rows", "default_save_dir", "insert_line", "prepare_output",
           "textual_header"]


def default_save_dir() -> Path:
    """Folder the save dialogs start in: ``output/`` under the working folder when it exists,
    otherwise the working folder itself. Nothing is created."""
    out = Path.cwd() / "output"
    return out if out.is_dir() else Path.cwd()


def prepare_output(path: str | Path) -> Path:
    """``path`` as a :class:`~pathlib.Path`, with its folder created."""
    path = Path(path).expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def agc(data: np.ndarray, window_ms: float, dt_ms: float, power: float = 1.0) -> np.ndarray:
    """Divide every sample by the RMS of a centred window around it, raised to ``power``.

    Args:
        data: Samples, time along the last axis (one trace, or ``(n_traces, npts)``).
        window_ms: Window length, ms (e.g. 500); rounded to whole samples, at least one.
        dt_ms: Sample interval, ms.
        power: AGC strength, 0 < power <= 1. 1 = full AGC (every window brought to RMS 1);
            below 1 the gain is RMS^-power, so loud parts stay louder than quiet ones
            (an amplitude ratio r becomes r^(1 - power)): 0.5 = half-strength (milder).

    Returns:
        float64 array, same shape. The window is cut short at the trace ends (edge samples
        repeated); a dead trace stays zero (the RMS has a floor of 1e-6 of the trace's
        largest RMS).

    Raises:
        ValueError: If ``window_ms`` or ``dt_ms`` is not positive, or ``power`` is outside
            (0, 1].
    """
    if not window_ms > 0 or not dt_ms > 0:
        raise ValueError(f"agc: need window_ms > 0 and dt_ms > 0, got {window_ms}, {dt_ms}")
    if not 0 < power <= 1:
        raise ValueError(f"agc: need 0 < power <= 1, got {power}")
    data = np.asarray(data, dtype=np.float64)
    n = max(1, round(window_ms / dt_ms))
    # the running mean of x^2 can round to a tiny negative value on long near-zero stretches
    # (e.g. after denoising); its sqrt would be NaN and blank the whole trace through the floor
    power_mean = uniform_filter1d(data ** 2, size=n, axis=-1, mode="nearest")
    rms = np.sqrt(np.maximum(power_mean, 0.0))
    rms = np.maximum(rms, 1e-6 * rms.max(axis=-1, keepdims=True))
    gain = rms if power == 1 else rms ** power
    return np.divide(data, gain, out=np.zeros_like(data), where=rms > 0)


def bandpass_rows(img: np.ndarray, fs: float, band: tuple[float, float]) -> np.ndarray:
    """Zero-phase bandpass of every row, after a 5 % cosine taper (display only)."""
    fmin, fmax = (float(v) for v in band)
    if not 0 < fmin < fmax < fs / 2:
        raise ValueError(f"bandpass={band}: need 0 < fmin < fmax < Nyquist ({fs / 2:g} Hz)")
    taper = cosine_taper(img.shape[1], p=0.05)
    return np.array([_obspy_bandpass(row * taper, fmin, fmax, fs, corners=4, zerophase=True)
                     for row in img])


def textual_header(lines: Sequence[str]) -> bytes:
    """A 3200-byte SEG-Y textual header from up to 40 lines of text.

    Each line is prefixed ``C 1`` .. ``C40`` (replacing a ``C`` + 2-character number the
    line may already start with), upper-cased, kept with its leading spaces, and cut or
    padded to 80 characters (76 of text); lines 39 and 40 are forced to the rev1 ending
    (``SEG Y REV1``, ``END TEXTUAL HEADER``) when left empty.

    Args:
        lines: Up to 40 lines of plain ASCII.

    Returns:
        3200 ASCII bytes (written to file as EBCDIC).

    Raises:
        ValueError: If there are more than 40 lines or a line is not ASCII.
    """
    lines = list(lines)
    if len(lines) > 40:
        raise ValueError(f"{len(lines)} lines; a textual header holds 40")
    lines += [""] * (40 - len(lines))
    if not lines[38].strip():
        lines[38] = "SEG Y REV1"
    if not lines[39].strip():
        lines[39] = "END TEXTUAL HEADER"
    out = []
    for i, text in enumerate(lines, start=1):
        if not str(text).isascii():
            raise ValueError(f"line {i} is not plain ASCII: {text!r}")
        text = str(text).upper()
        body = text[4:] if text[:1] == "C" and text[1:3].strip().isdigit() else text
        out.append(f"C{i:2d} {body.rstrip()}"[:80].ljust(80))   # keep indentation
    return "".join(out).encode("ascii")


def insert_line(text: bytes, line: str) -> bytes:
    """Put ``line`` before the copied input header (or the first empty line), dropping the
    last free line (C38) so lines 39-40 stay the rev1 ending."""
    lines = [text[i: i + 80].decode("ascii", "replace").replace("\ufffd", "?")[4:].rstrip()
             for i in range(0, min(len(text), 3200), 80)]
    lines += [""] * (40 - len(lines))
    at = next((i for i, s in enumerate(lines[:38]) if s.upper().startswith("INPUT TEXTUAL")),
              next((i for i, s in enumerate(lines[:38]) if not s.strip()), 37))
    body = lines[:at] + [line] + lines[at:38]
    return textual_header(body[:38] + lines[38:40])
