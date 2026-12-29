# wvl_SeisVoir

An interactive desktop viewer for **SEG-Y** seismic gathers. Open a file or a whole folder, change the display and the filters without writing code, and measure frequency and FK spectra by drawing a box on the data.

Built with Tkinter + matplotlib, reads SEG-Y through [ObsPy](https://docs.obspy.org/), and is managed with [uv](https://docs.astral.sh/uv/).

![The viewer window with a synthetic shot gather](docs/screenshots/01_viewer.png)

*All screenshots show synthetic data.*

## Quick start

You need [uv](https://docs.astral.sh/uv/getting-started/installation/) and Git. uv downloads the right Python (with Tkinter) and every dependency for you.

```bash
git clone https://github.com/riskirayryannugroho/wvl_SeisVoir.git
cd wvl_SeisVoir
uv sync
uv run wvl_SeisVoir
```

| Command | What it opens |
|---|---|
| `uv run wvl_SeisVoir` | An empty window; use **Open file** or **Open folder** |
| `uv run wvl_SeisVoir path/to/shot.sgy` | One file, with the rest of its folder in the list |
| `uv run wvl_SeisVoir path/to/folder` | All SEG-Y files in the folder |

To have the `wvl_SeisVoir` command available everywhere, run this in the repo folder:

```bash
uv tool install --managed-python .
```

## Features

**Display**
- Wiggle, colour, or both, in blue-white-red or grey
- Normalisation per trace, by a global percentile, or by the gather maximum; gain from −40 to +40 dB
- Sort traces by any trace header, plot a header above the gather, and show up to two headers along the top axis
- The zoom is kept when you move to another file, so you can compare the same window across shots

**Processing**
- Zero-phase Butterworth bandpass, AGC (window and strength), and polarity reversal
- Always applied in this order: polarity → bandpass → AGC → normalisation → gain

**Spectra**
- **Frequency spectrum** of the current view, processed against input
- **Spectrum box**: draw a box to get its mean amplitude spectrum in a new window. Drag one spectrum window onto another to overlay them, including boxes from different files
- **FK box**: draw a box to get its FK spectrum, with the traces placed by receiver X/Y, a constant spacing, or per trace. An optional guide shows where velocities you type in will alias

**Headers and saving**
- Trace-header table with CSV export, and the textual and binary file headers
- Save the view as PNG or PDF, or save the processed gather as a new SEG-Y

| Overlaid spectra of two boxes | FK spectrum of a box |
|---|---|
| ![Two overlaid spectra](docs/screenshots/02_spectrum.png) | ![FK spectrum with aliasing guide](docs/screenshots/03_fk.png) |

## Mouse and keyboard

| Action | Result |
|---|---|
| Left-drag on the gather | Zoom to the box (default), or measure a spectrum / FK box when that mode is selected |
| `Esc` | Back to zoom mode |
| Wheel over the gather | Zoom both axes |
| Wheel above or below / left of the gather | Zoom traces only / time only |
| Middle-drag | Move the view |
| `Page Up` / `Page Down` | Previous / next file |
| **Full** button | Show the whole gather |

## Good to know

- **Your input is never overwritten by the SEG-Y export.** Saving onto the open file is refused.
- **Saved SEG-Y** contains polarity, bandpass, AGC and gain, but **not** the normalisation, which is display only. Samples are written as big-endian IEEE float (format 5). Trace headers are kept, and one line naming the processing is inserted in the textual header; this drops textual line 38.
- **AGC and gain change true amplitudes.** Keep the original file for amplitude work.
- **Whole files are loaded into memory.** The viewer is meant for shot gathers and stacks, not multi-gigabyte volumes.
- **Time axis:** the first sample is placed at the delay recording time (trace-header bytes 109–110).
- **Folders:** if a folder has no `.sgy` / `.segy` file, its sub-folders are searched three levels down.
- **FK with receiver X/Y** needs receiver coordinates (bytes 81–88). Without them it falls back to per-trace spacing and says so. Draw the box within one receiver line.

## Use it from Python

The data functions work without opening a window:

```python
from wvl_SeisVoir import ViewSettings, load_gather, process, save_processed_segy

gather = load_gather("shot_1.sgy")
settings = ViewSettings(bandpass=(5, 50), agc_ms=500)

data = process(gather, settings)                 # (n_traces, n_samples)
print(gather.headers.head())                     # trace headers as a pandas table
save_processed_segy(gather, "output/shot_1_filtered.sgy", settings)
```

## Development

```text
src/wvl_SeisVoir/
├── cli.py        command line
├── app.py        the window (Tkinter + matplotlib)
├── model.py      loading, processing, spectra, saving; no window
└── _helpers.py   AGC, bandpass and textual-header helpers
tests/            tests on synthetic SEG-Y; no field data needed
```

```bash
uv run pytest         # window tests are skipped when there is no display
uv run ruff check     # lint
uv add <package>      # add a dependency (updates pyproject.toml and uv.lock)
uv build              # build a wheel into dist/
```

On a Linux machine without a display, `xvfb-run -a uv run pytest` runs the window tests too.

SEG-Y files and `output/` are in `.gitignore`, so field data is not committed by accident.

## Troubleshooting

| Problem | Fix |
|---|---|
| `This Python has no Tkinter` | Run `uv sync --managed-python`, or install `python3-tk` for a system Python |
| `no display name` on Linux | Run it on a desktop session, or connect with `ssh -X` |
| `wvl_SeisVoir: command not found` | Put `uv run` in front, or install it with `uv tool install` as above |

## Origin

The viewer was first written as `seismic.viewer` in the `takigami-PASS` project and moved here so that it can be used on any SEG-Y data.
