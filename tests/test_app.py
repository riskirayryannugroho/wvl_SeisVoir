"""The window, driven through its own functions. Skipped when there is no display."""

import tkinter as tk

import pytest
from conftest import write_gather

from wvl_SeisVoir.app import SegyViewer


@pytest.fixture
def viewer(tmp_path):
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        pytest.skip(f"no display: {exc}")
    for i in (1, 2):
        write_gather(tmp_path / f"shot_{i}.sgy")
    v = SegyViewer(root, tmp_path)
    root.update()
    yield v
    root.destroy()


def test_opens_folder_and_steps(viewer):
    assert [p.name for p in viewer.files] == ["shot_1.sgy", "shot_2.sgy"]
    viewer.zoom_box((5, 20), (200, 600))
    viewer.step_file(1)
    assert viewer.gather.path.name == "shot_2.sgy"
    assert viewer.ax.get_xlim() == pytest.approx((5, 20))     # the zoom is kept


@pytest.mark.parametrize("mode", ["Wiggle", "Colour", "Wiggle + colour"])
def test_display_modes(viewer, mode):
    viewer.mode.set(mode)
    viewer.bp_on.set(True)
    viewer.agc_on.set(True)
    viewer.refresh()
    viewer.root.update()
    assert "Bandpass 5-50 hz" in viewer.status.get()


def test_bad_number_is_reported(viewer):
    viewer.bp_on.set(True)
    viewer.bp_lo.set("abc")
    viewer.refresh()
    assert "not a number" in viewer.status.get()


def test_boxes_and_header_windows(viewer):
    viewer.box_spectrum((1, 20), (0, 800))
    viewer.box_spectrum((21, 40), (0, 800))
    viewer.box_fk((1, 48), (0, 1500))
    viewer.show_spectrum()
    viewer.show_trace_headers()
    viewer.show_file_headers()
    viewer.root.update()
    first, second = viewer.spectrum_windows()
    second.overlay_onto(first)
    assert len(first.curves) == 2
    assert len(viewer.open_fk_windows()) == 1


def test_saves(viewer, tmp_path):
    out = tmp_path / "results"
    assert viewer.save_figure(out / "a.png").stat().st_size > 0
    assert viewer.save_segy(out / "a.sgy").is_file()
    assert viewer.show_trace_headers().save(out / "a.csv").is_file()
    assert viewer.save_segy(viewer.gather.path) is None       # never the input
    assert "overwrite" in viewer.status.get()


def test_unwritable_place_is_reported(viewer, tmp_path):
    (tmp_path / "file").touch()
    assert viewer.save_figure(tmp_path / "file" / "a.png") is None


def test_save_buttons_fit_the_default_window(viewer):
    def buttons(widget):
        for child in widget.winfo_children():
            if child.winfo_class() == "TButton" and str(child.cget("text")).startswith("Save"):
                yield child
            yield from buttons(child)

    viewer.root.update()
    bottom = viewer.root.winfo_rooty() + viewer.root.winfo_height()
    found = list(buttons(viewer.root))
    assert len(found) == 2
    assert all(b.winfo_rooty() + b.winfo_height() <= bottom for b in found)
