import numpy as np
import pytest
from conftest import DT, DX, N_TRACES, NPTS, write_gather

from wvl_SeisVoir import (
    ViewSettings,
    amplitude_spectrum,
    list_segy,
    load_gather,
    measure_box_fk,
    process,
    save_processed_segy,
    trace_order,
)

OFFSET = "distance_from_center_of_the_source_point_to_the_center_of_the_receiver_group"


def test_load(sgy):
    g = load_gather(sgy)
    assert g.data.shape == (N_TRACES, NPTS)
    assert g.dt_s == pytest.approx(DT)
    assert g.times_ms[0] == -100
    assert "SYNTHETIC SHOT" in g.textual[0]


def test_list_natural_order_and_depth(tmp_path):
    for name in ("s10.sgy", "s2.SGY", "s1.segy", "notes.txt"):
        (tmp_path / name).touch()
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "a.sgy").touch()
    assert [p.name for p in list_segy(tmp_path)] == ["s1.segy", "s2.SGY", "s10.sgy"]
    assert len(list_segy(tmp_path, max_depth=1)) == 4


def test_processing(sgy):
    g = load_gather(sgy)
    before = g.data.copy()
    np.testing.assert_allclose(
        process(g, ViewSettings(polarity=-1, gain_db=20), normalize=False), -10 * before,
        rtol=1e-6)
    assert np.abs(process(g, ViewSettings())).max(axis=1) == pytest.approx(1)
    agc = process(g, ViewSettings(agc_ms=200), normalize=False)
    assert np.isfinite(agc).all()
    np.testing.assert_array_equal(g.data, before)


def test_bandpass_removes_out_of_band(sgy):
    g = load_gather(sgy)
    done = process(g, ViewSettings(bandpass=(20, 40)), normalize=False)
    freqs, raw = amplitude_spectrum(g.data, g.dt_s)
    _, out = amplitude_spectrum(done, g.dt_s)
    at = np.searchsorted(freqs, [30, 100])
    assert out[at[0]] > 0.8 * raw[at[0]]
    assert out[at[1]] < 0.05 * raw[at[1]]


@pytest.mark.parametrize("band", [(0, 40), (50, 20), (10, 400)])
def test_bad_bandpass(sgy, band):
    with pytest.raises(ValueError, match="bandpass"):
        process(load_gather(sgy), ViewSettings(bandpass=band))


def test_sort_by_header(sgy):
    order = trace_order(load_gather(sgy), OFFSET)
    np.testing.assert_array_equal(order, np.arange(N_TRACES)[::-1])


def _fk(path, **kw):
    g = load_gather(path)
    box = measure_box_fk(g, g.data, np.arange(N_TRACES), (1, N_TRACES), (-100, 1900), number=1)
    return box.compute(**kw)


def test_fk_velocity(tmp_path):
    res = _fk(write_gather(tmp_path / "a.sgy", velocity=3000.0))
    assert (res.spacing, res.dx) == ("xy", pytest.approx(DX))
    i, j = np.unravel_index(res.amp.argmax(), res.amp.shape)
    assert res.freqs[i] / res.k[j] == pytest.approx(3000, rel=0.1)


def test_fk_without_coordinates(tmp_path):
    res = _fk(write_gather(tmp_path / "a.sgy", coordinates=False))
    assert res.spacing == "trace" and res.warnings


def test_save_round_trip(sgy, tmp_path):
    g = load_gather(sgy)
    settings = ViewSettings(polarity=-1, gain_db=6)
    out = save_processed_segy(g, tmp_path / "new" / "x.sgy", settings)
    back = load_gather(out)
    np.testing.assert_allclose(back.data, process(g, settings, normalize=False), rtol=1e-5)
    assert back.headers.equals(g.headers)
    assert any("WVL_SEISVOIR" in line for line in back.textual)
    assert "SYNTHETIC SHOT" in back.textual[0]


def test_save_never_overwrites_input(sgy):
    before = sgy.read_bytes()
    with pytest.raises(ValueError, match="overwrite"):
        save_processed_segy(load_gather(sgy), sgy, ViewSettings())
    assert sgy.read_bytes() == before


def test_save_non_ascii_textual_header(sgy, tmp_path):
    g = load_gather(sgy)
    g.stream.stats.textual_file_header = b"C 1 AREA \x91\xea\x8f\xe3".ljust(3200)
    out = save_processed_segy(g, tmp_path / "x.sgy", ViewSettings())
    assert "AREA ????" in load_gather(out).textual[0]
