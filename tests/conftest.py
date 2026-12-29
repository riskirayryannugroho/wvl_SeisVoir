"""A small synthetic shot gather written as SEG-Y."""

import numpy as np
import pytest
from obspy import Stream, Trace
from obspy.core import AttribDict
from obspy.io.segy.segy import SEGYBinaryFileHeader, SEGYTraceHeader

N_TRACES, NPTS, DT, DX, DELAY_MS = 48, 1000, 0.002, 25, -100


def write_gather(path, *, velocity=2000.0, coordinates=True, text=None):
    """Linear event at ``velocity`` (30 Hz Ricker) plus weak noise; first sample at -100 ms."""
    rng = np.random.default_rng(0)
    t = np.arange(NPTS) * DT + DELAY_MS / 1000
    st = Stream()
    for i in range(N_TRACES):
        a = (np.pi * 30 * (t - 0.3 - i * DX / velocity)) ** 2
        x = (1 - 2 * a) * np.exp(-a) + 0.02 * rng.standard_normal(NPTS)
        tr = Trace(x.astype(np.float32), {"delta": DT})
        h = SEGYTraceHeader()
        h.original_field_record_number = 101
        h.trace_number_within_the_original_field_record = i + 1
        offset = "distance_from_center_of_the_source_point_to_the_center_of_the_receiver_group"
        setattr(h, offset, (N_TRACES - i) * DX)
        h.delay_recording_time = DELAY_MS
        h.scalar_to_be_applied_to_all_coordinates = -10
        if coordinates:
            h.group_coordinate_x = 100000 + i * DX * 10
            h.group_coordinate_y = 500000
        tr.stats.segy = AttribDict(trace_header=h)
        st.append(tr)
    st.stats = AttribDict(
        textual_file_header=text or b"C 1 SYNTHETIC SHOT".ljust(3200),
        binary_file_header=SEGYBinaryFileHeader())
    st.write(str(path), format="SEGY", data_encoding=5, byteorder=">")
    return path


@pytest.fixture
def sgy(tmp_path):
    return write_gather(tmp_path / "shot_1.sgy")
