"""Timeline placement for one process-only stream.

Stories: US-08.
"""

import ctypes

import numpy as np
import pytest

from recandcc.capture import _win_timeline as clocks
from recandcc.capture._win_packets import COMPATIBLE, PRIMARY, Packet
from recandcc.capture._win_timeline import PcmTimeline


@pytest.mark.parametrize("coarse", [False, True])
def test_native_clock_pair_selects_a_bounded_bracket(monkeypatch, coarse):
    # Values are frequency-scaled native QPC counts; their epoch differs from Python's.
    hz = 1000
    values = iter([10000, 10050, 10060, 10110 if coarse else 10060, 10120, 10170])

    def write(address, value):
        ctypes.cast(address, ctypes.POINTER(ctypes.c_longlong))[0] = value
        return True

    monkeypatch.setattr(clocks.sys, "platform", "win32")
    monkeypatch.setattr(
        clocks, "_counter", lambda address: write(address, next(values)), raising=False
    )
    monkeypatch.setattr(clocks, "_frequency", lambda address: write(address, hz), raising=False)
    monkeypatch.setattr(clocks.time, "monotonic", lambda: 50.0)
    if coarse:
        with pytest.raises(OSError, match="precisely"):
            clocks.clock_offset()
    else:
        assert clocks.clock_offset() == pytest.approx(39.94)


def packet(start, frames=1600, position=0, flags=0, arrival=None, pcm=None):
    if pcm is None:
        pcm = np.full(frames, 16384, dtype="<i2").tobytes()
    # A native clock with a deliberately unrelated epoch.
    qpc = round((start + 123456.0) * 10_000_000)
    return Packet(
        pcm, frames, flags, position, qpc, start + 0.11 if arrival is None else arrival, 99
    )


def test_clock_offset_places_first_block_and_resumption_after_idle():
    blocks = []
    timeline = PcmTimeline(10.0, blocks.append, lambda: -123456.0)
    timeline.begin(PRIMARY)
    timeline.append(packet(10.12))
    timeline.idle(11.0)
    timeline.append(packet(11.0, position=16000, flags=1))
    timeline.finish(11.25)
    pcm = np.concatenate(blocks)
    assert np.all(pcm[:1920] == 0)
    assert np.all(pcm[1920:3520] == 0.5)
    assert np.all(pcm[3520:16000] == 0)
    assert np.all(pcm[16000:17600] == 0.5)
    assert len(pcm) == 20000 and timeline.discontinuities == 1
    assert max(map(len, blocks)) <= 16000


def test_bad_timestamp_uses_arrival_then_device_progress():
    blocks = []
    timeline = PcmTimeline(1.0, blocks.append, lambda: -123456.0)
    timeline.begin(PRIMARY)
    timeline.append(packet(5.0, flags=4, arrival=1.2))
    timeline.append(packet(99.0, position=1600, flags=4, arrival=1.39))
    pcm = np.concatenate(blocks)
    assert np.all(pcm[:1600] == 0) and np.all(pcm[1600:] == 0.5)
    assert len(pcm) == 4800 and timeline.invalid_timestamps == 2


def test_late_packet_cannot_rewind_emitted_silence():
    blocks = []
    timeline = PcmTimeline(10.0, blocks.append, lambda: -123456.0)
    timeline.begin(PRIMARY)
    timeline.idle(10.75)
    timeline.append(packet(10.55))
    pcm = np.concatenate(blocks)
    assert len(pcm) == 10400
    assert np.all(pcm[:9600] == 0) and np.all(pcm[9600:] == 0.5)


def test_bad_device_positions_cannot_push_audio_ahead_of_arrival():
    blocks = []
    timeline = PcmTimeline(1.0, blocks.append)
    timeline.begin(PRIMARY)
    for i in range(20):
        arrived = 1.0 + (i + 1) / 10
        timeline.append(packet(0, position=i * 4800, flags=4, arrival=arrived))
        assert timeline.emitted <= round((arrived - 1.0 + 0.125) * 16000)
    assert timeline.invalid_timestamps == 20


def test_device_clock_cannot_backdate_first_packet_after_idle_silence():
    blocks = []
    timeline = PcmTimeline(1.0, blocks.append)
    timeline.begin(PRIMARY)
    timeline.append(packet(0, flags=4, arrival=1.1))
    timeline.idle(1.75)
    timeline.append(packet(0, position=1600, flags=4, arrival=1.8))
    pcm = np.concatenate(blocks)
    assert np.all(pcm[1600:11200] == 0)
    assert len(pcm) == 12800 and np.all(pcm[11200:] == 0.5)


def test_reanchor_after_clock_change_stereo_and_silent_blocks():
    offsets = iter((-300000.0, -123456.0))
    blocks = []
    timeline = PcmTimeline(1.0, blocks.append, lambda: next(offsets))
    timeline.begin(COMPATIBLE)
    stereo = np.tile([16384, 0], (4410, 1)).astype("<i2").tobytes()
    timeline.append(packet(1.0, 4410, pcm=stereo))
    silence = Packet(None, 4410, 2, 4410, round(123457.1 * 1e7), 1.21, 99)
    timeline.append(silence)
    pcm = np.concatenate(blocks)
    assert len(pcm) == pytest.approx(3200, abs=2)
    assert np.mean(pcm[100:1500]) == pytest.approx(0.25)
    assert np.all(pcm[-100:] == 0)
