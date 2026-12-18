"""Synthetic clocks for Windows process loopback. No device, model or recording required.

Stories: US-08.
"""

from dataclasses import replace

import numpy as np
import pytest

from recandcc.capture._win_packets import (
    COMPATIBLE,
    DATA_DISCONTINUITY,
    PRIMARY,
    TIMESTAMP_ERROR,
    Packet,
)
from recandcc.capture._win_timeline import PcmTimeline
from recandcc.models import SAMPLE_RATE


def packet(i, step=0.01, fmt=PRIMARY, *, flags=0, offset=0.0, pcm=None):
    frames = fmt.rate // 100
    start = 10 + offset + i * step
    if pcm is None:
        pcm = bytes([0, 32 if i % 2 == 0 else 64]) * frames * fmt.channels
    return Packet(pcm, frames, flags, i * frames, round(start * 1e7), start + 0.11, 0)


@pytest.mark.parametrize("step", [0.0099, 0.0101])
@pytest.mark.parametrize("fmt", [PRIMARY, COMPATIBLE])
def test_continuous_clock_skew_keeps_the_actual_audio_aligned(fmt, step):
    blocks = []
    timeline = PcmTimeline(10.0, blocks.append, lambda: 0.0)
    timeline.begin(fmt)
    for i in range(6000):
        p = packet(i, step, fmt)
        timeline.append(p)
        timeline.idle(p.arrived)
    # Locate the actual boundaries, including filter delay, without using the clock's cursor.
    signal = np.concatenate(blocks)
    assert signal[64:].min() > 0.05
    left = np.flatnonzero(np.diff(signal > 0.375))
    assert len(left) == 5999
    crossings = left + (0.375 - signal[left]) / (signal[left + 1] - signal[left])
    errors = np.abs(crossings / SAMPLE_RATE - np.arange(1, 6000) * step)
    assert errors.max() < 0.035
    assert errors[-1000:].mean() < 0.015
    assert timeline.reanchors == timeline.discontinuities == 0


def test_idle_fill_trims_every_packet_already_covered_by_silence():
    blocks = []
    timeline = PcmTimeline(10.0, blocks.append, lambda: 0.0)
    timeline.begin(PRIMARY)
    timeline.idle(10.755)  # 605 ms committed. Drop 3.5 packets starting at 570 ms.
    for i in range(57, 62):
        timeline.append(packet(i))
    actual = np.concatenate(blocks)
    np.testing.assert_array_equal(actual, np.repeat([0, 0.25, 0.5], [9680, 80, 160]))


@pytest.mark.parametrize("flags", [0, TIMESTAMP_ERROR])
@pytest.mark.parametrize("fmt", [PRIMARY, COMPATIBLE])
def test_balanced_jitter_and_predicted_timestamps_do_not_drive_clock_adjustments(flags, fmt):
    blocks = []
    timeline = PcmTimeline(10, blocks.append, lambda: 0.0)
    timeline.begin(fmt)
    for i in range(300):
        invalid = 70 <= i < 75
        p = packet(i, fmt=fmt, offset=0.002 * (-1) ** i if not invalid else 0)
        if invalid:
            p = Packet(p.pcm, p.frames, flags, p.device_position, 0, 10 + i / 100 + 0.01, 0)
        timeline.append(p)
        assert timeline._clock.rate == 0
    if fmt == PRIMARY:
        expected = np.tile(np.repeat([0.25, 0.5], 160), 150)
        np.testing.assert_array_equal(np.concatenate(blocks), np.pad(expected, (32, 0)))
    assert timeline.invalid_timestamps == 5
    assert timeline.reanchors == 0


@pytest.mark.parametrize("sign", [-1, 1])
def test_rate_change_and_absolute_limits_under_sustained_skew(sign):
    timeline = PcmTimeline(10, lambda _: None, lambda: 0.0)
    timeline.begin(PRIMARY)
    previous = 0.0
    start = 0
    # At 3% skew the rate reaches its cap before a re-anchor is needed.
    for i in range(700):
        timeline.append(packet(i, 0.01 + sign * 0.0003))
        rate = timeline._clock.rate
        assert abs(rate) <= 0.02
        if rate != previous:
            assert abs(rate - previous) <= 0.004 * (i - start) * 0.01 + 1e-10
            previous, start = rate, i
    assert previous == sign * 0.02
    assert timeline.reanchors == 0


def test_large_accumulated_error_uses_a_counted_anchor_and_format_restart_resets_rate():
    blocks = []
    timeline = PcmTimeline(10, blocks.append, lambda: 0.0)
    timeline.begin(PRIMARY)
    for i in range(400):
        timeline.append(packet(i, 0.011))
    assert timeline.reanchors == 1
    assert timeline.discontinuities == 0
    timeline.begin(COMPATIBLE)
    assert timeline._clock.rate == 0
    for i in range(100):
        timeline.append(packet(i, fmt=COMPATIBLE, offset=6))
    assert abs(len(np.concatenate(blocks)) - 7 * SAMPLE_RATE) <= 1
    timeline.append(packet(100, fmt=COMPATIBLE, offset=6, flags=DATA_DISCONTINUITY))
    assert timeline.discontinuities == timeline.reanchors == 1


def test_empty_silent_and_single_frame_packets_keep_fractional_progress():
    blocks = []
    timeline = PcmTimeline(10, blocks.append, lambda: 0.0)
    timeline.begin(COMPATIBLE)
    for i in range(50):
        frames = int(i < 49)
        timeline.append(Packet(None, frames, 2, i, round((10 + i / 44100) * 1e7), 10.05, 0))
    assert 17 <= len(np.concatenate(blocks)) <= 19
    assert not np.concatenate(blocks).any()


def test_fixed_device_position_ignores_balanced_timestamp_jitter():
    blocks = []
    timeline = PcmTimeline(10, blocks.append, lambda: 0.0)
    timeline.begin(PRIMARY)
    for i in range(300):
        p = packet(i, offset=0.002 * (-1) ** i)
        timeline.append(replace(p, device_position=1234))
    expected = np.tile(np.repeat([0.25, 0.5], 160), 150)
    np.testing.assert_array_equal(np.concatenate(blocks), np.pad(expected, (32, 0)))


@pytest.mark.parametrize(
    "case", ["gap", "duplicate", "flag", "invalid", "previous_invalid", "moving", "size"]
)
def test_fixed_position_requires_corroborating_timestamps(case):
    blocks = []
    timeline = PcmTimeline(10, blocks.append, lambda: 0.0)
    timeline.begin(PRIMARY)
    timeline.append(packet(0))
    position = 160 if case == "moving" else 0
    prev = replace(packet(1), device_position=position)
    if case == "previous_invalid":
        prev = replace(prev, flags=TIMESTAMP_ERROR, arrived=10.02)
    timeline.append(prev)
    if case == "duplicate":
        timeline.append(prev)
        assert timeline.emitted == 320
        return
    offset = 0.01 if case == "gap" else 0.002
    p = replace(packet(2, offset=offset), device_position=position)
    if case == "flag":
        p = replace(p, flags=DATA_DISCONTINUITY)
    elif case == "invalid":
        p = replace(p, flags=TIMESTAMP_ERROR, arrived=10.032)
    elif case == "size":
        p = replace(p, frames=120, pcm=p.pcm[:240])
    timeline.append(p)
    expected_gap = round(offset * SAMPLE_RATE)
    signal = np.concatenate(blocks)
    assert len(signal) == 320 + expected_gap + p.frames
    assert not signal[320 : 320 + expected_gap].any()
    assert (signal[-p.frames :] == 0.25).all()


@pytest.mark.slow
@pytest.mark.parametrize("fixed", [False, True], ids=["advancing", "fixed"])
@pytest.mark.parametrize("ppm", [-200, 200])
@pytest.mark.parametrize("fmt", [PRIMARY, COMPATIBLE])
def test_continuous_tone_quality_during_drift_correction(ppm, fmt, fixed):
    blocks = []
    timeline = PcmTimeline(10, blocks.append, lambda: 0.0)
    timeline.begin(fmt)
    phases = 2 * np.pi * 523 * np.arange(fmt.rate) / fmt.rate
    waveform = np.repeat((np.sin(phases) * 8000).astype("<i2"), fmt.channels).reshape(100, -1)
    step = 0.01 * (1 + ppm / 1e6)
    for i in range(14000):
        p = packet(i, step, fmt, pcm=waveform[i % 100].tobytes())
        timeline.append(replace(p, device_position=0) if fixed else p)
    audio = np.concatenate(blocks)
    assert abs(len(audio) / SAMPLE_RATE - 14000 * step) < 0.005
    assert timeline.reanchors == timeline.discontinuities == 0
    windows = audio[: len(audio) // SAMPLE_RATE * SAMPLE_RATE].reshape(-1, SAMPLE_RATE)
    power = abs(np.fft.rfft(windows * np.hanning(SAMPLE_RATE))) ** 2
    assert (power[:, 520:527].sum(axis=1) / power[:, 1:].sum(axis=1)).min() > 0.98
