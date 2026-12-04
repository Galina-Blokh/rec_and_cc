"""Position native process-loopback packets on the recorder's monotonic timeline."""

from __future__ import annotations

import ctypes as ct
import sys
import time

import numpy as np

from ..models import SAMPLE_RATE
from ._win_packets import DATA_DISCONTINUITY, TIMESTAMP_ERROR, Packet, PcmFormat
from .mic import StreamResampler

if sys.platform == "win32":
    _kernel = ct.WinDLL("kernel32", use_last_error=True)
    _counter, _frequency = _kernel.QueryPerformanceCounter, _kernel.QueryPerformanceFrequency
    for _query in (_counter, _frequency):
        _query.argtypes, _query.restype = [ct.POINTER(ct.c_longlong)], ct.c_int


def clock_offset() -> float:
    """Measure the additive offset from native QPC seconds to time.monotonic()."""
    if sys.platform != "win32":
        raise OSError("Requires Windows")
    hz = ct.c_longlong()
    if not _frequency(ct.byref(hz)) or hz.value <= 0:
        raise OSError("Windows performance counter unavailable")
    samples = []
    left, right = ct.c_longlong(), ct.c_longlong()
    for _ in range(3):
        if not _counter(ct.byref(left)):
            raise OSError("Windows performance counter failed")
        mono = time.monotonic()
        if not _counter(ct.byref(right)):
            raise OSError("Windows performance counter failed")
        samples.append(
            (right.value - left.value, mono - (left.value + right.value) / (2 * hz.value))
        )
    width, offset = min(samples)
    if width / hz.value > max(time.get_clock_info("monotonic").resolution, 0.001):
        raise OSError("Could not bracket the Windows clocks precisely")
    return offset


class PcmTimeline:
    """Called only on the converter thread. Emit float32 and bounded blocks of silence."""

    def __init__(self, origin, on_frames, sample_offset=clock_offset):
        self.origin = origin
        self.emit = on_frames
        self.sample_offset = sample_offset
        self.emitted = 0
        self.discontinuities = 0
        self.invalid_timestamps = 0
        self._offset = None
        self._fmt: PcmFormat | None = None
        self._resampler: StreamResampler | None = None
        self._next_device: int | None = None
        self._next_at: float | None = None
        self._idle_padded = False

    def begin(self, fmt: PcmFormat):
        self._fmt = fmt
        self._resampler = StreamResampler(fmt.rate, SAMPLE_RATE)
        self._next_device = self._next_at = None
        self._offset = None

    def _at(self, packet, duration):
        if not packet.flags & TIMESTAMP_ERROR and packet.qpc_100ns:
            for _ in range(2):
                if self._offset is None:
                    try:
                        self._offset = self.sample_offset()
                    except OSError:
                        break
                start = packet.qpc_100ns / 10_000_000 + self._offset
                if -0.025 <= packet.arrived - start <= max(1.0, duration * 2):
                    return start
                self._offset = None
        self.invalid_timestamps += 1
        return packet.arrived - duration

    def _pad(self, target):
        while self.emitted < target:
            count = min(target - self.emitted, SAMPLE_RATE)
            self.emit(np.zeros(count, dtype=np.float32))
            self.emitted += count

    def idle(self, now: float):
        # After an empty-queue wait, allow for an in-flight buffer and a coarse monotonic tick.
        end = round((now - self.origin - 0.15) * SAMPLE_RATE)
        if end - self.emitted >= SAMPLE_RATE // 4:
            self._pad(end)
            self._idle_padded = True

    def append(self, packet: Packet):
        fmt = self._fmt
        if fmt is None or self._resampler is None:
            raise RuntimeError("Missing Windows process-loopback format")
        discontinuity = bool(packet.flags & DATA_DISCONTINUITY)
        if discontinuity:
            self.discontinuities += 1
            self._offset = None
        duration = packet.frames / fmt.rate
        start = self._at(packet, duration)
        if (
            packet.flags & TIMESTAMP_ERROR
            and not self._idle_padded
            and self._next_device is not None
            and self._next_at is not None
        ):
            skipped = packet.device_position - self._next_device
            if 0 <= skipped <= fmt.rate and not discontinuity:
                predicted = self._next_at + skipped / fmt.rate
                if -0.025 <= packet.arrived - predicted <= max(1.0, duration * 2):
                    start = predicted
        continuation = (
            not self._idle_padded
            and not discontinuity
            and self._next_device == packet.device_position
            and self._next_at is not None
            and abs(start - self._next_at) <= 0.025
        )
        self._next_at = start + duration
        self._next_device = packet.device_position + packet.frames
        self._idle_padded = False
        target = self.emitted if continuation else round((start - self.origin) * SAMPLE_RATE)
        if discontinuity:
            self._resampler = StreamResampler(fmt.rate, SAMPLE_RATE)
        if packet.pcm is None:
            mono = np.zeros(packet.frames, dtype=np.float32)
        else:
            pcm = np.frombuffer(packet.pcm, dtype="<i2").reshape(-1, fmt.channels)
            mono = pcm.mean(axis=1, dtype=np.float32) / 32768.0
        out = self._resampler.process(mono)
        self._pad(target)
        out = out[max(0, self.emitted - target) :]
        if out.size:
            self.emit(out)
            self.emitted += out.size

    def finish(self, stopped_at: float):
        self._pad(round((stopped_at - self.origin) * SAMPLE_RATE))
