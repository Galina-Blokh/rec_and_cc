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


# Only tune continuous process audio. A large adjacent jump still indicates a gap.
_MAX_ADJACENT_S = 0.025
_MAX_DRIFT_S = 0.250
_WINDOW_S = 0.5
_MIN_PACKETS = 4
_DEADBAND_S = 0.003
_MAX_RATE = 0.02
_SLEW_PER_S = 0.004


class _ClockCorrection:
    """Track accumulated placement error, not jitter between individual packets."""

    def __init__(self):
        self.rate = 0.0
        self.clear_window()

    def clear_window(self):
        self._duration = self._error = 0.0
        self._packets = 0

    def observe(self, error_s: float, duration: float):
        if duration <= 0:
            return
        self._duration += duration
        self._error += error_s * duration
        self._packets += 1
        if self._duration < _WINDOW_S or self._packets < _MIN_PACKETS:
            return

        # Ignore rounding and small clock jitter. Aim to recover the remaining
        # error over one second, limiting both pitch change and its rate of change.
        mean = self._error / self._duration
        goal = mean - min(_DEADBAND_S, max(-_DEADBAND_S, mean))
        limit = _SLEW_PER_S * self._duration
        change = min(limit, max(-limit, goal - self.rate))
        self.rate = min(_MAX_RATE, max(-_MAX_RATE, self.rate + change))
        self.clear_window()


class PcmTimeline:
    """Called only on the converter thread. Emit float32 and bounded blocks of silence."""

    def __init__(self, origin, on_frames, sample_offset=clock_offset):
        self.origin = origin
        self.emit = on_frames
        self.sample_offset = sample_offset
        self.emitted = 0
        self.discontinuities = 0
        self.reanchors = 0
        self._cursor = 0
        self._clock = _ClockCorrection()
        self.invalid_timestamps = 0
        self._offset = None
        self._fmt: PcmFormat | None = None
        self._resampler: StreamResampler | None = None
        self._next_device: int | None = None
        self._next_at: float | None = None
        self._fixed_position: int | None = None
        self._previous_trusted = False
        self._idle_padded = False

    def begin(self, fmt: PcmFormat):
        self._clock = _ClockCorrection()
        self._cursor = self.emitted
        self._fmt = fmt
        self._resampler = StreamResampler(fmt.rate, SAMPLE_RATE)
        self._next_device = self._next_at = None
        self._fixed_position = None
        self._previous_trusted = False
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
                    return start, True
                self._offset = None
        self.invalid_timestamps += 1
        return packet.arrived - duration, False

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
        start, trusted = self._at(packet, duration)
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
        # Some process-loopback clients report one position for the entire stream.
        # Only bridge equal-sized packets with two trusted QPC stamps. Once the
        # counter moves, never reinterpret a repeated position as continuity.
        if self._next_device is None:
            self._fixed_position = packet.device_position
        elif self._fixed_position != packet.device_position:
            self._fixed_position = None
        fixed_continuation = (
            self._fixed_position is not None
            and self._next_device == packet.device_position + packet.frames
            and trusted
            and self._previous_trusted
            and self._next_at is not None
            and abs(start - self._next_at) < min(0.005, duration / 2)
        )
        continuation = (
            not self._idle_padded
            and not discontinuity
            and (self._next_device == packet.device_position or fixed_continuation)
            and self._next_at is not None
            and abs(start - self._next_at) <= _MAX_ADJACENT_S
        )
        self._previous_trusted = trusted
        self._next_at = start + duration
        self._next_device = packet.device_position + packet.frames
        self._idle_padded = False
        absolute = round((start - self.origin) * SAMPLE_RATE)
        error_s = (absolute - self._cursor) / SAMPLE_RATE
        # Only a continuous run can accumulate drift. Ordinary gaps and native
        # discontinuities already start on an absolute timestamp.
        reanchor = continuation and trusted and abs(error_s) > _MAX_DRIFT_S
        if reanchor:
            self.reanchors += 1
        if discontinuity or reanchor:
            self._resampler = StreamResampler(fmt.rate, SAMPLE_RATE)
        if not continuation or reanchor:
            self._cursor = absolute
            self._clock = _ClockCorrection()
        elif trusted:
            self._clock.observe(error_s, duration)
        else:
            # Keep the current ratio. Arrival and predicted device times cannot
            # establish drift between the native clock and the output stream.
            self._clock.clear_window()

        # One interpolation stage. Keep its fractional phase across rate changes,
        # even if a nominally 16 kHz stream returns to its original rate.
        if self._clock.rate:
            self._resampler.passthrough = False
        self._resampler.step = fmt.rate / (SAMPLE_RATE * (1 + self._clock.rate))
        if packet.pcm is None:
            mono = np.zeros(packet.frames, dtype=np.float32)
        else:
            pcm = np.frombuffer(packet.pcm, dtype="<i2").reshape(-1, fmt.channels)
            mono = pcm.mean(axis=1, dtype=np.float32) / 32768.0
        out = self._resampler.process(mono)
        # Advance even across multiple packets covered by committed idle silence.
        target = self._cursor
        self._cursor += out.size
        self._pad(target)
        out = out[max(0, self.emitted - target) :]
        if out.size:
            self.emit(out)
            self.emitted += out.size

    def finish(self, stopped_at: float):
        self._pad(round((stopped_at - self.origin) * SAMPLE_RATE))
