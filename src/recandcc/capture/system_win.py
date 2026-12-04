"""Windows system-audio capture: WASAPI loopback of the default output via PyAudioWPatch.

Default-output capture and packet-free silent gaps were exercised on Windows 11 (#5).
Timing varied across trials. Endpoint switching still needs hardware verification.

WASAPI can stop delivering packets while playback is idle. The worker advances long
quiet intervals with silence and places resumed packets using the PortAudio clock.
When the device timestamps are unusable, it estimates their position from delivery time.
"""

from __future__ import annotations

import logging
import math
import queue
import threading
import time

import numpy as np

from ..models import SAMPLE_RATE
from .base import AudioSource, FrameCallback
from .mic import StreamResampler

log = logging.getLogger(__name__)

GAP_FILL_S = 0.25
# A contiguous stream can vary by a few milliseconds between adjacent ADC timestamps.
PACKET_JITTER_S = 0.020


class _PacketClock:
    """Map a PortAudio stream clock to the worker's monotonic time base."""

    def __init__(self):
        self.host_offset: float | None = None
        self.last_latency: float | None = None

    def start(self, arrival: float, duration: float, adc, current) -> tuple[float, bool]:
        if not (
            isinstance(adc, (float, int))
            and isinstance(current, (float, int))
            and math.isfinite(adc)
            and math.isfinite(current)
            and adc > 0
            and 0 <= current - adc <= max(1.0, 2 * duration)
        ):
            latency = duration if self.last_latency is None else self.last_latency
            return arrival - latency, False
        if self.host_offset is None or abs(current + self.host_offset - arrival) > 1:
            self.host_offset = arrival - current
        self.last_latency = current - adc
        return adc + self.host_offset, True


class WinLoopbackSource(AudioSource):
    name = "system"
    supplies_capture_clock = True

    def __init__(self, blocksize_s: float = 0.1):
        self.blocksize_s = blocksize_s
        self._pa = None
        self._stream = None
        self._q: queue.Queue = queue.Queue()
        self._worker: threading.Thread | None = None
        self._stop_at: float | None = None
        self._lock = threading.Lock()

    @staticmethod
    def _find_loopback(pa, pyaudio):
        wasapi = pa.get_host_api_info_by_type(pyaudio.paWASAPI)
        speakers = pa.get_device_info_by_index(wasapi["defaultOutputDevice"])
        if speakers.get("isLoopbackDevice"):
            return speakers
        for lb in pa.get_loopback_device_info_generator():
            if speakers["name"] in lb["name"]:
                return lb
        raise RuntimeError(f"No WASAPI loopback device found for {speakers['name']!r}")

    def start(self, on_frames: FrameCallback) -> None:
        import pyaudiowpatch as pyaudio  # pyright: ignore[reportMissingImports] - Windows-only dependency

        with self._lock:
            if self._stream is not None:
                return
            pa = pyaudio.PyAudio()
            try:
                dev = self._find_loopback(pa, pyaudio)
                channels = max(1, int(dev["maxInputChannels"]))
                rate = int(dev["defaultSampleRate"])
                resampler = StreamResampler(rate, SAMPLE_RATE)
                q = self._q = queue.Queue()
                stop_flag = threading.Event()
                first_packet = None
                align = self.timeline_origin is not None
                self.timeline_start = None
                self._stop_at = None
                stream_started = False
                self._startup_path = "no data"
                self._startup_overlap = 0
                self._first_packet_estimate: int | None = None
                self._first_packet_position: int | None = None
                self._first_packet_delta: int | None = None

                def pa_callback(in_data, frame_count, time_info, status):
                    nonlocal first_packet
                    arrived = time.monotonic()
                    if align and first_packet is None and in_data and frame_count:
                        first_packet = arrived - frame_count / rate
                    q.put(
                        (
                            in_data,
                            arrived,
                            frame_count,
                            time_info.get("input_buffer_adc_time"),
                            time_info.get("current_time"),
                            status,
                        )
                    )
                    return (None, pyaudio.paContinue)

                def worker():
                    emitted = 0
                    pending_first_packet = align
                    clock = _PacketClock()
                    first_real = previous_end = None
                    previous_trusted = False
                    first_index = 0
                    duration = self.blocksize_s
                    reserve = duration
                    filled = False

                    def emit(block):
                        nonlocal emitted
                        emitted += block.size
                        try:
                            on_frames(block)
                        except Exception:
                            log.exception("loopback frame callback failed")

                    def emit_silence(count):
                        for offset in range(0, count, SAMPLE_RATE):
                            emit(np.zeros(min(SAMPLE_RATE, count - offset), dtype=np.float32))

                    while not stop_flag.is_set():
                        try:
                            packet = q.get(timeout=0.1)
                        except queue.Empty:
                            packet = ()
                        if packet is None:
                            if (filled or first_real is not None) and self._stop_at is not None:
                                if first_real is None:
                                    target = round((self._stop_at - t0) * SAMPLE_RATE)
                                else:
                                    target = first_index + round(
                                        (self._stop_at - first_real) * SAMPLE_RATE
                                    )
                                if target > emitted:
                                    emit_silence(target - emitted)
                            break
                        if packet and packet[0]:
                            data, arrival, frame_count, adc, current, status = packet
                            duration = frame_count / rate
                            packet_at, trusted = clock.start(arrival, duration, adc, current)
                            reserve = max(duration, arrival - packet_at)
                            block = np.frombuffer(data, dtype=np.float32)
                            block = block.reshape(-1, channels).mean(axis=1)
                            out = resampler.process(block)
                            if pending_first_packet and out.size and first_packet is not None:
                                first = max(t0, first_packet)
                                at = round((first - t0) * SAMPLE_RATE)
                                self._first_packet_delta = at - emitted
                                if self.timeline_start is None:
                                    self.timeline_start = first
                                    # The recorder prefixes this offset before the PCM.
                                    emitted = at
                                    self._startup_path = "data"
                                else:
                                    if at > emitted:
                                        emit_silence(at - emitted)
                                    self._startup_overlap = max(0, emitted - at)
                                    self._startup_path = "silence then data"
                                self._first_packet_estimate = at
                                self._first_packet_position = emitted
                                pending_first_packet = False
                            min_gap = (
                                min(PACKET_JITTER_S, duration / 2)
                                if trusted and previous_trusted
                                else max(0.075, min(0.175, 1.5 * duration))
                            )
                            if first_real is None:
                                first_real, first_index = packet_at, emitted
                            elif filled or (
                                previous_end is not None and packet_at - previous_end > min_gap
                            ):
                                target = first_index + round((packet_at - first_real) * SAMPLE_RATE)
                                before = emitted
                                if target > emitted:
                                    emit_silence(target - emitted)
                                log.debug(
                                    "WASAPI resume trusted=%s current_minus_adc_s=%s target=%d "
                                    "placed=%d inserted=%d overlap=%d status=%s",
                                    trusted,
                                    current - adc if trusted else None,
                                    target,
                                    emitted,
                                    emitted - before,
                                    max(0, before - target),
                                    status,
                                )
                            previous_end = packet_at + duration
                            previous_trusted = trusted
                            filled = False
                        else:
                            if align and (
                                not stream_started
                                or (pending_first_packet and first_packet is not None)
                            ):
                                continue
                            now = time.monotonic()
                            expected = int((now - t0) * SAMPLE_RATE)
                            if pending_first_packet:
                                # A complete input buffer may already be in flight.
                                expected -= round(self.blocksize_s * SAMPLE_RATE)
                            if first_real is not None:
                                # Reserve at least one input buffer and the observed device
                                # latency until the next native timestamp is known.
                                expected = first_index + round(
                                    (now - first_real - reserve) * SAMPLE_RATE
                                )
                            gap = expected - emitted
                            if gap < GAP_FILL_S * SAMPLE_RATE:
                                continue
                            out = np.zeros(gap, dtype=np.float32)
                            filled = True
                        if out.size:
                            if align and self.timeline_start is None:
                                self.timeline_start = t0
                                self._startup_path = "silence"
                            emit(out)

                self._stop_flag = stop_flag
                self._worker = threading.Thread(
                    target=worker, name="loopback-resample", daemon=True
                )
                t0 = self.timeline_origin if self.timeline_origin is not None else time.monotonic()
                self._worker.start()
                self._stream = pa.open(
                    format=pyaudio.paFloat32,
                    channels=channels,
                    rate=rate,
                    input=True,
                    input_device_index=dev["index"],
                    frames_per_buffer=int(rate * self.blocksize_s),
                    stream_callback=pa_callback,
                )
                self._stream.start_stream()
                stream_started = True
                self._pa = pa
                if align:
                    try:
                        log.info(
                            "WASAPI reported input latency: %.3f s",
                            self._stream.get_input_latency(),
                        )
                    except (AttributeError, OSError, RuntimeError, ValueError):
                        log.debug("WASAPI input latency unavailable")
                log.info("loopback started: %s (%d ch, %d Hz)", dev["name"], channels, rate)
            except Exception:
                self._q.put(None)
                pa.terminate()
                self._stream = None
                raise

    def stop(self) -> None:
        with self._lock:
            self._stop_at = time.monotonic()
            stream, self._stream = self._stream, None
            pa, self._pa = self._pa, None
            worker, self._worker = self._worker, None
        if stream is not None:
            try:
                stream.stop_stream()
            except Exception:
                log.exception("stopping loopback stream failed")
            try:
                stream.close()  # even if stop failed, so the device handle is released
            except Exception:
                log.exception("closing loopback stream failed")
        if worker is not None:
            self._q.put(None)
            worker.join(timeout=5)
            if self.timeline_origin is not None:
                log.info(
                    "WASAPI startup path=%s estimated_frame=%s placed_frame=%s "
                    "delta_before=%s overlap=%d",
                    self._startup_path,
                    self._first_packet_estimate,
                    self._first_packet_position,
                    self._first_packet_delta,
                    self._startup_overlap,
                )
        if pa is not None:
            pa.terminate()
