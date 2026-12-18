"""WASAPI loopback capture with a fake PyAudioWPatch (runs anywhere).

Stories: US-08, US-18.
"""

from __future__ import annotations

import sys
import threading
import types
from unittest.mock import MagicMock

import numpy as np
import pytest

from recandcc.capture import create_system_source, mic, system_win
from recandcc.capture.system_win import WinLoopbackSource
from recandcc.models import SAMPLE_RATE, AppTarget

SPEAKERS = {"index": 3, "name": "Speakers (Realtek)", "maxInputChannels": 0}
LOOPBACK = dict(
    index=7, name="Speakers (Realtek) [Loopback]", maxInputChannels=2, defaultSampleRate=48000.0
)


def test_windows_factory_requests_only_the_supplied_capture_scope(monkeypatch):
    monkeypatch.setattr(sys, "platform", "win32")
    observed = AppTarget(("sample.exe",), (42,), ((42, 13.5),))
    starts = []
    monkeypatch.setattr(system_win, "WinLoopbackSource", lambda: starts.append("global"))
    monkeypatch.setitem(
        sys.modules,
        "recandcc.capture.system_win_app",
        types.SimpleNamespace(WinProcessSource=lambda target: starts.append(target)),
    )
    create_system_source(observed)
    create_system_source()
    assert starts == [observed, "global"]


def push(stream, block: np.ndarray):
    """What PortAudio does on its callback thread: deliver interleaved float32 bytes."""
    data = np.ascontiguousarray(block, dtype=np.float32).tobytes()
    assert stream.kw["stream_callback"](data, len(block), {}, 0) == (None, "continue")


class FakePyAudio:
    def __init__(self, env):
        self.env, self.terminated = env, False
        env.instances.append(self)

    def get_host_api_info_by_type(self, api):
        assert api == "wasapi"
        return {"defaultOutputDevice": self.env.speakers["index"]}

    def get_device_info_by_index(self, i):
        assert i == self.env.speakers["index"]
        return self.env.speakers

    def get_loopback_device_info_generator(self):
        yield from self.env.loopbacks

    def open(self, **kwargs):
        if self.env.open_error:
            raise self.env.open_error
        self.env.stream = stream = MagicMock(kw=kwargs)
        for method in self.env.failing:
            getattr(stream, method).side_effect = OSError("device unplugged")
        return stream

    def terminate(self):
        self.terminated = True


@pytest.fixture
def pa(monkeypatch):
    others = {"index": 5, "name": "Headset [Loopback]"}  # skipped: not the default output
    env = types.SimpleNamespace(speakers=SPEAKERS, loopbacks=[others, LOOPBACK], instances=[])
    env.stream = env.open_error = None
    env.failing = ()
    mod = types.ModuleType("pyaudiowpatch")
    mod.paWASAPI, mod.paFloat32, mod.paContinue = "wasapi", "float32", "continue"
    mod.PyAudio = lambda: FakePyAudio(env)
    monkeypatch.setitem(sys.modules, "pyaudiowpatch", mod)
    return env


class Sink:
    def __init__(self):
        self.frames: list[np.ndarray] = []
        self.cond = threading.Condition()

    def __call__(self, frames):
        with self.cond:
            self.frames.append(frames)
            self.cond.notify_all()

    def wait_samples(self, n, timeout=5.0):
        with self.cond:
            assert self.cond.wait_for(lambda: self.total >= n, timeout), self.total
        return np.concatenate(self.frames)

    @property
    def total(self):
        return sum(f.size for f in self.frames)


# ------------------------------------------------------------------ frames
def test_stereo_48k_is_downmixed_and_resampled(pa):
    src, sink = WinLoopbackSource(blocksize_s=0.1), Sink()
    src.start(sink)
    try:
        kw = pa.stream.kw
        assert (kw["format"], kw["channels"], kw["rate"]) == ("float32", 2, 48000)
        assert (kw["input"], kw["input_device_index"], kw["frames_per_buffer"]) == (True, 7, 4800)
        pa.stream.start_stream.assert_called_once()
        block = np.empty((4800, 2), dtype=np.float32)
        block[:, 0], block[:, 1] = 0.2, 0.6  # L/R differ: mono is their mean
        for _ in range(10):  # 1 s of audio
            push(pa.stream, block)
        out = sink.wait_samples(SAMPLE_RATE - 100)
    finally:
        src.stop()
    assert all(f.dtype == np.float32 and f.ndim == 1 for f in sink.frames)
    assert abs(out.size - SAMPLE_RATE) <= 2  # 48 kHz -> 16 kHz
    np.testing.assert_allclose(out[200:], 0.4, atol=1e-3)  # after the FIR warms up


def test_mono_16k_passes_through_and_survives_callback_errors(pa, caplog):
    # default output already is a loopback device
    pa.speakers = {**LOOPBACK, "isLoopbackDevice": True, "maxInputChannels": 0}
    pa.speakers["defaultSampleRate"] = SAMPLE_RATE
    sink = Sink()

    def on_frames(frames):
        sink(frames)
        if len(sink.frames) == 1:
            raise ValueError("consumer bug")  # logged; the worker keeps going

    src = WinLoopbackSource()
    src.start(on_frames)
    try:
        assert pa.stream.kw["channels"] == 1  # 0 reported channels is clamped to 1
        sig = np.linspace(-1, 1, 1600, dtype=np.float32)
        push(pa.stream, sig[:400].reshape(-1, 1))
        push(pa.stream, sig[400:].reshape(-1, 1))
        out = sink.wait_samples(1600)
    finally:
        src.stop()
    np.testing.assert_array_equal(out, sig)
    assert "loopback frame callback failed" in caplog.text


class StepClock:
    """Fake monotonic clock that counts reads, so the test can wait for worker polls."""

    def __init__(self):
        self.now, self.reads = 100.0, 0
        self.cond = threading.Condition()

    def __call__(self):
        with self.cond:
            self.reads += 1
            self.cond.notify_all()
            return self.now

    def advance_and_wait(self, dt, polls=2):
        """Advance, then wait until a worker poll has surely seen the new time."""
        with self.cond:
            self.now += dt
            target = self.reads + polls  # the next read sees `now`; the one after ends it
            assert self.cond.wait_for(lambda: self.reads >= target, 5)


def test_silence_gaps_are_zero_filled(pa, monkeypatch):
    """Loopback sends nothing while nothing plays; the worker pads to wall-clock time."""
    clock = StepClock()
    monkeypatch.setattr(system_win, "time", types.SimpleNamespace(monotonic=clock))
    src, sink = WinLoopbackSource(), Sink()
    src.start(sink)
    try:
        clock.advance_and_wait(0.0)  # t0 read and an empty poll: no gap, nothing emitted
        assert sink.total == 0
        clock.advance_and_wait(0.2)  # below GAP_FILL_S: still nothing
        assert sink.total == 0
        clock.advance_and_wait(0.8)  # 1 s behind wall clock
        out = sink.wait_samples(SAMPLE_RATE)
    finally:
        src.stop()
    assert out.size == SAMPLE_RATE and out.dtype == np.float32 and not out.any()


def test_loopback_does_not_write_silence_while_device_is_opening(pa, monkeypatch):
    clock = StepClock()
    monkeypatch.setattr(system_win, "time", types.SimpleNamespace(monotonic=clock))
    polls = threading.Condition()
    observed = []
    queue_type = system_win.queue.Queue

    class ObservedQueue(queue_type):
        def get(self, *args, **kwargs):
            with polls:
                observed.append(None)
                polls.notify_all()
            return super().get(*args, **kwargs)

    monkeypatch.setattr(system_win.queue, "Queue", ObservedQueue)
    original_open = FakePyAudio.open
    src, sink = WinLoopbackSource(), Sink()
    src.timeline_origin = 100.0

    def delayed_open(handle, **kwargs):
        clock.now += 2.0
        with polls:
            assert polls.wait_for(lambda: len(observed) >= 3, 5)
        assert sink.total == 0
        return original_open(handle, **kwargs)

    monkeypatch.setattr(FakePyAudio, "open", delayed_open)
    src.start(sink)
    src.stop()


def test_loopback_first_data_padding_is_counted_once(pa, monkeypatch):
    clock = StepClock()
    delivering = threading.Event()

    def monotonic():
        return 100.55 if delivering.is_set() and threading.current_thread() is caller else clock()

    caller = threading.current_thread()
    monkeypatch.setattr(system_win, "time", types.SimpleNamespace(monotonic=monotonic))
    src, sink = WinLoopbackSource(), Sink()
    src.timeline_origin = 100.0
    src.start(sink)
    try:
        frames = np.ones((4800, 2), dtype=np.float32)
        delivering.set()
        push(pa.stream, frames)
        delivering.clear()
        sink.wait_samples(1600)
        assert src.timeline_start == pytest.approx(100.45)
        clock.advance_and_wait(1.0)
        # The worker reserves one block until stop or a resumed packet confirms silence.
        out = sink.wait_samples(7200)
        assert len(out) == 7200 and not out[1600:].any()
    finally:
        src.stop()
    assert sink.total == 8800


@pytest.mark.parametrize(
    ("frames", "arrival", "position", "overlap"),
    [(4800, 100.75, 10400, 0), (9600, 100.55, 6400, 800)],
)
def test_first_data_after_startup_silence_keeps_all_pcm(
    pa, monkeypatch, frames, arrival, position, overlap
):
    clock = StepClock()
    caller = threading.current_thread()

    def monotonic():
        return arrival if threading.current_thread() is caller else clock()

    monkeypatch.setattr(system_win, "time", types.SimpleNamespace(monotonic=monotonic))
    src, sink = WinLoopbackSource(), Sink()
    src.timeline_origin = 100.0
    src.start(sink)
    try:
        clock.advance_and_wait(0.50)
        sink.wait_samples(6400)  # reserve one input buffer for an in-flight first packet
        push(pa.stream, np.ones((frames, 2), dtype=np.float32))
        out = sink.wait_samples(position + frames // 3)
        assert src.timeline_start == 100.0
        assert src._startup_overlap == overlap
        assert not out[:position].any() and out[position:].max() > 0.5
    finally:
        src.stop()


@pytest.mark.parametrize("valid_adc", [True, False])
@pytest.mark.parametrize("worker_stalled", [True, False])
def test_resumed_packet_uses_native_time_even_after_worker_stall(
    pa, monkeypatch, valid_adc, worker_stalled
):
    clock = StepClock()
    monkeypatch.setattr(system_win, "time", types.SimpleNamespace(monotonic=clock))
    pa.loopbacks[-1] = dict(LOOPBACK, maxInputChannels=1, defaultSampleRate=16000)
    sink, entered, release = Sink(), threading.Event(), threading.Event()

    def capture(block):
        sink(block)
        if not entered.is_set():
            entered.set()
            if worker_stalled:
                assert release.wait(5)

    src = WinLoopbackSource()
    src.timeline_origin = 100.0
    src.start(capture)

    def send_at(arrival, value):
        with clock.cond:
            clock.now = arrival
        timing = (
            {"input_buffer_adc_time": arrival - 0.08, "current_time": arrival} if valid_adc else {}
        )
        signal = np.full(1600, value, dtype=np.float32)
        pa.stream.kw["stream_callback"](signal.tobytes(), len(signal), timing, 0)

    try:
        send_at(100.10, 0.25)
        assert entered.wait(5)
        if not worker_stalled:
            clock.advance_and_wait(1.80)
        send_at(102.381, 0.75)
        release.set()
        audio = sink.wait_samples(38096)
        assert np.flatnonzero(audio > 0.5)[0] == 36496  # 2.281 s after the first native packet
        assert not audio[1600:36496].any()
    finally:
        release.set()
        src.stop()


def test_replay_measured_windows_packet_resumption(pa, monkeypatch):
    """Replay the packet positions on the default Windows device, using synthetic PCM."""
    clock = StepClock()
    monkeypatch.setattr(system_win, "time", types.SimpleNamespace(monotonic=clock))
    pa.loopbacks[-1] = dict(LOOPBACK, maxInputChannels=1, defaultSampleRate=16000)
    src, sink = WinLoopbackSource(), Sink()
    src.timeline_origin = 100.0
    src.start(sink)
    first = 101.922  # first sample = first callback minus 100 ms, WAV index 29152

    def deliver(when, value):
        with clock.cond:
            clock.now = when
        signal = np.full(1600, value, dtype=np.float32)
        times = {"input_buffer_adc_time": when - 0.08, "current_time": when}
        pa.stream.kw["stream_callback"](signal.tobytes(), len(signal), times, 0)

    try:
        for i in range(20):
            deliver(first + 0.1 * i, 0.25)
            sink.wait_samples(1600 * (i + 1))
        # The old timeout filled up to WAV index 92495 at the last poll before resume.
        last_poll = 100.0 + 92495.25 / SAMPLE_RATE
        clock.advance_and_wait(last_poll - clock.now)
        deliver(first + 4.1783502, 0.75)
        with sink.cond:
            assert sink.cond.wait_for(lambda: sink.frames[-1][-1] == 0.75, 5)
            audio = np.concatenate(sink.frames)
        assert src.timeline_start is not None
        prefix = round((src.timeline_start - 100.0) * SAMPLE_RATE)
        assert prefix + np.flatnonzero(audio > 0.5)[0] == 96006
    finally:
        src.stop()


@pytest.mark.parametrize("gap", [0.025, 0.1, 0.2])
def test_short_timestamped_gaps_do_not_need_timeout_silence(pa, monkeypatch, gap):
    clock = StepClock()
    monkeypatch.setattr(system_win, "time", types.SimpleNamespace(monotonic=clock))
    pa.loopbacks[-1] = dict(LOOPBACK, maxInputChannels=1, defaultSampleRate=16000)
    src, sink = WinLoopbackSource(), Sink()
    src.start(sink)
    try:
        for i, when in enumerate((100.1, 100.2 + gap)):
            with clock.cond:
                clock.now = when
            signal = np.full(1600, 0.25 + i / 2, dtype=np.float32)
            times = {"input_buffer_adc_time": when - 0.08, "current_time": when}
            pa.stream.kw["stream_callback"](signal.tobytes(), len(signal), times, 0)
            sink.wait_samples((i + 1) * 1600)
        target = 1600 + round(gap * SAMPLE_RATE)
        audio = sink.wait_samples(target + 1600)
        assert np.flatnonzero(audio > 0.5)[0] == target
    finally:
        src.stop()


@pytest.mark.parametrize("jitter_on_native_clock", [True, False])
def test_contiguous_timestamped_audio_stays_contiguous_when_arrivals_vary(
    pa, monkeypatch, jitter_on_native_clock
):
    clock = StepClock()
    monkeypatch.setattr(system_win, "time", types.SimpleNamespace(monotonic=clock))
    pa.loopbacks[-1] = dict(LOOPBACK, maxInputChannels=1, defaultSampleRate=16000)
    src, sink = WinLoopbackSource(), Sink()
    src.start(sink)
    try:
        for i in range(3):
            on_time = 100.1 + i / 10
            stamp = on_time + (0.019 if jitter_on_native_clock and i == 1 else 0)
            arrival = stamp if jitter_on_native_clock else (100.10, 100.35, 100.36)[i]
            with clock.cond:
                clock.now = arrival
            times = {"input_buffer_adc_time": stamp - 0.08, "current_time": stamp}
            data = np.ones(1600, dtype=np.float32)
            pa.stream.kw["stream_callback"](data.tobytes(), len(data), times, 0)
            sink.wait_samples(1600 * (i + 1))
        assert sink.total == 4800 and np.concatenate(sink.frames).min() == 1.0
    finally:
        src.stop()


def test_missing_adc_callback_jitter_does_not_insert_silence(pa, monkeypatch):
    clock = StepClock()
    monkeypatch.setattr(system_win, "time", types.SimpleNamespace(monotonic=clock))
    pa.loopbacks[-1] = dict(LOOPBACK, maxInputChannels=1, defaultSampleRate=16000)
    src, sink = WinLoopbackSource(), Sink()
    src.start(sink)
    try:
        # A late callback followed by a burst; all buffers contain contiguous audio.
        for i, t in enumerate([100.10, 100.25, 100.30]):
            with clock.cond:
                clock.now = t
            push(pa.stream, np.ones(1600, dtype=np.float32))
            sink.wait_samples((i + 1) * 1600)
    finally:
        src.stop()
    assert sink.total == 4800 and np.concatenate(sink.frames).min() == 1.0


def test_unavailable_timestamps_reuse_the_last_reported_latency():
    clock = system_win._PacketClock()
    for i in range(4):
        now = 100 + i * 0.1
        adc, current = (now - 0.3, now) if i % 2 == 0 else (None, None)
        start, trusted = clock.start(now, 0.1, adc, current)
        assert start == pytest.approx(now - 0.3)
        assert trusted == (i % 2 == 0)


def test_jointly_late_stream_timestamps_insert_the_same_delay_only_once(pa, monkeypatch, caplog):
    clock = StepClock()
    monkeypatch.setattr(system_win, "time", types.SimpleNamespace(monotonic=clock))
    pa.loopbacks[-1] = dict(LOOPBACK, maxInputChannels=1, defaultSampleRate=16000)
    src, sink = WinLoopbackSource(), Sink()
    src.start(sink)
    caplog.set_level("DEBUG", logger="recandcc.capture.system_win")
    try:
        for i, when in enumerate((100.1, 100.25, 100.30, 100.45, 100.50)):
            with clock.cond:
                clock.now = when
            times = {"input_buffer_adc_time": when - 0.08, "current_time": when}
            data = np.ones(1600, dtype=np.float32)
            pa.stream.kw["stream_callback"](data.tobytes(), len(data), times, 0)
            sink.wait_samples((i + 1) * 1600 + (800 if i else 0))
        assert np.sum(np.concatenate(sink.frames) == 0) == 800
        assert "inserted=800 overlap=0 status=0" in caplog.text
        assert "inserted=0 overlap=0 status=0" in caplog.text
    finally:
        src.stop()


@pytest.mark.parametrize("timestamps", [(False, False), (True, False), (False, True)])
def test_fallback_recovers_a_300ms_gap_with_mixed_timestamps(pa, monkeypatch, timestamps):
    clock = StepClock()
    monkeypatch.setattr(system_win, "time", types.SimpleNamespace(monotonic=clock))
    pa.loopbacks[-1] = dict(LOOPBACK, maxInputChannels=1, defaultSampleRate=16000)
    src, sink = WinLoopbackSource(), Sink()
    src.start(sink)
    try:
        for i, when in enumerate((100.10, 100.50)):
            with clock.cond:
                clock.now = when
            data = np.full(1600, 0.25 + i / 2, dtype=np.float32)
            times = {"input_buffer_adc_time": when - 0.08, "current_time": when}
            pa.stream.kw["stream_callback"](
                data.tobytes(), len(data), times if timestamps[i] else {}, 0
            )
            with sink.cond:
                assert sink.cond.wait_for(
                    lambda value=data[-1]: sink.frames and sink.frames[-1][-1] == value, 5
                )
        audio = np.concatenate(sink.frames)
        # The two clock estimates differ by the 20 ms between ADC age and block length.
        assert abs(np.flatnonzero(audio > 0.5)[0] - 6400) <= 320
    finally:
        src.stop()


@pytest.mark.parametrize(
    "api,reported,expected",
    [
        ("Windows WASAPI", 47999.5, "stream_rate=47999.5, default_host_api=Windows WASAPI"),
        ("MME", 48000.25, "stream_rate=48000.25, default_host_api=MME"),
        ("Private endpoint", float("nan"), "stream_rate=unknown, default_host_api=unknown"),
        (None, None, "stream_rate=unknown, default_host_api=unknown"),
    ],
)
def test_windows_mic_start_reports_rates_without_endpoint_names(
    monkeypatch, caplog, api, reported, expected
):
    sd = MagicMock()
    sd.check_input_settings.side_effect = ValueError("unsupported")
    sd.query_devices.return_value = {"default_samplerate": 48000, "name": "Private endpoint"}
    sd.default.hostapi = 4
    if api is None:
        sd.query_hostapis.side_effect = RuntimeError("Private endpoint")
    else:
        sd.query_hostapis.return_value = {"name": api}
    sd.InputStream.return_value.samplerate = reported
    monkeypatch.setitem(sys.modules, "sounddevice", sd)
    monkeypatch.setattr(mic, "sys", types.SimpleNamespace(platform="win32"))
    caplog.set_level("INFO", logger=mic.__name__)
    src = mic.MicSource(device="Private selector")
    src.start(lambda _frames: None)
    try:
        sd.query_hostapis.assert_called_once_with(4)
        assert f"mic started (rate=48000, {expected})" in caplog.messages
        assert "Private" not in caplog.text
    finally:
        src.stop()
    sd.InputStream.return_value.close.assert_called_once_with()


@pytest.mark.parametrize("platform", ["win32", "darwin"])
def test_mic_first_sample_clock_uses_input_block_duration(monkeypatch, platform):
    sd = MagicMock()
    monkeypatch.setitem(sys.modules, "sounddevice", sd)
    monkeypatch.setattr(mic, "sys", types.SimpleNamespace(platform=platform))
    clock = iter([12.1])  # reading the clock again would exhaust it
    monkeypatch.setattr(mic, "time", types.SimpleNamespace(monotonic=lambda: next(clock)))
    src = mic.MicSource()
    src.timeline_origin = 10.0
    src.start(lambda _frames: None)
    try:
        callback = sd.InputStream.call_args.kwargs["callback"]
        frames = np.zeros((SAMPLE_RATE // 10, 1), dtype=np.float32)
        callback(frames, len(frames), None, None)
        callback(frames, len(frames), None, None)
        assert src.timeline_start == (pytest.approx(12.0) if platform == "win32" else None)
    finally:
        src.stop()


@pytest.mark.slow
@pytest.mark.parametrize("audible", [True, False])
def test_mic_and_output_against_absolute_schedule(tmp_path, monkeypatch, caplog, audible):
    """Simulate ten minutes between markers, including an acoustically isolated headset."""
    import soundfile as sf

    from recandcc.capture.base import AudioSource
    from recandcc.config import Config
    from recandcc.models import Track, TriggerKind
    from recandcc.recorder import Recorder

    class Playback(AudioSource):
        supplies_capture_clock = True

        def start(self, on_frames):
            self.timeline_start = self.timeline_origin
            self.push = on_frames

        def stop(self):
            pass

    def signal(rate, markers):
        # A marker occupies one 20 ms bin. Build only one second at a time.
        block = np.zeros(rate, np.float32)
        tone = 0.5 * np.sin(2 * np.pi * 784 * np.arange(rate // 50) / rate)
        for ms in markers:
            i = ms * rate // 1000
            block[i : i + len(tone)] = tone
        return block

    out = Playback()
    sd = MagicMock()
    sd.check_input_settings.side_effect = ValueError("use fallback")
    sd.query_devices.return_value = {"default_samplerate": 48000}
    sd.query_hostapis.return_value = {"name": "MME"}
    sd.InputStream.return_value.samplerate = 48000
    sd.InputStream.return_value.latency = 0.1
    monkeypatch.setitem(sys.modules, "sounddevice", sd)
    monkeypatch.setattr(
        mic, "time", types.SimpleNamespace(monotonic=lambda: out.timeline_origin + 0.4)
    )
    monkeypatch.setattr(mic, "sys", types.SimpleNamespace(platform="win32"))
    caplog.set_level("INFO", logger=mic.__name__)
    rec = Recorder(Config(output_dir=tmp_path), mic.MicSource, lambda: out)
    ready = threading.Condition()
    received = 0

    def progress(track, start, frames):
        nonlocal received
        if track == Track.ME:
            with ready:
                received = start + len(frames)
                ready.notify()

    rec.add_listener(progress)
    session = rec.start(TriggerKind.MANUAL, record_mic=True)
    try:
        callback = sd.InputStream.call_args.kwargs["callback"]
        # Both sources run from the same origin. The first mic block arrives at 400 ms.
        for sec in range(605):
            out.push(signal(SAMPLE_RATE, {3: [60], 603: [100]}.get(sec, [])))
            markers = {3: [180], 603: [240]}.get(sec, []) if audible else []
            blocks = signal(48000, markers).reshape(10, 4800, 1)
            for block in blocks[3 if sec == 0 else 0 :]:
                callback(block, len(block), None, None)
            if sec % 10 == 9:  # Pace the fixture, never the callback or the writer.
                with ready:
                    assert ready.wait_for(lambda s=sec: received >= (s + 1) * SAMPLE_RATE, 5)
    finally:
        rec.stop()
    assert "mic started (rate=48000, stream_rate=48000, default_host_api=MME)" in caplog.messages
    assert rec.last_dropped == {Track.ME: 0, Track.OTHERS: 0}

    def offsets(name):
        with sf.SoundFile(session.directory / name) as wav:
            assert wav.samplerate == SAMPLE_RATE and wav.channels == 1
            for sec in (3, 603):
                wav.seek((sec - 1) * SAMPLE_RATE)
                bins = wav.read(2 * SAMPLE_RATE).reshape(100, -1)
                hits = np.flatnonzero(np.mean(bins**2, axis=1) > 0.05)
                assert len(hits) <= 1
                yield int(hits[0]) * 20 - 1000 if len(hits) else None

    me, others = list(offsets("me.wav")), list(offsets("others.wav"))
    assert others == [60, 100]
    assert me == ([180, 240] if audible else [None, None])
    if audible:
        assert [o - m for o, m in zip(others, me, strict=True)] == [-120, -140]


# ------------------------------------------------------------------ lifecycle
def test_start_is_idempotent_and_stop_releases_everything(pa):
    src = WinLoopbackSource()
    src.stop()  # stop before start is a no-op
    assert pa.instances == []
    src.start(Sink())
    stream, worker = pa.stream, src._worker
    src.start(Sink())  # already running: no second device
    assert len(pa.instances) == 1 and pa.stream is stream
    src.stop()
    stream.stop_stream.assert_called_once()
    stream.close.assert_called_once()
    assert pa.instances[0].terminated
    assert not worker.is_alive()
    src.stop()  # second stop is a no-op
    src.start(Sink())  # and it can be restarted
    assert len(pa.instances) == 2 and pa.stream is not stream
    src.stop()


@pytest.mark.parametrize(
    "failing, message",
    [
        (("stop_stream",), "stopping loopback stream failed"),
        (("close",), "closing loopback stream failed"),
        (("stop_stream", "close"), "closing loopback stream failed"),
    ],
)
def test_stream_errors_on_stop_are_logged_and_cleanup_continues(pa, caplog, failing, message):
    pa.failing = failing
    src = WinLoopbackSource()
    src.start(Sink())
    worker = src._worker
    src.stop()  # does not raise
    assert message in caplog.text
    pa.stream.close.assert_called_once()  # attempted even when stop_stream() raised
    assert pa.instances[0].terminated and not worker.is_alive()


def test_open_failure_cleans_up_and_reraises(pa):
    pa.open_error = OSError("Invalid sample rate")
    src = WinLoopbackSource()
    with pytest.raises(OSError, match="Invalid sample rate"):
        src.start(Sink())
    assert pa.instances[0].terminated and src._stream is None
    src._worker.join(timeout=5)
    assert not src._worker.is_alive()  # the worker was told to exit
    pa.open_error = None
    pa.loopbacks = []
    with pytest.raises(RuntimeError, match="No WASAPI loopback device"):
        src.start(Sink())
    assert pa.instances[1].terminated
