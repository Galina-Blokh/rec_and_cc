"""Stories: US-01, US-02, US-06, US-07, US-08, US-13, US-18."""

import stat
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from recandcc import recorder as recmod
from recandcc.capture.base import AudioSource
from recandcc.capture.mic import StreamResampler
from recandcc.config import Config
from recandcc.models import SAMPLE_RATE, AppTarget, SessionInfo, Track, TriggerKind
from recandcc.recorder import Recorder, dbfs, make_private_dir, should_record_mic, slugify


class FakeSource(AudioSource):
    """Pushes pre-generated frames from a background thread, as fast as possible."""

    def __init__(self, signal: np.ndarray, block: int = 1600, fail: bool = False):
        self.signal = signal.astype(np.float32)
        self.block = block
        self.fail = fail
        self.started = threading.Event()
        self.done = threading.Event()
        self.stopped = False
        self._thread = None

    def start(self, on_frames):
        if self.fail:
            raise RuntimeError("no permission")

        def run():
            for i in range(0, len(self.signal), self.block):
                if self.stopped:
                    break
                on_frames(self.signal[i : i + self.block])
            self.done.set()

        self._thread = threading.Thread(target=run, daemon=True)
        self._thread.start()

    def stop(self):
        self.stopped = True
        if self._thread:
            self._thread.join()


def sine(seconds, freq=440.0, amp=0.5):
    t = np.arange(int(seconds * SAMPLE_RATE)) / SAMPLE_RATE
    return amp * np.sin(2 * np.pi * freq * t)


@pytest.fixture
def cfg(tmp_path):
    c = Config(output_dir=tmp_path / "out")
    return c


def make(cfg, sys_signal, mic_signal=None, **kw):
    sources = {}

    def sysf():
        sources["sys"] = FakeSource(sys_signal)
        return sources["sys"]

    def micf():
        sources["mic"] = FakeSource(mic_signal if mic_signal is not None else sine(1))
        return sources["mic"]

    return Recorder(cfg, mic_factory=micf, system_factory=sysf, **kw), sources


@pytest.mark.parametrize(
    ("delay", "has_clock"), [(0, True), (SAMPLE_RATE // 2, True), (SAMPLE_RATE // 2, False)]
)
def test_startup_clock_keeps_both_wavs_and_listeners_aligned(cfg, delay, has_clock):
    # The same physical pulses reach a loopback stream and a mic which opens later.
    class ManualSource(AudioSource):
        def start(self, on_frames):
            self.deliver = on_frames

        def stop(self):
            pass

    timeline = np.zeros(4 * SAMPLE_RATE, dtype=np.float32)
    timeline[[SAMPLE_RATE, 3 * SAMPLE_RATE]] = 0.5
    loopback, mic = ManualSource(), ManualSource()
    loopback.supplies_capture_clock = has_clock
    rec = Recorder(cfg, system_factory=lambda: loopback, mic_factory=lambda: mic, clock=lambda: 10)
    live, replay = [], []
    rec.add_listener(lambda tr, start, _block: live.append((tr, start)))
    session = rec.start(TriggerKind.CALL)
    origin = loopback.timeline_origin or 10.0
    loopback.timeline_start = origin
    mic.timeline_start = origin + delay / SAMPLE_RATE
    mic.deliver(timeline[delay:])  # loopback produces its first silence-fill block later
    loopback.deliver(timeline[: SAMPLE_RATE // 2])
    loopback.deliver(timeline[SAMPLE_RATE // 2 :])
    rec.add_listener(lambda tr, start, _block: replay.append((tr, start)))
    assert rec.stop() is not None
    pad = delay if has_clock else 0
    for events in (live, replay):
        assert min(pos for tr, pos in events if tr == Track.ME) == pad
        assert min(pos for tr, pos in events if tr == Track.OTHERS) == 0
    for name in ("me.wav", "others.wav"):
        data, rate = sf.read(session.directory / name)
        shift = delay - pad if name == "me.wav" else 0
        assert rate == SAMPLE_RATE and len(data) == len(timeline) - shift
        assert np.array_equal(np.flatnonzero(data), [SAMPLE_RATE - shift, 3 * SAMPLE_RATE - shift])


def test_records_both_tracks_for_call(cfg):
    sig = np.concatenate([sine(2), np.zeros(2 * SAMPLE_RATE)])
    rec, src = make(cfg, sig, sine(4, 300, 0.3))
    s = rec.start(TriggerKind.CALL, "zoom.us")
    assert rec.is_recording
    src["sys"].done.wait(5)
    src["mic"].done.wait(5)
    out = rec.stop()
    assert out is not None and out.ended_at is not None
    assert out.tracks == {Track.OTHERS: "others.wav", Track.ME: "me.wav"}
    d = out.directory
    assert d.parent.parent == cfg.output_dir
    assert d.name.endswith("_zoom-us")
    data, sr = sf.read(d / "others.wav")
    assert sr == SAMPLE_RATE
    assert sf.info(str(d / "others.wav")).subtype == "PCM_16"
    assert len(data) == len(sig)
    assert np.allclose(data[:1000], sig[:1000], atol=1e-3)
    loaded = SessionInfo.load(d)
    assert loaded.id == s.id and loaded.ended_at is not None
    assert rec.silent_tracks() == []
    assert not rec.is_recording


def test_media_skips_mic_by_policy(cfg):
    rec, src = make(cfg, sine(4))
    rec.start(TriggerKind.MEDIA, "Google Chrome")
    src["sys"].done.wait(5)
    out = rec.stop()
    assert "mic" not in src
    assert out.tracks == {Track.OTHERS: "others.wav"}
    assert not (out.directory / "me.wav").exists()


def test_record_mic_override(cfg):
    rec, src = make(cfg, sine(4), sine(4))
    rec.start(TriggerKind.CALL, "x", record_mic=False)
    src["sys"].done.wait(5)
    assert rec.stop().tracks == {Track.OTHERS: "others.wav"}


def test_discard_short_session(cfg):
    rec, src = make(cfg, sine(1))
    s = rec.start(TriggerKind.MANUAL)
    src["sys"].done.wait(5)
    assert rec.stop() is None
    assert not s.directory.exists()


def test_stop_when_idle_returns_none(cfg):
    rec, _ = make(cfg, sine(1))
    assert rec.stop() is None


def test_silence_tracking(cfg):
    clock = [100.0]
    sig = np.concatenate([sine(1), np.zeros(4 * SAMPLE_RATE)])
    rec, src = make(cfg, sig, clock=lambda: clock[0])
    rec.start(TriggerKind.MEDIA, "x")
    src["sys"].done.wait(5)
    time.sleep(0.05)
    clock[0] = 130.0
    # the last loud frame was observed at t=100 -> 30 s of silence
    assert rec.seconds_since_sound() == pytest.approx(30.0)
    assert rec.levels()[Track.OTHERS] < -100
    rec.stop()


def test_digital_silence_detected(cfg):
    rec, src = make(cfg, np.zeros(4 * SAMPLE_RATE))
    rec.start(TriggerKind.MEDIA, "x")
    src["sys"].done.wait(5)
    rec.stop()
    assert rec.silent_tracks() == [Track.OTHERS]


def test_failing_source_is_skipped(cfg):
    def bad():
        return FakeSource(sine(1), fail=True)

    good = FakeSource(sine(4))
    rec = Recorder(cfg, mic_factory=bad, system_factory=lambda: good)
    s = rec.start(TriggerKind.CALL, "zoom")
    assert s.tracks == {Track.OTHERS: "others.wav"}
    good.done.wait(5)
    assert rec.stop() is not None

    rec2 = Recorder(cfg, mic_factory=bad, system_factory=bad)
    with pytest.raises(RuntimeError):
        rec2.start(TriggerKind.CALL, "zoom")
    assert not rec2.is_recording


def test_unique_dirs_and_double_start(cfg):
    rec, src = make(cfg, sine(4))
    a = rec.start(TriggerKind.MEDIA, "x")
    with pytest.raises(RuntimeError):
        rec.start(TriggerKind.MEDIA, "x")
    src["sys"].done.wait(5)
    rec.stop()
    b = rec.start(TriggerKind.MEDIA, "x")
    src["sys"].done.wait(5)
    rec.stop()
    assert a.directory != b.directory and a.id != b.id


def test_helpers():
    assert slugify("zoom.us") == "zoom-us"
    assert slugify(None, "manual") == "manual"
    assert dbfs(np.zeros(10)) == -120.0
    assert dbfs(np.ones(10)) == pytest.approx(0.0)
    assert should_record_mic("calls", TriggerKind.CALL)
    assert should_record_mic("calls", TriggerKind.MANUAL)
    assert not should_record_mic("calls", TriggerKind.MEDIA)
    assert should_record_mic("always", TriggerKind.MEDIA)
    assert not should_record_mic("never", TriggerKind.CALL)


@pytest.mark.parametrize("src_rate", [48000, 44100, 16000, 8000])
def test_resampler_chunked(src_rate):
    t = np.arange(src_rate * 2) / src_rate
    x = (0.5 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    r = StreamResampler(src_rate)
    out = np.concatenate([r.process(x[i : i + 4410]) for i in range(0, len(x), 4410)])
    assert abs(len(out) - 2 * SAMPLE_RATE) <= 2
    # dominant frequency preserved
    spec = np.abs(np.fft.rfft(out[1000:17000]))
    freq = np.argmax(spec) * SAMPLE_RATE / 16000
    assert abs(freq - 440) < 5
    # high frequency above new Nyquist is attenuated when downsampling
    if src_rate > SAMPLE_RATE:
        hi = (0.5 * np.sin(2 * np.pi * 12000 * t)).astype(np.float32)
        r2 = StreamResampler(src_rate)
        o2 = np.concatenate([r2.process(hi[i : i + 4410]) for i in range(0, len(hi), 4410)])
        assert np.sqrt(np.mean(o2[2000:] ** 2)) < 0.05


def test_upgrade_media_to_call_adds_aligned_mic(cfg):
    rec, src = make(cfg, sine(3), sine(1, 300, 0.3))
    rec.start(TriggerKind.MEDIA, "Google Chrome")
    src["sys"].done.wait(5)
    assert "mic" not in src
    assert rec.upgrade_to_call("zoom.us") is True
    src["mic"].done.wait(5)
    out = rec.stop()
    assert out.trigger_kind == TriggerKind.CALL and out.trigger_app == "zoom.us"
    assert out.tracks == {Track.OTHERS: "others.wav", Track.ME: "me.wav"}
    me, _ = sf.read(out.directory / "me.wav")
    # Mic joined after 3 s of system audio: padded with 3 s of silence, then 1 s of mic.
    assert len(me) == 4 * SAMPLE_RATE
    assert np.all(me[: 3 * SAMPLE_RATE] == 0)
    assert np.abs(me[3 * SAMPLE_RATE :]).max() > 0.2
    assert SessionInfo.load(out.directory).trigger_kind == TriggerKind.CALL


def test_upgrade_is_noop_for_calls_and_idle(cfg):
    rec, src = make(cfg, sine(4), sine(4))
    assert rec.upgrade_to_call("zoom.us") is False
    rec.start(TriggerKind.CALL, "zoom.us")
    assert rec.upgrade_to_call("zoom.us") is False
    rec.stop()


def test_upgrade_respects_never_policy(cfg):
    cfg.detection.record_mic = "never"
    rec, src = make(cfg, sine(4))
    rec.start(TriggerKind.MEDIA, "Google Chrome")
    assert rec.upgrade_to_call("zoom.us") is True
    src["sys"].done.wait(5)
    assert rec.stop().tracks == {Track.OTHERS: "others.wav"}
    assert "mic" not in src


# --- frame tap (live transcription) ----------------------------------------------------
class Tap:
    def __init__(self):
        self.got: dict[Track, list[tuple[int, np.ndarray]]] = {}
        self.lock = threading.Lock()

    def __call__(self, track, start, frames):
        with self.lock:
            self.got.setdefault(track, []).append((start, frames))

    def audio(self, track) -> tuple[int, np.ndarray]:
        blocks = self.got[track]
        for (s0, b0), (s1, _) in zip(blocks, blocks[1:], strict=False):
            assert s1 == s0 + len(b0)  # contiguous, in order
        return blocks[0][0], np.concatenate([b for _, b in blocks])


def test_listener_gets_all_frames_with_positions(cfg):
    sig = sine(4)
    rec, src = make(cfg, sig)
    rec.start(TriggerKind.MEDIA, "Google Chrome")
    src["sys"].done.wait(5)
    tap = Tap()
    rec.add_listener(tap)  # added late: the recent audio is replayed
    out = rec.stop()
    start, audio = tap.audio(Track.OTHERS)
    assert start == 0 and np.allclose(audio, sig, atol=1e-6)
    wav, _ = sf.read(out.directory / "others.wav")
    assert len(wav) == len(audio)


def test_listener_mic_joining_mid_session_starts_at_padding(cfg):
    rec, src = make(cfg, sine(3), sine(1, 300, 0.3))
    tap = Tap()
    rec.start(TriggerKind.MEDIA, "Google Chrome")
    rec.add_listener(tap)
    src["sys"].done.wait(5)
    rec.upgrade_to_call("zoom.us")
    src["mic"].done.wait(5)
    rec.stop()
    start, audio = tap.audio(Track.ME)
    assert start == 3 * SAMPLE_RATE and len(audio) == SAMPLE_RATE
    assert tap.audio(Track.OTHERS)[0] == 0


def test_listeners_are_per_session_and_errors_contained(cfg):
    rec, src = make(cfg, sine(1))
    rec.start(TriggerKind.MANUAL)

    def bad(*_):
        raise RuntimeError("boom")

    rec.add_listener(bad)
    src["sys"].done.wait(5)
    tap = Tap()
    rec.add_listener(tap)
    rec.stop()  # still records fine
    assert tap.got
    rec.min_session_s = 0
    rec.start(TriggerKind.MANUAL)
    src["sys"].done.wait(5)
    rec.stop()
    assert sum(len(b) for _, b in tap.got[Track.OTHERS]) == SAMPLE_RATE  # nothing new


def test_replay_buffer_is_bounded(cfg):
    rec, src = make(cfg, sine(15))
    rec.start(TriggerKind.MEDIA, "x")
    src["sys"].done.wait(5)
    tap = Tap()
    rec.add_listener(tap)
    rec.stop()
    start, audio = tap.audio(Track.OTHERS)
    assert recmod.REPLAY_SECONDS * SAMPLE_RATE <= len(audio) < 11 * SAMPLE_RATE
    assert start + len(audio) == 15 * SAMPLE_RATE


def _mode(p):
    return stat.S_IMODE(p.stat().st_mode)


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX permissions")
def test_session_folders_are_owner_only(cfg):
    rec, src = make(cfg, sine(4))
    s = rec.start(TriggerKind.MANUAL)
    src["sys"].done.wait(5)
    rec.stop()
    d = s.directory
    assert d.parent.parent == cfg.output_dir
    for p in (cfg.output_dir, d.parent, d):
        assert _mode(p) == 0o700, p


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX permissions")
def test_make_private_dir_creates_parents_and_keeps_existing(tmp_path):
    shared = tmp_path / "shared"
    shared.mkdir(mode=0o755)
    shared.chmod(0o755)
    make_private_dir(shared)
    assert _mode(shared) == 0o755  # an existing folder keeps its permissions
    deep = shared / "a" / "b"
    make_private_dir(deep)
    assert _mode(shared / "a") == 0o700 and _mode(deep) == 0o700


def test_make_private_dir_rejects_a_file_in_the_way(tmp_path):
    blocker = tmp_path / "out"
    blocker.write_text("not a folder")
    with pytest.raises(FileExistsError):
        make_private_dir(blocker)


@pytest.mark.parametrize(
    "status",
    ["app", "held", "slow_mic", "all", "pending", "start_error", "confirm_error", "overflow"],
)
def test_confirmed_start_keeps_early_frames_and_failed_start_reuses_the_timeline(
    cfg, status, caplog
):
    events, origins = [], []
    caplog.set_level("INFO", logger="recandcc.recorder")
    held_blocks = {"held": 5, "slow_mic": 12}.get(status, 0)
    expects_app = status == "app" or bool(held_blocks)

    class Source(AudioSource):
        supplies_capture_clock = True

        def __init__(self, name, value):
            self.name, self.value = name, value
            self.needs_scope_confirmation = name == "candidate"
            self.scope = "app" if self.needs_scope_confirmation else "all"

        def start(self, on_frames):
            self.send = on_frames
            events.append(self.name)
            origins.append(self.timeline_origin)
            self.timeline_start = self.timeline_origin + 0.025
            size = 160
            if self.needs_scope_confirmation and status == "overflow":
                size = int((recmod.SCOPE_HOLD_S + 1) * SAMPLE_RATE)
            if self.needs_scope_confirmation and held_blocks:
                for _ in range(held_blocks):
                    on_frames(np.full(SAMPLE_RATE // 2, self.value, dtype=np.float32))
            else:
                on_frames(np.full(size, self.value, dtype=np.float32))
            if self.needs_scope_confirmation and status == "start_error":
                raise OSError("busy")

        def confirmed_scope(self, timeout):
            events.append("confirm")
            if status == "confirm_error":
                raise OSError("unavailable")
            return "app" if expects_app else status

        def diagnostics(self):
            return {"attempts": 1} if self.needs_scope_confirmation else {}

        def stop(self):
            if self.needs_scope_confirmation and not expects_app:
                # The failed generation emits once while stop joins its converter.
                late = threading.Thread(target=self.send, args=(np.ones(160, dtype=np.float32),))
                late.start()
                late.join(1)
                events.append("stop-blocked" if late.is_alive() else "stopped")

    cfg.detection.system_audio_scope = "app"
    candidate, global_source, mic = (
        Source("candidate", 0.75),
        Source("global", 0.25),
        Source("mic", 0.5),
    )
    rec = Recorder(
        cfg,
        system_factory=lambda target=None: candidate if target else global_source,
        mic_factory=lambda: mic,
        min_session_s=0,
    )
    session = rec.start(
        TriggerKind.CALL, "Browser", target=AppTarget(("browser",), (20,)), record_mic=True
    )
    notice = rec.scope_notice()
    assert rec.scope_notice() is None
    rec.stop()
    assert len(set(origins)) == 1 and origins[0] is not None
    metrics = session.metrics["recording"]
    assert metrics["process_loopback"]["attempts"] == 1
    assert metrics["writer_backlog_max_s"]["others"] <= 0.2
    for label in ("me", "others"):
        assert f"Windows {label} startup padding: 400 frames" in caplog.text
    assert events[:2] == ["candidate", "mic"]
    if expects_app:
        assert events == ["candidate", "mic", "confirm"] and notice is None
    else:
        assert events[-2:] == ["stopped", "global"] and notice[0] == "Recording all system audio"
    for track, value in [
        (Track.OTHERS, 0.75 if expects_app else 0.25),
        (Track.ME, 0.5),
    ]:
        audio, rate = sf.read(session.directory / session.tracks[track])
        length = 400 + (
            held_blocks * SAMPLE_RATE // 2 if held_blocks and track == Track.OTHERS else 160
        )
        assert rate == SAMPLE_RATE and len(audio) == length
        assert np.all(audio[:400] == 0)
        assert np.allclose(audio[400:], value, atol=1 / 32768)


def test_make_private_dir_stops_at_a_missing_root(monkeypatch, tmp_path):
    # A missing drive / UNC share: the root is its own parent and never becomes a directory.
    monkeypatch.setattr(Path, "is_dir", lambda self: False)
    with pytest.raises(FileNotFoundError):
        make_private_dir(tmp_path / "out")


# --- per-app system audio (US-08) --------------------------------------------------------
ZOOM_TARGET = AppTarget(("us.zoom",), (10, 11))


def test_failed_app_and_failed_fallback_keep_only_the_available_mic(cfg):
    candidate = FakeSource(sine(1), fail=True)
    candidate.scope = "app"
    candidate.needs_scope_confirmation = candidate.supplies_capture_clock = True
    global_source = FakeSource(sine(1), fail=True)
    cfg.detection.system_audio_scope = "app"
    rec = Recorder(
        cfg,
        system_factory=lambda target=None: candidate if target else global_source,
        mic_factory=lambda: FakeSource(sine(1)),
        min_session_s=0,
    )
    session = rec.start(
        TriggerKind.CALL, "Browser", target=AppTarget(("browser",), (20,)), record_mic=True
    )
    assert rec.scope_notice()[0] == "System audio unavailable"
    assert rec.scope_notice() is None
    rec.stop()
    assert set(session.tracks) == {Track.ME}
    assert candidate.stopped and global_source.stopped
    assert not (session.directory / "others.wav").exists()


class TargetSource(FakeSource):
    def __init__(self, target=None):
        super().__init__(sine(1))
        self.target, self.added = target, []
        self.scope = "app" if target else "all"

    def add_target(self, target):
        self.added.append(target)
        return True


@pytest.mark.parametrize("outcome", ["same_tree", "global", "target_error", "global_failure"])
def test_media_to_call_preserves_effective_scope_and_discarded_generation(cfg, outcome):
    class SwitchSource(AudioSource):
        def __init__(self, scope):
            self.scope = scope
            self.needs_scope_confirmation = self.supplies_capture_clock = scope == "app"
            self.closed = False

        def start(self, send):
            self.send = send
            if self.scope == "all":
                assert self.timeline_origin is None
                send(np.ones(50, dtype=np.float32))
                if outcome == "global_failure":
                    raise OSError("Global start failed")
            else:
                send(np.full(50, 0.25, dtype=np.float32))

        def stop(self):
            self.closed = True

        def add_target(self, _):
            if outcome == "target_error":
                raise OSError("unavailable")
            return outcome == "same_tree"

        def diagnostics(self):
            return {"interruptions": 2} if self.scope == "app" else {}

    cfg.detection.system_audio_scope = "app"
    cfg.detection.record_mic = "never"
    original, replacement = SwitchSource("app"), SwitchSource("all")
    replacement.timeline_origin = 1.0
    rec = Recorder(
        cfg,
        system_factory=lambda target=None: original if target else replacement,
        min_session_s=0,
        clock=lambda: 10.0,
    )
    rec.start(TriggerKind.MEDIA, "Browser", target=AppTarget(("browser",), (20,)))
    assert rec.upgrade_to_call("Meeting", AppTarget(("meeting",), (30,)))
    notice = rec.scope_notice()
    assert rec.scope_notice() is None
    if outcome == "same_tree":
        assert notice is None and not original.closed
        original.send(np.full(50, 0.5, dtype=np.float32))
    elif outcome in {"global", "target_error"}:
        assert notice[0] == "Recording all system audio" and original.closed
        original.send(np.ones(50, dtype=np.float32))  # stale even if stop timed out
        replacement.send(np.full(50, 0.5, dtype=np.float32))
    else:
        assert notice[0] == "Call audio unavailable" and replacement.closed and not original.closed
        replacement.send(np.ones(50, dtype=np.float32))
        original.send(np.full(50, 0.5, dtype=np.float32))
    session = rec.stop()
    counts = session.metrics["recording"]
    assert counts["system_audio_scope"] == (
        "app→all" if outcome in {"global", "target_error"} else "app"
    )
    assert counts["process_loopback"] == {"interruptions": 2}
    wav, _ = sf.read(session.directory / "others.wav")
    assert np.allclose(wav, np.repeat([0.25, 0.5], 50), atol=1 / 32768)


def _target_recorder(cfg, fail_per_app=False):
    made = []

    def sysf(*args):
        if args and fail_per_app:
            raise RuntimeError("old helper")
        made.append(TargetSource(*args))
        return made[-1]

    mic = lambda: FakeSource(sine(1))  # noqa: E731
    return Recorder(cfg, mic_factory=mic, system_factory=sysf, min_session_s=0.5), made


@pytest.mark.parametrize(
    ("scope", "target", "expected"),
    [
        ("app", ZOOM_TARGET, ZOOM_TARGET),
        ("all", ZOOM_TARGET, None),  # the default: everything the Mac plays
        ("app", None, None),  # manual session: no app to follow
        ("app", AppTarget(), None),  # no processes, no pattern
    ],
)
def test_system_source_gets_the_target_only_in_app_scope(cfg, scope, target, expected):
    cfg.detection.system_audio_scope = scope
    rec, made = _target_recorder(cfg)
    rec.start(TriggerKind.CALL, "zoom.us", target=target)
    made[0].done.wait(5)
    s = rec.stop()
    assert [m.target for m in made] == [expected]
    # The session records what was actually captured: the source's effective scope.
    assert s.metrics["recording"]["system_audio_scope"] == ("app" if expected else "all")


def test_per_app_source_failure_falls_back_to_all_system_audio(cfg):
    cfg.detection.system_audio_scope = "app"
    rec, made = _target_recorder(cfg, fail_per_app=True)
    s = rec.start(TriggerKind.CALL, "zoom.us", target=ZOOM_TARGET)
    assert [m.target for m in made] == [None] and Track.OTHERS in s.tracks
    rec.stop()


def test_upgrade_extends_a_per_app_tap_to_the_call_app(cfg):
    cfg.detection.system_audio_scope = "app"
    rec, made = _target_recorder(cfg)
    rec.start(TriggerKind.MEDIA, "Google Chrome", target=AppTarget(("com.google.chrome",)))
    assert rec.upgrade_to_call("zoom.us", target=ZOOM_TARGET) is True
    rec.stop()
    assert made[0].added == [ZOOM_TARGET]


def test_facetime_uses_the_global_tap_and_upgrades_add_its_daemon(cfg):
    """FaceTime's call audio comes from avconferenced, not FaceTime.app."""
    cfg.detection.system_audio_scope = "app"
    facetime = AppTarget(("com.apple.facetime",), (30,))
    rec, made = _target_recorder(cfg)
    rec.start(TriggerKind.CALL, "FaceTime", target=facetime)
    rec.stop()
    assert made[0].target is None
    rec.start(TriggerKind.MEDIA, "Google Chrome", target=AppTarget(("com.google.chrome",)))
    rec.upgrade_to_call("FaceTime", target=facetime)
    rec.stop()
    assert made[1].added == [AppTarget(("com.apple.facetime", "avconferenced"), (30,))]


# ---- stalled disk: bounded writer backlog, bounded finish() -------------------------------
@pytest.fixture
def stalled_disk(monkeypatch):
    """Writes to a new WAV block until the returned Event is set; short limits for speed."""
    gate = threading.Event()

    class GatedSoundFile(sf.SoundFile):
        def write(self, data):
            gate.wait(10)  # bounded so a broken test can't hang CI
            return super().write(data)

    monkeypatch.setattr(recmod.sf, "SoundFile", GatedSoundFile)
    monkeypatch.setattr(recmod, "WRITER_BACKLOG_S", 0.5)  # 8000 samples = 5 blocks of 1600
    monkeypatch.setattr(recmod, "REPLAY_SECONDS", 0.5)  # the bound is at least the replay
    monkeypatch.setattr(recmod, "FINISH_TIMEOUT_S", 0.1)
    monkeypatch.setattr(recmod, "FINISH_TIMEOUT_PER_BACKLOG_S", 0.0)
    monkeypatch.setattr(recmod, "FINISH_TIMEOUT_MAX_S", 0.2)
    yield gate
    gate.set()


def _drained(w):
    deadline = time.monotonic() + 5
    while w._queued_out < w._queued_in and time.monotonic() < deadline:
        time.sleep(0.01)
    return w._queued_out == w._queued_in


def test_stalled_writer_drops_beyond_the_bound_and_pads_with_silence(cfg, stalled_disk, caplog):
    sig = sine(3)
    rec, src = make(cfg, sig)
    rec.start(TriggerKind.MEDIA, "Music")
    assert src["sys"].done.wait(5)  # the producer never blocked on the stuck writer
    w = rec._writers[0]
    assert w._queued_in == 8000  # the backlog stopped at the bound ...
    assert w.dropped_frames == len(sig) - 8000  # ... and every later sample is counted

    stalled_disk.set()  # the disk recovers
    assert _drained(w)
    drops = [r for r in caplog.records if "new audio was dropped" in r.getMessage()]
    assert len(drops) == 1 and drops[0].levelname == "WARNING"
    assert drops[0].threadName == "writer-others"  # never logged on the capture thread
    w.on_frames(np.full(1600, 0.25, dtype=np.float32))  # the gap is queued before this block
    out = rec.stop()
    assert out is not None and not w.abandoned
    data, _ = sf.read(out.directory / "others.wav")
    assert len(data) == len(sig) + 1600  # same timeline length: the tracks stay aligned
    assert np.allclose(data[:8000], sig[:8000], atol=1e-3)
    assert np.all(data[8000 : len(sig)] == 0)
    assert np.allclose(data[len(sig) :], 0.25, atol=1e-3)
    assert any("2.5s of audio dropped" in r.getMessage() for r in caplog.records)


def test_finish_returns_while_the_writer_is_stuck_and_it_completes_later(cfg, stalled_disk):
    sig = sine(1)
    rec, src = make(cfg, sig)
    rec.start(TriggerKind.MEDIA, "Music")
    assert src["sys"].done.wait(5)
    w = rec._writers[0]
    w.source.stop()
    t0 = time.monotonic()
    assert w.finish() is False  # gave up waiting instead of freezing the caller
    assert time.monotonic() - t0 < 2
    assert w.abandoned and w.thread.is_alive() and not w._file.closed

    stalled_disk.set()
    w.thread.join(5)
    assert not w.thread.is_alive() and w._file.closed  # the writer closed the file itself
    data, _ = sf.read(w.path)
    assert len(data) == len(sig)  # full length: the bound kept 8000, the rest is silence
    assert np.allclose(data[:8000], sig[:8000], atol=1e-3)
    assert rec.stop() is not None  # finish() again only waits; abandoned: kept


def test_stop_keeps_a_session_whose_writer_is_stuck_from_the_start(cfg, stalled_disk):
    sig = sine(3)
    rec, src = make(cfg, sig, min_session_s=2.0)
    rec.start(TriggerKind.MEDIA, "Music")
    assert src["sys"].done.wait(5)
    w = rec._writers[0]
    t0 = time.monotonic()
    out = rec.stop()  # nothing written yet: frames_written alone would discard it as short
    assert time.monotonic() - t0 < 2 and w.abandoned
    assert out is not None and out.tracks == {Track.OTHERS: "others.wav"}
    assert out.metrics["recording"]["audio_s"] == 3.0  # the full timeline, still to come
    assert (out.directory / "others.wav").exists()

    stalled_disk.set()
    w.thread.join(5)
    data, _ = sf.read(out.directory / "others.wav")
    assert len(data) == len(sig)


def test_dropping_continues_until_the_backlog_falls_to_the_low_water_mark(cfg, stalled_disk):
    rec, src = make(cfg, sine(0.5), min_session_s=0)  # exactly the bound: no drop yet
    rec.start(TriggerKind.MEDIA, "Music")
    assert src["sys"].done.wait(5)
    w = rec._writers[0]
    block = np.full(1600, 0.25, dtype=np.float32)
    w.on_frames(block)  # over the bound: dropping starts
    w._queued_out = 2000  # the writer caught up a little: 6000 queued, the block would fit
    w.on_frames(block)
    assert w.dropped_frames == 3200  # still dropping: one gap, not every other block
    w._queued_out = 4000  # half the bound (the low-water mark here)
    w.on_frames(block)
    assert w.dropped_frames == 3200 and w._queued_in == 9600  # resumed
    w._queued_out = 0  # (the writer, still blocked, has written nothing)
    stalled_disk.set()
    out = rec.stop()
    assert out is not None
    data, _ = sf.read(out.directory / "others.wav")
    assert len(data) == 8000 + 3 * 1600
    assert np.all(data[8000:11200] == 0)  # one contiguous gap
    assert np.allclose(data[11200:], 0.25, atol=1e-3)


def test_frames_after_the_sentinel_are_counted_as_late_not_dropped(cfg, stalled_disk):
    rec, src = make(cfg, sine(0.2))
    rec.start(TriggerKind.MEDIA, "Music")
    assert src["sys"].done.wait(5)
    w = rec._writers[0]
    w.source.stop()
    assert w.finish() is False
    w.on_frames(np.ones(1600, dtype=np.float32))  # a straggler from the stopping source
    assert w.late_frames == 1600 and w.dropped_frames == 0  # no "disk too slow" notice
    assert w.frames_received == 3200


def test_a_stuck_session_is_marked_still_writing_and_reports_dropped_audio(cfg, stalled_disk):
    from recandcc.models import still_writing

    sig = sine(3)
    rec, src = make(cfg, sig)
    rec.start(TriggerKind.MEDIA, "Music")
    assert src["sys"].done.wait(5)
    w = rec._writers[0]
    out = rec.stop()
    assert out is not None and w.abandoned
    assert still_writing(out.directory)  # not final: the queue won't transcribe it yet
    assert out.metrics["recording"]["writer_dropped_s"] == {"others": 2.5}
    assert rec.dropped_tracks() == [Track.OTHERS]
    assert rec.stop() is None and rec.dropped_tracks() == []  # not repeated by a no-op stop
    stalled_disk.set()
    deadline = time.monotonic() + 5
    while still_writing(out.directory) and time.monotonic() < deadline:
        time.sleep(0.01)
    assert not still_writing(out.directory)  # the writer closed the WAV: marker gone
    assert len(sf.read(out.directory / "others.wav")[0]) == len(sig)


def test_a_normal_session_is_final_at_once_and_drops_nothing(cfg):
    rec, src = make(cfg, sine(2), min_session_s=0)
    rec.start(TriggerKind.MEDIA, "Music")
    assert src["sys"].done.wait(5)
    out = rec.stop()
    assert out is not None and not (out.directory / SessionInfo.WRITING_MARKER).exists()
    assert out.metrics["recording"]["writer_dropped_s"] == {"others": 0.0}
    assert rec.dropped_tracks() == []
