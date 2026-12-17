"""Controller wiring of live transcription: real Engine + Recorder + queue, fake model/audio.

Stories: US-03, US-11.
"""

from __future__ import annotations

import queue
import threading
import time

import numpy as np
import pytest
from test_live import FakeTranscriber, burst, phrase, silence
from test_recorder import FakeSource

from recandcc.config import Config, TranscriptionConfig
from recandcc.models import SAMPLE_RATE, Mode
from recandcc.recorder import Recorder
from recandcc.ui.common import Controller


class Monitor:
    def snapshot(self):
        return []

    def release_thread(self):
        pass

    def close(self):
        pass


def make_ctrl(tmp_path, live=True, sync=True):
    cfg = Config(output_dir=tmp_path / "out")
    cfg.detection.mode = Mode.OFF
    cfg.transcription = TranscriptionConfig(model="fake", workers=2, live=live)
    sources = {}
    audio = np.concatenate([silence(1), burst(1.5), silence(1.5), burst(1)])  # ends mid-phrase

    def sysf():
        sources["sys"] = FakeSource(audio)
        return sources["sys"]

    def micf():
        sources["mic"] = FakeSource(silence(len(audio) / SAMPLE_RATE))
        return sources["mic"]

    rec = Recorder(cfg, mic_factory=micf, system_factory=sysf)
    tr = FakeTranscriber(cfg.transcription, sync=sync)
    ctrl = Controller(cfg, monitor=Monitor(), recorder=rec, transcriber=tr, start_threads=False)
    ctrl.engine._save_config = lambda: None
    return ctrl, sources, tr


@pytest.fixture(autouse=True, scope="module")
def _warm_vad():
    # Load Silero VAD (cached per process) before any timed wait: a cold load under CPU
    # contention used to eat the event timeout and make these tests flaky.
    from faster_whisper.vad import get_vad_model

    get_vad_model()


def events_until(ctrl, kind, timeout=10.0):
    out, deadline = [], time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            ev = ctrl.events.get(timeout=0.05)
        except queue.Empty:
            continue
        out.append(ev)
        if ev[0] == kind:
            return out
    raise AssertionError(f"no {kind!r} event; got {[e[0] for e in out]}")


def record(ctrl, sources):
    ctrl.engine.start_manual()
    ctrl.engine.tick()
    sources["sys"].done.wait(5)
    sources["mic"].done.wait(5)
    time.sleep(0.6)  # let the live worker scan the audio while "recording"


def test_live_session_events_and_finalize(tmp_path):
    ctrl, sources, tr = make_ctrl(tmp_path)
    tr.transcribe_session = lambda *_a, **_k: pytest.fail("batch transcription must not run")
    record(ctrl, sources)
    evs = events_until(ctrl, "live")
    sid = ctrl.engine.recorder.session.id
    start = next(e for e in evs if e[0] == "live_start")
    session_dir = ctrl.engine.recorder.session.directory
    assert start == ("live_start", sid, "Manual recording", str(session_dir))
    live_segs = [s for e in evs if e[0] == "live" for s in e[2]]
    assert [s.text for s in live_segs] == [phrase(1)]  # before the session stopped

    ctrl.engine.stop()
    ctrl.engine.tick()
    evs = events_until(ctrl, "live_end")
    assert evs.index(("capture_end", sid, str(session_dir), True)) < next(
        i for i, e in enumerate(evs) if e[0] == "live"
    )
    # the tail (no trailing silence) is flushed and shown before live_end
    assert [s.text for e in evs if e[0] == "live" for s in e[2]] == [phrase(4)]
    assert evs[-1] == ("live_end", sid)
    md = (session_dir / "transcript.md").read_text(encoding="utf-8")  # final, already written
    assert phrase(1) in md and phrase(4) in md and "in progress" not in md
    evs = events_until(ctrl, "transcribed")
    _, session, result = evs[-1]
    assert session.id == sid and session.transcribed and len(result) == 2
    assert ctrl.tq.pending() == 0
    ctrl.shutdown()


def test_discard_cancels_live(tmp_path):
    ctrl, sources, tr = make_ctrl(tmp_path)
    record(ctrl, sources)
    session_dir = ctrl.engine.recorder.session.directory
    sid = ctrl.engine.recorder.session.id
    ctrl.engine._do_discard()
    evs = events_until(ctrl, "live_end")
    assert ("capture_end", sid, str(session_dir), False) in evs
    assert evs[-1] == ("live_end", sid)
    deadline = time.monotonic() + 5  # deleted on a background thread
    while session_dir.exists() and time.monotonic() < deadline:
        time.sleep(0.02)
    assert not session_dir.exists()
    time.sleep(0.5)
    assert not session_dir.exists()  # nothing written afterwards
    assert ctrl.tq.pending() == 0
    ctrl.shutdown()


def test_capture_end_keeps_identity_after_attach_and_stop_fail(tmp_path, monkeypatch):
    ctrl, _, _ = make_ctrl(tmp_path)

    def failed_attach(_feed):
        raise RuntimeError("synthetic attach failure")

    monkeypatch.setattr(ctrl.engine.recorder, "add_listener", failed_attach)
    ctrl.engine.start_manual()
    ctrl.engine.tick()
    start = next(e for e in events_until(ctrl, "live_end") if e[0] == "live_start")
    stop = ctrl.engine.recorder.stop

    def failed_stop():
        stop()
        raise OSError("synthetic stop failure")

    monkeypatch.setattr(ctrl.engine.recorder, "stop", failed_stop)
    ctrl.engine._do_discard()
    assert events_until(ctrl, "capture_end")[-1] == ("capture_end", start[1], start[3], False)
    ctrl.shutdown()


def test_live_off_uses_batch(tmp_path):
    ctrl, sources, tr = make_ctrl(tmp_path, live=False)
    done = []
    tr.transcribe_session = lambda s, *a, **k: done.append(s) or []
    record(ctrl, sources)
    ctrl.engine.stop()
    ctrl.engine.tick()
    evs = events_until(ctrl, "transcribed")
    assert not [e for e in evs if e[0].startswith("live")]
    assert len(done) == 1
    ctrl.shutdown()


def test_live_failure_falls_back_to_batch(tmp_path):
    ctrl, sources, tr = make_ctrl(tmp_path)
    tr.fail_at = set(range(100))  # every live region fails
    done = []
    tr.transcribe_session = lambda s, *a, **k: done.append(s) or []
    record(ctrl, sources)
    ctrl.engine.stop()
    ctrl.engine.tick()
    events_until(ctrl, "transcribed")
    assert len(done) == 1
    ctrl.shutdown()


def test_cli_record_prints_live_lines(tmp_path, monkeypatch, capsys):
    import recandcc.cli as cli
    import recandcc.recorder as recmod
    import recandcc.transcribe as tmod

    cfg = Config(output_dir=tmp_path / "out")
    cfg.transcription = TranscriptionConfig(model="fake", workers=2)
    audio = np.concatenate([silence(1), burst(1.5), silence(1.5), burst(1)])
    monkeypatch.setattr(cli, "load_config", lambda: cfg)
    monkeypatch.setattr(cli, "setup_logging", lambda **_k: None)

    class Rec(Recorder):
        def __init__(self, cfg):
            super().__init__(
                cfg,
                mic_factory=lambda: FakeSource(audio * 0),
                system_factory=lambda: FakeSource(audio),
            )

    monkeypatch.setattr(recmod, "Recorder", Rec)
    monkeypatch.setattr(tmod, "Transcriber", lambda c: FakeTranscriber(c))
    args = cli.build_parser().parse_args(["record", "--seconds", "1.0"])
    assert cli.cmd_record(args) == 0
    out = capsys.readouterr().out
    assert f"[00:00:00] Others: {phrase(1)}" in out
    assert f"[00:00:03] Others: {phrase(4)}" in out  # the tail, flushed at stop
    assert "Transcript: " in out and "transcript.md" in out
    (md,) = (tmp_path / "out").glob("*/*/transcript.md")
    assert phrase(4) in md.read_text(encoding="utf-8")


def test_speaker_model_warmup_is_off_main_thread_and_never_downloads(tmp_path, monkeypatch):
    """Stories: US-33. Controller startup warms the extractor in the background, no download."""
    from recandcc.transcribe import diarize

    calls, done = [], threading.Event()

    def fake(download=True):
        calls.append((download, threading.current_thread() is threading.main_thread()))
        done.set()

    monkeypatch.setattr(diarize, "shared_extractor", fake)
    ctrl, _, _ = make_ctrl(tmp_path, live=True)
    ctrl.cfg.transcription.live_speaker_labels = True
    ctrl._warm_speaker_model()
    assert done.wait(5)
    assert calls == [(False, False)]
    done.clear()
    ctrl.cfg.transcription.live_speaker_labels = False
    ctrl._warm_speaker_model()
    assert not done.wait(0.3) and len(calls) == 1
    ctrl.cfg.transcription.live_speaker_labels = True
    ctrl.cfg.transcription.diarize = False  # the labeler needs the diarize model setting
    ctrl._warm_speaker_model()
    assert not done.wait(0.3) and len(calls) == 1


def test_a_session_still_being_written_skips_the_live_flush(tmp_path):
    from datetime import datetime

    from recandcc.models import SessionInfo, TriggerKind, clear_writing, mark_writing

    ctrl, _, _ = make_ctrl(tmp_path)
    session = SessionInfo(
        id="w", directory=tmp_path, started_at=datetime.now(), trigger_kind=TriggerKind.MANUAL
    )

    class Live:
        def __init__(self):
            self.session, self.calls = session, []

        def flush(self, s):
            self.calls.append("flush")

        def cancel(self):
            self.calls.append("cancel")

    ctrl._live = live = Live()
    mark_writing(tmp_path)  # a writer is still finishing the WAVs: they are partial
    try:
        ctrl._on_session_end(session, True)
    finally:
        clear_writing(tmp_path)
    assert live.calls == ["cancel"]  # no flush: diarization would read partial audio
    assert ("live_end", "w") in [ctrl.events.get_nowait() for _ in range(ctrl.events.qsize())]
    assert "w" not in ctrl._live_done  # the queue transcribes it from the final WAVs
    ctrl.shutdown()
