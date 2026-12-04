"""Topic-named meeting folders, covered with synthetic summary answers.

Stories: US-27, US-28.
"""

from __future__ import annotations

import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from recandcc import cli, config, worker_claims
from recandcc.config import Config, load_config
from recandcc.models import SessionInfo, TriggerKind
from recandcc.transcribe import Transcriber, output, summary, summary_topic, topic_folder

native_move = pytest.mark.skipif(sys.platform not in ("win32", "darwin"), reason="native rename")


@pytest.mark.parametrize(
    ("heading", "answer", "expected"),
    [
        ("Updates by person", "**Alice**\nAlice:\n### Alice\nSpeaker 1", ""),
        (
            "Updates by person",
            "- Alice Smith\n  - [00:01:02] **Alice**: reviewed design options.",
            "reviewed-design-options",
        ),
        ("Updates by person", "- דנה כהן\n- Speaker 1\n- Alice Smith", ""),
        ("Updates by person", "- **Alice** – reviewed design, other words", "reviewed-design"),
        ("Personal data", "- health or money", ""),
        ("Topic", "NONE", ""),
        ("Topic", "00:01:02 Bob’s review", "Bobs-review"),
        ("Updates by person", "- Me:\n  - NONE\n- Alice:\n  - Reviewed design", "Reviewed-design"),
        ("Updates by person", "- No updates were given.", ""),
        ("Summary", "One", ""),
        ("Topic", "one two three four five six seven", "one-two-three-four-five-six"),
    ],
)
def test_choose_only_substantive_summary_words(heading, answer, expected):
    assert summary_topic.from_answer(heading, answer, {"Alice", "דנה כהן", "Speaker 1"}) == expected


def test_cloud_uses_the_exact_first_configured_section():
    raw = (
        "# Summary\n## **1. Updates by person:**\n### Alice\n- NONE\n"
        "## Personal data\n- Example detail"
    )
    assert summary_topic.cloud_section(raw, "Updates by person") == "- NONE"
    assert summary_topic.cloud_section("# Summary\nSome other text", "Summary") == ""


@pytest.fixture
def finished(tmp_path):
    day = tmp_path / "library" / "2026-10-26"
    old = day / "140312_zoom"
    old.mkdir(parents=True)
    t = datetime(2026, 10, 26, 14, 3, 12)
    info = SessionInfo(
        f"{day.name}_{old.name}", old, t, TriggerKind.CALL, ended_at=t, transcribed=True
    )
    info.save()
    cfg = Config(output_dir=day.parent)
    cfg.summary.rename_folder = True
    cfg.transcription.names_from_transcript = False
    return old, cfg


def test_config_requires_explicit_toml_boolean(tmp_path):
    settings = tmp_path / "config.toml"
    for value in ("", '"true"', "true"):
        setting = f"rename_folder = {value}" if value else ""
        settings.write_text("[summary]\n" + setting, encoding="utf-8")
        assert load_config(settings).summary.rename_folder is (value == "true")


@native_move
@pytest.mark.parametrize("provider", ["local", "openai"])
def test_real_summary_moves_once_without_replacing_a_collision(finished, provider):
    old, cfg = finished
    cfg.summary.provider = provider
    data = {"segments": [{"start": 0, "end": 1, "text": "x", "speaker": "Me", "language": "en"}]}
    (old / "transcript.json").write_text(json.dumps(data), encoding="utf-8")
    (old / summary.PENDING_MARKER).touch()
    existing = old.with_name("2026-10-26_1403_reviewed-design")
    existing.mkdir()
    if sys.platform == "darwin":
        old.chmod(0o700)
    answer = "- Me: reviewed design."
    if provider == "openai":
        answer = f"## Updates by person\n{answer}\n## Personal data\n- Private fixture"
    path = summary.summarize_session(old, cfg, generate=lambda *_: answer)
    moved = existing.with_name(existing.name + "-2")
    assert path == moved / summary.SUMMARY_NAME and path.is_file()
    assert existing.is_dir() and not list(existing.iterdir())
    assert not (moved / summary.PENDING_MARKER).exists()
    assert json.loads((moved / "session.json").read_text("utf-8"))["directory"] == str(moved)
    with pytest.raises(FileNotFoundError):
        output.atomic_write(old / "late.tmp", "x")
    assert not old.exists() and SessionInfo.locate(old) == moved
    if sys.platform == "darwin":
        assert moved.stat().st_mode & 0o777 == 0o700
    SessionInfo.set_title(moved, "later title")
    assert summary.summarize_session(moved, cfg, generate=lambda *_: "- other words") == path


@native_move
@pytest.mark.parametrize(
    ("title", "ending"), [("О́бзор проекта", "Обзор-проекта"), ("שָׁלוֹם", "שלום"), ("🚀", "")]
)
def test_owner_title_precedes_summary_and_is_normalized(finished, title, ending):
    old, cfg = finished
    SessionInfo.set_title(old, title)
    moved = topic_folder.after_summary(old, cfg, "alternate-topic")
    assert moved == (old.with_name("2026-10-26_1403_" + ending) if ending else old)


@pytest.mark.parametrize("marker", [".writing", ".discarded", ".labels-pending", ".recording.lock"])
def test_busy_folders_are_left_in_place(finished, marker):
    old, cfg = finished
    (old / marker).write_text(str(os.getpid()), encoding="utf-8")
    if marker == ".labels-pending":
        os.utime(old / marker, (1, 1))
    assert topic_folder.after_summary(old, cfg, "project-review") == old and old.is_dir()


@native_move
def test_writer_blocks_move_but_allows_metadata_replace(finished, monkeypatch):
    old, cfg = finished
    write = output.atomic_write

    def during_write(path, text):
        if path.name == output.MD_NAME:
            meta = old / SessionInfo.FILENAME
            write(old / "next.json", meta.read_text("utf-8")).replace(meta)
            assert topic_folder.after_summary(old, cfg, "project-review") == old
        return write(path, text)

    monkeypatch.setattr(output, "atomic_write", during_write)
    assert all(p.is_file() for p in output.write_outputs(SessionInfo.load(old), [], 0, "fake"))
    assert topic_folder.after_summary(old, cfg, "project-review") != old


@native_move
def test_manual_transcription_racing_with_rename_uses_the_new_folder(finished, monkeypatch):
    old, cfg = finished
    session = SessionInfo.load(old)
    moving, registering = threading.Event(), threading.Event()
    move, transition = topic_folder._move, worker_claims.transition

    def held_move(source, destination):
        moving.set()
        assert registering.wait(5)
        move(source, destination)

    def tracked_transition(*, wait=False):
        if wait:
            registering.set()
        return transition(wait=wait)

    def inference(info, _progress):
        assert not worker_claims.idle(info.directory)
        output.write_outputs(info, [], 0, "fake")
        return []

    transcriber = Transcriber(cfg.transcription)
    monkeypatch.setattr(transcriber, "_run", inference)
    monkeypatch.setattr(topic_folder, "_move", held_move)
    monkeypatch.setattr(worker_claims, "transition", tracked_transition)
    with ThreadPoolExecutor(2) as pool:
        mover = pool.submit(topic_folder.after_summary, old, cfg, "project-review")
        assert moving.wait(5)
        worker = pool.submit(transcriber.transcribe_session, session)
        moved = mover.result(timeout=10)
        assert worker.result(timeout=10) == []
    assert moved != old and not old.exists()
    assert session.directory == moved and (moved / "transcript.json").exists()
    seen = []
    monkeypatch.setattr(cli, "load_config", lambda: cfg)
    monkeypatch.setattr(cli, "_transcribe_now", lambda _cfg, info: seen.append(info.directory))
    assert cli.cmd_transcribe(SimpleNamespace(session_dir=str(old))) == 0 and seen == [moved]
    transcriber.close()


def test_unprotected_manual_job_refuses_before_inference(finished, monkeypatch):
    old, cfg = finished
    transcriber = Transcriber(cfg.transcription)
    monkeypatch.setattr(transcriber, "_run", lambda *_: pytest.fail("unprotected inference"))
    monkeypatch.setattr(Path, "touch", Mock(side_effect=PermissionError))
    with pytest.raises(BlockingIOError):
        transcriber.transcribe_session(SessionInfo.load(old))
    with worker_claims.transition(), pytest.raises(BlockingIOError):
        transcriber.transcribe_session(SessionInfo.load(old))
    transcriber.close()


@native_move
@pytest.mark.parametrize("phase", ["_release_finished_pid_lock", "_transcribe_now"])
def test_cli_record_killed_after_persisting_end_can_be_finished_and_moved(
    finished, phase, python_worker
):
    old, cfg = finished
    session = SessionInfo.load(old)
    session.ended_at, session.transcribed = None, False
    session.save()
    ready = old.parent / "ready"
    child = """
import sys,time
from pathlib import Path
from types import SimpleNamespace
from recandcc import cli, config, recorder
from recandcc.models import SessionInfo
old, config.CONFIG_DIR, config.WORKER_CACHE_DIR, ready = map(Path, sys.argv[1:5])
info = SessionInfo.load(old)
release = cli._release_finished_pid_lock
class Recorder:
    def __init__(self, cfg): pass
    def start(self, *args, **kwargs): return info
    def stop(self):
        info.ended_at = info.started_at
        pid = old / ".recording.lock"
        release(info, pid, SimpleNamespace(published=True))
        assert pid.is_file()
        info.save()
        return info
    def silent_tracks(self): return []
def pause(*args):
    ready.touch()
    time.sleep(120)
cfg = config.Config(output_dir=old.parent.parent)
cfg.transcription.live = False
cli.load_config, cli.setup_logging = lambda: cfg, lambda **kw: None
recorder.Recorder = Recorder
setattr(cli, sys.argv[5], pause)
cli.cmd_record(SimpleNamespace(verbose=False,no_mic=True,no_transcribe=False,seconds=0))
"""
    worker = python_worker(child, old, config.CONFIG_DIR, config.WORKER_CACHE_DIR, ready, phase)
    try:
        deadline = time.monotonic() + 25
        while not ready.exists():
            assert worker.poll() is None and time.monotonic() < deadline
            time.sleep(0.02)
        assert not worker_claims.idle(old)
        assert (old / ".recording.lock").is_file() == (phase == "_release_finished_pid_lock")
    finally:
        worker.kill()
        worker.wait(timeout=15)
    recovered = SessionInfo.load(old)
    transcriber = Transcriber(cfg.transcription)
    try:
        transcriber.write_final(recovered, [], 0)
    finally:
        transcriber.close()
    assert worker_claims.idle(old) and recovered.transcribed
    moved = topic_folder.after_summary(old, cfg, "project-review")
    assert moved != old and SessionInfo.load(moved).id == session.id
