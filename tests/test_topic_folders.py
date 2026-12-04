"""Topic-named meeting folders, covered with synthetic summary answers.

Stories: US-27, US-28.
"""

from __future__ import annotations

import json
import os
import sys
from datetime import datetime

import pytest

from recandcc.config import Config, load_config
from recandcc.models import SessionInfo, TriggerKind
from recandcc.transcribe import output, summary, summary_topic, topic_folder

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
