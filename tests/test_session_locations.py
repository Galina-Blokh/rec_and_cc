"""A meeting’s stable id survives its move within its day.

Stories: US-21, US-28.
"""

from __future__ import annotations

import json
import shutil
from datetime import datetime

import numpy as np
import pytest

from recandcc.config import Config
from recandcc.models import SessionInfo, TriggerKind
from recandcc.recorder import Recorder
from recandcc.transcribe import voices

START = datetime(2026, 10, 26, 14, 3, 12)


@pytest.fixture
def meeting(tmp_path):
    day = tmp_path / "meetings" / "2026-10-26"
    original = day / "140312_zoom"
    original.mkdir(parents=True)
    info = SessionInfo(f"{day.name}_{original.name}", original, START, TriggerKind.CALL)
    info.save()
    return info


def test_stale_path_and_sidecars_follow_the_same_meeting(meeting, tmp_path):
    old = meeting.directory
    store = tmp_path / "voices"
    voices.write_session_voices(meeting, {"Speaker 1": np.ones(3)}, voices_dir=store)
    voices.write_session_names(meeting, ["Test Person"], voices_dir=store)
    new = old.rename(old.with_name("2026-10-26_1403_Project-topic"))
    assert SessionInfo.locate(old) == new
    assert voices.prune_session_voices(store) == 0
    assert voices.read_session_names(meeting.id, store) == ["Test Person"]
    assert list(voices.read_session_voices(meeting.id, store)) == ["Speaker 1"]
    shutil.rmtree(new)
    assert voices.prune_session_voices(store) == 2


def test_ambiguous_or_unreadable_sibling_keeps_sidecars_and_refuses_a_stale_action(
    meeting, tmp_path
):
    old = meeting.directory
    store = tmp_path / "voices"
    voices.write_session_names(meeting, ["Test Person"], voices_dir=store)
    new = old.rename(old.with_name("2026-10-26_1403_Project-topic"))
    other = new.with_name("2026-10-26_1403_Project-topic-2")
    shutil.copytree(new, other)
    with pytest.raises(ValueError, match="ambiguous"):
        SessionInfo.locate(old)
    assert voices.prune_session_voices(store) == 0
    (other / SessionInfo.FILENAME).write_text("{}", encoding="utf-8")
    with pytest.raises(OSError, match="unreadable"):
        SessionInfo.locate(old)
    assert voices.prune_session_voices(store) == 0


def test_explicit_meeting_id_never_selects_a_new_occupant(meeting):
    old = meeting.directory
    new = old.rename(old.with_name("2026-10-26_1403_Project-topic"))
    old.mkdir()
    SessionInfo("replacement", old, START, TriggerKind.MANUAL).save()
    assert SessionInfo.locate(old, meeting.id) == new
    with pytest.raises(FileNotFoundError):
        SessionInfo.locate(old, "some-other-id")


def test_recorder_reserves_an_id_after_a_wall_clock_second_repeats(meeting):
    old = meeting.directory
    new = old.rename(old.with_name("2026-10-26_1403_Project-topic"))
    cfg = Config(output_dir=old.parent.parent)
    recorder = Recorder(cfg)
    second_id, second, _ = recorder._make_dir(START, "zoom", TriggerKind.CALL)
    assert second.name == "140312_zoom-2"
    assert second_id != meeting.id
    (new / SessionInfo.FILENAME).write_text(json.dumps({}), encoding="utf-8")
    third_id, third, _ = recorder._make_dir(START, "zoom", TriggerKind.CALL)
    assert third.exists() and third_id not in (second_id, meeting.id)


def test_stale_speaker_actions_use_the_new_folder_under_the_naming_lock(meeting, monkeypatch):
    from recandcc.transcribe import callnames, names

    old = meeting.directory
    new = old.rename(old.with_name("2026-10-26_1403_Project-topic"))
    (new / "transcript.json").write_text('{"segments": []}', encoding="utf-8")
    seen = []

    def record(directory, *_args):
        assert voices.NAMING_LOCK.locked()
        seen.append(directory)

    monkeypatch.setattr(voices, "_name_speaker", record)
    monkeypatch.setattr(callnames, "_apply", record)
    voices.name_speaker(old, "Speaker 1", "Example")
    callnames.apply(old, since=0)
    assert names.apply_introductions(old) == {}
    assert seen == [new, new]
