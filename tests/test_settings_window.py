"""Native settings window: Python side with a fake helper (no SwiftUI, no display).

Stories: US-30.
"""

import json
import queue
import stat
import sys
import threading
import time
import types

import pytest

from recandcc import settings_window
from recandcc.config import Config, load_config, save_settings, validate_settings
from recandcc.models import Mode
from recandcc.ui import common
from recandcc.ui.common import Controller

mac_only = pytest.mark.skipif(sys.platform != "darwin", reason="the helper is macOS-only")


class Monitor:
    def snapshot(self):
        return []


class Q:
    def submit(self, *_a, **_k):
        pass

    def pending(self):
        return 0


def fake_helper(tmp_path, monkeypatch, script: str):
    """An executable standing in for rcc-audiotap; `script` is its Python body."""
    path = tmp_path / "rcc-audiotap"
    path.write_text(f"#!{sys.executable}\n{script}")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setenv("RCC_AUDIOTAP", str(path))


def reply(obj, exit_code=0):
    return f"import json,sys\nprint(json.dumps({obj!r}))\nsys.exit({exit_code})\n"


def make_ctrl(tmp_path, monkeypatch):
    path = tmp_path / "config.toml"
    path.write_text('# keep me\nunknown = 1\n[detection]\nmode = "ask"\n')
    cfg = load_config(path)
    monkeypatch.setattr(common, "CONFIG_PATH", path)
    monkeypatch.setattr(common, "load_config", lambda: load_config(path))
    ctrl = Controller(cfg, monitor=Monitor(), recorder=object(), tq=Q(), start_threads=False)
    return ctrl, path


@pytest.fixture(autouse=True)
def _reap_helpers():
    """Never leak a stub helper into the next test."""
    settings_window._closing.clear()
    yield
    proc = settings_window._proc
    if proc is not None and proc.poll() is None:
        proc.kill()
        proc.wait()
    settings_window._closing.clear()
    join_threads("purge-audio")


def join_threads(name, timeout=30.0):
    for t in threading.enumerate():
        if t.name == name:
            t.join(timeout)
            assert not t.is_alive(), f"{name} did not finish"


def next_event(ctrl, kinds, timeout=30.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        try:
            ev = ctrl.events.get(timeout=0.1)
        except queue.Empty:
            continue
        if ev[0] in kinds:
            return ev
    raise AssertionError(f"no {kinds} event")


def good(tmp_path):
    return {
        "mode": "auto",
        "output_dir": str(tmp_path / "out"),
        "languages": ["en", "he"],
        "keep_audio": False,
        "live": False,
        "live_captions": False,
        "speaker_names": True,
        "model": "small",
    }


@mac_only
def test_save_writes_toml_keeps_unknown_keys_and_applies(tmp_path, monkeypatch):
    ctrl, path = make_ctrl(tmp_path, monkeypatch)
    # the snapshot handed to the helper is a readable JSON file
    fake_helper(
        tmp_path,
        monkeypatch,
        "import json,sys\n"
        "snap=json.load(open(sys.argv[sys.argv.index('--config')+1]))\n"
        "assert snap['mode']=='ask' and 'hotkey' in snap\n"
        "assert snap['live'] is True and snap['model']=='large-v3-turbo'\n"
        "assert 'small' in snap['models'] and 'turbo' in snap['models']\n"
        f"print(json.dumps({{'settings':'saved','values':{good(tmp_path)!r}}}))\n",
    )
    ctrl.open_settings_async()
    ev = next_event(ctrl, {"settings_saved", "settings_fallback", "notice"})
    assert ev[:2] == ("notice", "Model saved")  # a model change: applies after a restart
    ev = next_event(ctrl, {"settings_saved", "settings_fallback", "notice"})
    assert ev[0] == "settings_saved"
    text = path.read_text()
    assert "unknown = 1" in text and 'mode = "auto"' in text
    reloaded = load_config(path)
    assert reloaded.transcription.languages == ["en", "he"]
    assert reloaded.transcription.keep_audio is False
    assert reloaded.transcription.speaker_names is True
    assert reloaded.live_captions is False
    assert reloaded.transcription.live is False
    assert reloaded.transcription.model == "small"
    assert reloaded.output_dir == tmp_path / "out"
    # applied in memory by the worker before the event: nothing for the UI thread to redo
    assert ctrl.cfg.output_dir == tmp_path / "out"
    assert ctrl.cfg.transcription.keep_audio is False
    assert ctrl.cfg.detection.mode == Mode.AUTO
    assert ctrl.cfg.transcription.languages == ["en", "he"]
    assert ctrl.cfg.transcription.live is False  # read at the next session start
    # the loaded model stays until a restart; the window shows the saved choice
    assert ctrl.cfg.transcription.model == "large-v3-turbo"
    assert settings_window.snapshot(ctrl.cfg)["model"] == "small"
    # the engine's own save (set_mode) merged into the file: unknown keys survive
    assert "unknown = 1" in path.read_text()


@mac_only
def test_cancel_changes_nothing(tmp_path, monkeypatch):
    ctrl, path = make_ctrl(tmp_path, monkeypatch)
    before = path.read_text()
    fake_helper(tmp_path, monkeypatch, reply({"settings": "cancelled"}))
    ctrl.open_settings_async()
    deadline = time.monotonic() + 30
    while ctrl._settings_lock.locked() and time.monotonic() < deadline:
        time.sleep(0.02)
    assert ctrl.events.empty()
    assert path.read_text() == before


@mac_only
def test_invalid_values_are_rejected(tmp_path, monkeypatch):
    ctrl, path = make_ctrl(tmp_path, monkeypatch)
    before = path.read_text()
    bad = dict(good(tmp_path), mode="sometimes")
    fake_helper(tmp_path, monkeypatch, reply({"settings": "saved", "values": bad}))
    ctrl.open_settings_async()
    ev = next_event(ctrl, {"settings_saved", "settings_fallback", "notice"})
    assert ev[0] == "notice" and ev[1] == "Settings not saved"
    assert path.read_text() == before


@pytest.mark.parametrize(
    "bad",
    [
        {"mode": "x"},
        {"output_dir": ""},
        {"languages": ["xx"]},
        {"languages": "en"},
        {"keep_audio": "yes"},
        {"output_dir": "relative/dir"},
        {"live": "on"},
        {"model": "small"},  # no offered models given: nothing is accepted
    ],
)
def test_validate_rejects(bad):
    with pytest.raises(ValueError):
        validate_settings(bad)


def test_validate_allows_any_language_and_dedupes():
    assert validate_settings({"languages": []}) == {"languages": []}
    assert validate_settings({"languages": ["iw", "he", "en"]}) == {"languages": ["he", "en"]}


def test_validate_ignores_unknown_and_cleans():
    out = validate_settings({"languages": ["EN", "iw"], "hotkey": "<cmd>+x", "mode": "off"})
    assert out == {"languages": ["en", "he"], "mode": Mode.OFF}


def test_save_settings_creates_missing_sections(tmp_path):
    path = tmp_path / "c.toml"
    path.write_text("autostart = false\n")
    save_settings(validate_settings({"keep_audio": False, "mode": "off"}), path)
    cfg = load_config(path)
    assert cfg.transcription.keep_audio is False and cfg.detection.mode == Mode.OFF


@mac_only
def test_missing_helper_falls_back(tmp_path, monkeypatch):
    ctrl, _ = make_ctrl(tmp_path, monkeypatch)
    monkeypatch.setenv("RCC_AUDIOTAP", str(tmp_path / "nope"))
    ctrl.open_settings_async()
    assert next_event(ctrl, {"settings_fallback", "settings_saved", "notice"})[0] == (
        "settings_fallback"
    )


@mac_only
def test_old_helper_without_subcommand_falls_back(tmp_path, monkeypatch):
    ctrl, _ = make_ctrl(tmp_path, monkeypatch)
    fake_helper(
        tmp_path, monkeypatch, "import sys\nsys.stderr.write('unknown subcommand')\nsys.exit(2)\n"
    )
    ctrl.open_settings_async()
    assert next_event(ctrl, {"settings_fallback", "settings_saved", "notice"})[0] == (
        "settings_fallback"
    )


@mac_only
def test_window_never_blocks_the_caller(tmp_path, monkeypatch):
    ctrl, _ = make_ctrl(tmp_path, monkeypatch)
    fake_helper(
        tmp_path,
        monkeypatch,
        "import signal,time\nsignal.signal(signal.SIGUSR1, signal.SIG_IGN)\ntime.sleep(3.0)\n"
        'print(\'{"settings": "cancelled"}\')\n',
    )
    start = time.monotonic()
    ctrl.open_settings_async()
    # returns at once; a blocking call would take the helper's full 3 s
    assert time.monotonic() - start < 1.5
    # the helper runs on a worker thread
    assert any(t.name == "settings-window" for t in threading.enumerate())
    ctrl.open_settings_async()  # a second click while open is ignored
    deadline = time.monotonic() + 30
    while ctrl._settings_lock.locked() and time.monotonic() < deadline:
        time.sleep(0.05)
    assert not ctrl._settings_lock.locked()


def test_other_platforms_are_unavailable(monkeypatch):
    monkeypatch.setattr(settings_window, "sys", types.SimpleNamespace(platform="linux"))
    with pytest.raises(settings_window.SettingsUnavailable):
        settings_window.run_settings(Config())


def test_windows_single_window_quit_and_editor_fallback(tmp_path, monkeypatch, caplog):
    opened, raised, closed = threading.Event(), threading.Event(), threading.Event()

    class Dialog:
        def __init__(self, _shown):
            pass

        def show(self, timeout):
            assert timeout == 900
            opened.set()
            assert closed.wait(3)

        def raise_window(self):
            raised.set()

        def cancel(self):
            closed.set()

    ctrl, path = make_ctrl(tmp_path, monkeypatch)
    before = path.read_bytes()
    monkeypatch.setattr(settings_window, "sys", types.SimpleNamespace(platform="win32"))
    fake = types.SimpleNamespace(SettingsDialog=Dialog)
    monkeypatch.setitem(sys.modules, "recandcc.ui.settings_win", fake)
    ctrl.open_settings_async()
    assert opened.wait(3)
    ctrl.open_settings_async()
    assert raised.is_set()
    ctrl.close_settings_and_wait()
    assert closed.is_set() and not ctrl._settings_lock.locked()
    assert path.read_bytes() == before
    assert settings_window.run_settings(ctrl.cfg) is None  # Quit raced with another click
    settings_window._closing.clear()

    def unavailable(*_args):
        raise OSError("private path")

    monkeypatch.setattr(Dialog, "show", unavailable)
    caplog.set_level("INFO", logger="recandcc.ui.common")
    ctrl.open_settings_async()
    assert next_event(ctrl, {"settings_fallback", "notice"}) == ("settings_fallback",)
    assert "OSError" in caplog.text and "private path" not in caplog.text


def test_windows_save_preserves_concurrent_edits(tmp_path, monkeypatch):
    ctrl, path = make_ctrl(tmp_path, monkeypatch)
    original = settings_window.snapshot(ctrl.cfg)
    monkeypatch.setattr(settings_window, "sys", types.SimpleNamespace(platform="win32"))

    def edit(shown, _timeout):
        assert shown == original
        path.write_text(path.read_text() + "\n[transcription]\nlive = false\n")
        return {**shown, "mode": "off", "keep_audio": False, "languages": shown["languages"][::-1]}

    monkeypatch.setattr(settings_window, "_run_windows", edit)
    ctrl.open_settings_async()
    assert next_event(ctrl, {"settings_saved", "notice"}) == (
        "settings_saved",
        {"mode": Mode.OFF, "keep_audio": False},
    )
    assert "unknown = 1" in path.read_text()
    assert not load_config(path).transcription.live
    assert ctrl.cfg.detection.mode == Mode.OFF


def test_snapshot_has_no_content(tmp_path):
    snap = settings_window.snapshot(load_config(tmp_path / "x.toml"))
    assert set(snap) == {
        "mode",
        "output_dir",
        "languages",
        "keep_audio",
        "live",
        "live_captions",
        "speaker_names",
        "hotkey",
        "model",
        "models",
    }
    json.dumps(snap)


def test_validate_model_only_from_the_offered_list():
    from recandcc.transcribe.revisions import OFFERED_MODELS

    assert validate_settings({"model": "turbo"}, OFFERED_MODELS) == {"model": "turbo"}
    for bad in ("evil/whisper-large", "/tmp/model", "", 3):
        with pytest.raises(ValueError, match="model"):
            validate_settings({"model": bad}, OFFERED_MODELS)


@mac_only
def test_unknown_model_is_rejected_with_a_notice(tmp_path, monkeypatch):
    ctrl, path = make_ctrl(tmp_path, monkeypatch)
    before = path.read_text()
    bad = dict(good(tmp_path), model="someone/unpinned-whisper")
    fake_helper(tmp_path, monkeypatch, reply({"settings": "saved", "values": bad}))
    ctrl.open_settings_async()
    ev = next_event(ctrl, {"settings_saved", "settings_fallback", "notice"})
    assert ev[:2] == ("notice", "Settings not saved") and "model" in ev[2]
    assert path.read_text() == before  # nothing written, nothing applied
    assert ctrl.cfg.transcription.live is True
    assert settings_window.snapshot(ctrl.cfg)["model"] == "large-v3-turbo"


@mac_only
@pytest.mark.parametrize("live", [False, True])
def test_live_on_off_is_saved_and_applied(tmp_path, monkeypatch, live):
    ctrl, path = make_ctrl(tmp_path, monkeypatch)
    ctrl.cfg.transcription.live = not live
    values = dict(settings_window.snapshot(ctrl.cfg), live=live)
    fake_helper(tmp_path, monkeypatch, reply({"settings": "saved", "values": values}))
    ctrl.open_settings_async()
    ev = next_event(ctrl, {"settings_saved", "settings_fallback", "notice"})
    assert ev == ("settings_saved", {"live": live})  # only the changed key
    assert load_config(path).transcription.live is live
    assert ctrl.cfg.transcription.live is live
    assert "live_captions" not in path.read_text()  # captions stay a separate setting


@mac_only
def test_model_change_says_it_applies_after_a_restart(tmp_path, monkeypatch):
    ctrl, path = make_ctrl(tmp_path, monkeypatch)
    values = dict(settings_window.snapshot(ctrl.cfg), model="medium")
    fake_helper(tmp_path, monkeypatch, reply({"settings": "saved", "values": values}))
    ctrl.open_settings_async()
    ev = next_event(ctrl, {"settings_saved", "settings_fallback", "notice"})
    assert ev[:2] == ("notice", "Model saved") and "restart" in ev[2]
    assert next_event(ctrl, {"settings_saved"}) == ("settings_saved", {"model": "medium"})
    assert load_config(path).transcription.model == "medium"
    assert ctrl.cfg.transcription.model == "large-v3-turbo"  # no load, no download now


@mac_only
def test_switching_back_to_the_loaded_model_needs_no_restart(tmp_path, monkeypatch):
    ctrl, path = make_ctrl(tmp_path, monkeypatch)
    ctrl.apply_settings({"model": "medium"})  # saved earlier, not loaded yet
    assert settings_window.snapshot(ctrl.cfg)["model"] == "medium"
    values = dict(settings_window.snapshot(ctrl.cfg), model="large-v3-turbo")
    fake_helper(tmp_path, monkeypatch, reply({"settings": "saved", "values": values}))
    ctrl.open_settings_async()
    ev = next_event(ctrl, {"settings_saved", "settings_fallback", "notice"})
    assert ev == ("settings_saved", {"model": "large-v3-turbo"})  # no "Model saved" notice
    assert ctrl.events.empty()
    assert settings_window.snapshot(ctrl.cfg)["model"] == "large-v3-turbo"
    assert load_config(path).transcription.model == "large-v3-turbo"


def test_hand_edited_model_shows_in_the_window_but_is_not_loaded(tmp_path, monkeypatch):
    ctrl, path = make_ctrl(tmp_path, monkeypatch)
    ctrl.apply_settings({"model": "medium"})  # a Settings-window choice, not loaded yet
    path.write_text('[transcription]\nmodel = "small"\n')
    ctrl._config_mtime = -1.0
    ctrl._maybe_reload_config()
    assert settings_window.snapshot(ctrl.cfg)["model"] == "small"  # the hand edit wins
    assert ctrl.cfg.transcription.model == "large-v3-turbo"  # still the loaded model
    path.write_text('[transcription]\nmodel = "large-v3-turbo"\n')
    ctrl._config_mtime = -1.0
    ctrl._maybe_reload_config()
    assert settings_window.snapshot(ctrl.cfg)["model"] == "large-v3-turbo"


def test_hand_edit_made_before_saving_is_still_reloaded(tmp_path, monkeypatch):
    ctrl, path = make_ctrl(tmp_path, monkeypatch)
    ctrl._config_mtime = -1.0  # the file changed on disk since the last reload
    monkeypatch.setattr(common, "run_settings", lambda _cfg: {"keep_audio": False})
    ctrl.open_settings_async()
    assert next_event(ctrl, {"settings_saved", "notice"})[0] == "settings_saved"
    assert ctrl._config_mtime == -1.0


@mac_only
def test_quitting_closes_an_open_window(tmp_path, monkeypatch):
    ctrl, _ = make_ctrl(tmp_path, monkeypatch)
    fake_helper(tmp_path, monkeypatch, "import time\ntime.sleep(60)\n")
    ctrl.open_settings_async()
    deadline = time.monotonic() + 30
    while settings_window._proc is None and time.monotonic() < deadline:
        time.sleep(0.02)
    assert settings_window._proc is not None
    settings_window.close_settings()
    deadline = time.monotonic() + 30
    while ctrl._settings_lock.locked() and time.monotonic() < deadline:
        time.sleep(0.02)
    assert not ctrl._settings_lock.locked()
    assert ctrl.events.empty()  # killed on quit = cancelled: no fallback, no config opened


@mac_only
def test_only_changed_values_are_applied(tmp_path, monkeypatch):
    ctrl, path = make_ctrl(tmp_path, monkeypatch)
    # same mode as shown, a changed flag: only the flag comes back from run_settings
    values = dict(settings_window.snapshot(ctrl.cfg), keep_audio=False)
    fake_helper(tmp_path, monkeypatch, reply({"settings": "saved", "values": values}))
    assert settings_window.run_settings(ctrl.cfg) == {"keep_audio": False}


def test_mode_change_keeps_unknown_keys(tmp_path, monkeypatch):
    ctrl, path = make_ctrl(tmp_path, monkeypatch)
    ctrl.engine.set_mode(Mode.OFF)  # the engine's own save
    join_threads("save-config")
    text = path.read_text()
    assert "unknown = 1" in text and 'mode = "off"' in text


@mac_only
def test_baseline_is_the_snapshot_the_window_opened_with(tmp_path, monkeypatch):
    ctrl, _ = make_ctrl(tmp_path, monkeypatch)
    fake_helper(
        tmp_path,
        monkeypatch,
        "import json,sys,time\n"
        "snap=json.load(open(sys.argv[sys.argv.index('--config')+1]))\n"
        "time.sleep(0.5)\n"
        "snap['keep_audio']=False\n"
        "print(json.dumps({'settings':'saved','values':snap}))\n",
    )
    threading.Timer(0.2, lambda: setattr(ctrl.cfg.detection, "mode", Mode.AUTO)).start()
    # the mode was changed from the menu while the window was open: not part of the result
    assert settings_window.run_settings(ctrl.cfg) == {"keep_audio": False}


@mac_only
def test_timeout_is_cancelled_and_releases_the_lock(tmp_path, monkeypatch):
    ctrl, _ = make_ctrl(tmp_path, monkeypatch)
    fake_helper(tmp_path, monkeypatch, "import time\ntime.sleep(60)\n")
    monkeypatch.setattr(settings_window, "SETTINGS_TIMEOUT_S", 0.3)
    monkeypatch.setattr(
        settings_window,
        "run_settings",
        lambda cfg, _orig=settings_window.run_settings: _orig(cfg, timeout=0.3),
    )
    monkeypatch.setattr(common, "run_settings", settings_window.run_settings)
    ctrl.open_settings_async()
    deadline = time.monotonic() + 30
    while ctrl._settings_lock.locked() and time.monotonic() < deadline:
        time.sleep(0.05)
    assert not ctrl._settings_lock.locked()
    assert ctrl.events.empty()  # a timeout is a cancel: nothing saved, no fallback


@mac_only
def test_extra_languages_pass_through(tmp_path, monkeypatch):
    ctrl, path = make_ctrl(tmp_path, monkeypatch)
    ctrl.cfg.transcription.languages = ["en", "fr"]
    fake_helper(
        tmp_path,
        monkeypatch,
        "import json,sys\n"
        "snap=json.load(open(sys.argv[sys.argv.index('--config')+1]))\n"
        "assert snap['languages']==['en','fr']\n"
        "snap['languages']=['ru','fr']\n"
        "print(json.dumps({'settings':'saved','values':snap}))\n",
    )
    ctrl.open_settings_async()
    assert next_event(ctrl, {"settings_saved", "notice", "settings_fallback"})[0] == (
        "settings_saved"
    )
    assert load_config(path).transcription.languages == ["ru", "fr"]


@mac_only
def test_quit_before_the_window_starts_never_spawns_the_helper(tmp_path, monkeypatch):
    ctrl, _ = make_ctrl(tmp_path, monkeypatch)
    fake_helper(tmp_path, monkeypatch, "pass\n")
    settings_window.close_settings()
    spawned = []
    monkeypatch.setattr(settings_window.subprocess, "Popen", lambda *a, **k: spawned.append(a))
    assert settings_window.run_settings(ctrl.cfg) is None
    assert spawned == []  # quit came first: the stub helper was never even started


def test_failed_write_rolls_back_and_keeps_the_mode(tmp_path, monkeypatch):
    ctrl, path = make_ctrl(tmp_path, monkeypatch)

    def boom(*_a, **_k):
        raise PermissionError("locked")

    monkeypatch.setattr(common, "save_settings", boom)
    monkeypatch.setattr(common, "run_settings", lambda _cfg: good(tmp_path))
    ctrl.open_settings_async()
    ev = next_event(ctrl, {"settings_saved", "settings_fallback", "notice"})
    assert ev[0] == "notice"
    assert "config.toml" in ev[2] and "folder" not in ev[2]  # not blamed on the transcripts folder
    assert str(tmp_path) not in ev[2]
    assert ctrl.cfg.detection.mode == Mode.ASK  # not applied: the file was not written
    assert ctrl.cfg.transcription.keep_audio is True and ctrl.cfg.live_captions is True
    assert ctrl.cfg.transcription.live is True  # rolled back
    assert settings_window.snapshot(ctrl.cfg)["model"] == "large-v3-turbo"


@mac_only
def test_write_error_does_not_overwrite_hand_edits(tmp_path, monkeypatch):
    """FileNotFoundError while config.toml exists is a write failure (a lost temp file), not
    "no file yet": no full Config.save over the user's file."""
    ctrl, path = make_ctrl(tmp_path, monkeypatch)
    before = path.read_text()

    def lost_temp(*_a, **_k):
        raise FileNotFoundError("temp file gone")

    monkeypatch.setattr(common, "save_settings", lost_temp)
    fake_helper(tmp_path, monkeypatch, reply({"settings": "saved", "values": good(tmp_path)}))
    ctrl.open_settings_async()
    ev = next_event(ctrl, {"settings_saved", "settings_fallback", "notice"})
    assert ev[0] == "notice"
    assert path.read_text() == before  # the hand-written comment and keys survive
    assert ctrl.cfg.detection.mode == Mode.ASK  # rolled back


@mac_only
def test_turning_off_keep_audio_deletes_nothing_until_startup(tmp_path, monkeypatch):
    from datetime import datetime, timedelta

    from recandcc.models import SessionInfo, Track, TriggerKind

    ctrl, _ = make_ctrl(tmp_path, monkeypatch)
    ctrl.cfg.output_dir = tmp_path / "old"
    d = ctrl.cfg.output_dir / "2026-10-01" / "s1"
    d.mkdir(parents=True)
    for f in ("me.wav", "others.wav", "transcript.md"):
        (d / f).write_bytes(b"x")
    ended = datetime.now().astimezone() - timedelta(days=3)
    SessionInfo(
        id="s1",
        directory=d,
        started_at=ended - timedelta(hours=1),
        trigger_kind=TriggerKind.CALL,
        ended_at=ended,
        tracks={Track.ME: "me.wav", Track.OTHERS: "others.wav"},
        transcribed=True,
    ).save()
    values = {"keep_audio": False}
    fake_helper(tmp_path, monkeypatch, reply({"settings": "saved", "values": values}))
    ctrl.open_settings_async()
    assert next_event(ctrl, {"settings_saved", "notice", "settings_fallback"})[0] == (
        "settings_saved"
    )
    assert ctrl.cfg.transcription.keep_audio is False
    assert len(list(d.glob("*.wav"))) == 2  # saving the setting deletes no recording
    ctrl._purge_leftover_audio()  # the startup purge is unchanged: it does
    assert not list(d.glob("*.wav"))


@mac_only
def test_engine_save_keeps_always_choices(tmp_path, monkeypatch):
    ctrl, path = make_ctrl(tmp_path, monkeypatch)
    ctrl.cfg.detection.app_modes["us.zoom"] = Mode.AUTO  # what "Always" does
    ctrl.engine._save_config()
    join_threads("save-config")
    assert load_config(path).detection.app_modes == {"us.zoom": Mode.AUTO}
    assert "unknown = 1" in path.read_text()


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX permissions")
def test_new_empty_folder_from_the_picker_becomes_owner_only(tmp_path):
    from recandcc.ui.common import _privatize_new_folder

    fresh, used = tmp_path / "fresh", tmp_path / "used"
    fresh.mkdir(mode=0o755)
    used.mkdir(mode=0o755)
    (used / "x.txt").write_text("keep")
    fresh.chmod(0o755)
    _privatize_new_folder(fresh)
    _privatize_new_folder(used)
    assert fresh.stat().st_mode & 0o777 == 0o700
    assert used.stat().st_mode & 0o777 == 0o755  # a folder with content is left alone


@mac_only
def test_reordered_languages_are_not_a_change(tmp_path, monkeypatch):
    ctrl, path = make_ctrl(tmp_path, monkeypatch)
    path.write_text('[transcription]\nlanguages = ["ru", "iw"]\n')
    ctrl.cfg = load_config(path)
    monkeypatch.setattr(common, "load_config", lambda: load_config(path))
    # the window hands languages back in its own order (en, ru, he first)
    values = {**settings_window.snapshot(ctrl.cfg), "languages": ["he", "ru"], "keep_audio": False}
    fake_helper(tmp_path, monkeypatch, reply({"settings": "saved", "values": values}))
    ctrl.open_settings_async()
    assert (
        next_event(ctrl, {"settings_saved", "settings_fallback", "notice"})[0] == "settings_saved"
    )
    text = path.read_text()
    assert '"iw"' in text and text.index('"ru"') < text.index('"iw"')  # spelling and order stay
    assert ctrl.cfg.transcription.languages == ["ru", "he"]
    assert ctrl.cfg.transcription.keep_audio is False


def test_only_unknown_languages_are_rejected_not_replaced_by_defaults():
    with pytest.raises(ValueError):
        validate_settings({"languages": ["xx", "yy"]})
    with pytest.raises(ValueError):
        validate_settings({"languages": ["en", "zz"]})


def test_hand_edited_unknown_languages_still_degrade_gracefully(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text('[transcription]\nlanguages = ["xx"]\n')
    assert load_config(path).transcription.languages == ["en", "ru"]  # defaults, with a warning


def test_run_settings_oserror_is_not_blamed_on_the_folder(tmp_path, monkeypatch):
    ctrl, _ = make_ctrl(tmp_path, monkeypatch)

    def boom(_cfg):
        raise OSError(28, "no space")

    monkeypatch.setattr(common, "run_settings", boom)
    ctrl.open_settings_async()
    ev = next_event(ctrl, {"notice"})
    assert ev[2] == "couldn't open settings: OSError"
