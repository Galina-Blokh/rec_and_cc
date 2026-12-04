"""Menu toggles save only their own key: hand edits to config.toml survive a menu save.

Stories: US-15, US-17.
"""

import errno
import os
import stat
import subprocess
import sys
import threading
import time
import tomllib
import types

import pytest

from recandcc import config
from recandcc.config import Config, load_config, save_keys
from recandcc.models import Mode
from recandcc.ui import common
from recandcc.ui.common import Controller

HAND_EDIT = "[summary]\nenabled = true\n"


class Monitor:
    def snapshot(self):
        return []


class Q:
    def submit(self, *_a, **_k):
        pass

    def pending(self):
        return 0


def _ctrl(tmp_path, monkeypatch):
    path = tmp_path / "config.toml"
    path.write_text('[detection]\nmode = "off"\n')
    cfg = load_config(path)
    monkeypatch.setattr(common, "CONFIG_PATH", path)
    monkeypatch.setattr(common, "load_config", lambda: load_config(path))
    ctrl = Controller(cfg, monitor=Monitor(), recorder=object(), tq=Q(), start_threads=False)
    path.write_text(path.read_text() + HAND_EDIT)  # edited by hand, not reloaded
    return ctrl, path


def _join(name: str = "save-config") -> None:
    for t in threading.enumerate():
        if t.name == name:
            t.join(5)


def _kept(path) -> dict:
    data = tomllib.loads(path.read_text())
    assert data["summary"]["enabled"] is True  # the hand edit survived
    assert data["detection"]["mode"] == "off"
    return data


def test_save_keys_writes_only_the_given_keys(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text('hotkey = "x"\n[transcription]\nlanguages = ["iw"]\n')
    save_keys(path, {"live_captions": False, "summary.max_tokens": 9})
    assert tomllib.loads(path.read_text()) == {
        "hotkey": "x",
        "live_captions": False,
        "transcription": {"languages": ["iw"]},  # the user's own spelling
        "summary": {"max_tokens": 9},
    }
    assert not list(tmp_path.glob(".*.tmp"))


def test_save_keys_none_removes_a_key_and_its_emptied_table(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text('[detection]\nmode = "off"\noutside_sensitivity = 25\n[x.y]\nz = 1\n')
    save_keys(path, {"detection.outside_sensitivity": None, "live_captions": False})
    data = tomllib.loads(path.read_text())
    assert data["detection"] == {"mode": "off"}  # the other key in the section survives
    assert data["live_captions"] is False
    save_keys(path, {"x.y.z": None})  # the last key: its table and emptied parents go too
    assert "x" not in tomllib.loads(path.read_text())


def test_save_keys_removing_an_absent_key_changes_nothing(tmp_path):
    path = tmp_path / "config.toml"
    text = '# my notes\n[detection]\nmode = "off"\n'
    path.write_text(text)
    mtime = path.stat().st_mtime
    assert save_keys(path, {"detection.outside_sensitivity": None, "nope.key": None}) == mtime
    assert path.read_text() == text  # not even rewritten: comments and all
    assert "nope" not in tomllib.loads(path.read_text())  # no table created


def test_menu_save_of_an_unset_value_removes_the_key(tmp_path, monkeypatch):
    ctrl, path = _ctrl(tmp_path, monkeypatch)
    path.write_text(
        path.read_text().replace('mode = "off"', 'mode = "off"\ninside_sensitivity = 50')
    )
    ctrl.cfg.detection.inside_sensitivity = None  # in memory: unset
    ctrl.save_settings("detection.inside_sensitivity")
    _join()
    data = _kept(path)
    assert "inside_sensitivity" not in data["detection"]


def test_save_keys_returns_the_mtime_and_keeps_a_symlink(tmp_path):
    real = tmp_path / "dotfiles" / "config.toml"
    real.parent.mkdir()
    real.write_text("[summary]\nenabled = true\n")
    link = tmp_path / "config.toml"
    try:
        link.symlink_to(real)
    except OSError:  # Windows without symlink rights
        pytest.skip("symlinks unavailable")
    mtime = save_keys(link, {"autostart": True})
    assert link.is_symlink() and mtime == real.stat().st_mtime
    assert tomllib.loads(real.read_text()) == {"summary": {"enabled": True}, "autostart": True}


def test_save_keys_removes_its_temp_file_on_failure(tmp_path, monkeypatch):
    path = tmp_path / "config.toml"
    path.write_text("autostart = false\n")

    def fail(*_a):
        raise OSError("disk full")

    monkeypatch.setattr("recandcc.config.os.replace", fail)
    with pytest.raises(OSError):
        save_keys(path, {"autostart": True})
    assert path.read_text() == "autostart = false\n"
    assert not list(tmp_path.glob(".*.tmp"))


def test_concurrent_save_keys_keep_both_keys(tmp_path, monkeypatch):
    """The app menu and the CLI write config.toml at once: neither loses the other's key,
    and neither trips over the other's temp file."""
    monkeypatch.setattr("recandcc.config.os.fsync", lambda _fd: None)  # test locking, not disk
    path = tmp_path / "config.toml"
    path.write_text("a = 0\nb = 0\n")
    errors: list[BaseException] = []
    start = threading.Barrier(2)

    def writer(key: str) -> None:
        try:
            start.wait(10)
            for i in range(50):
                save_keys(path, {key: i})
        except BaseException as e:  # noqa: BLE001 - reported below
            errors.append(e)

    threads = [threading.Thread(target=writer, args=(k,), daemon=True) for k in ("a", "b")]
    for t in threads:
        t.start()
    for t in threads:
        t.join(60)
        assert not t.is_alive(), "a writer is stuck (lock never released?)"
    assert errors == []
    assert tomllib.loads(path.read_text()) == {"a": 49, "b": 49}
    assert not list(tmp_path.glob(".*.tmp"))


def test_config_save_waits_for_the_save_keys_lock(tmp_path):
    """A full Config.save (first run, missing-file recovery) shares save_keys' lock file, so
    it can't land in the middle of a CLI read-modify-write."""
    path = tmp_path / "config.toml"
    path.write_text("autostart = true\n")
    held, release = threading.Event(), threading.Event()

    def hold() -> None:
        with config._file_lock(path.with_name(f".{path.name}.lock")):
            held.set()
            release.wait(10)

    holder = threading.Thread(target=hold, daemon=True)
    holder.start()
    assert held.wait(10)
    saver = threading.Thread(target=Config(autostart=False).save, args=(path,), daemon=True)
    saver.start()
    saver.join(0.3)
    assert saver.is_alive()  # blocked on the lock
    assert path.read_text() == "autostart = true\n"
    release.set()
    for t in (holder, saver):
        t.join(10)
        assert not t.is_alive()
    assert tomllib.loads(path.read_text())["autostart"] is False


def test_config_save_keeps_a_symlink(tmp_path):
    real = tmp_path / "dotfiles" / "config.toml"
    real.parent.mkdir()
    real.write_text("autostart = false\n")
    link = tmp_path / "config.toml"
    try:
        link.symlink_to(real)
    except OSError:  # Windows without symlink rights
        pytest.skip("symlinks unavailable")
    Config(autostart=True).save(link)
    assert link.is_symlink()
    assert tomllib.loads(real.read_text())["autostart"] is True


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX file modes")
def test_first_save_creates_a_private_dir_and_file(tmp_path):
    path = tmp_path / "RecAndCC" / "config.toml"
    Config().save(path)
    assert stat.S_IMODE(path.parent.stat().st_mode) == 0o700
    assert stat.S_IMODE(path.stat().st_mode) == 0o600


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX file modes")
def test_save_keeps_an_existing_dir_mode(tmp_path):
    folder = tmp_path / "RecAndCC"
    folder.mkdir()
    folder.chmod(0o755)
    Config().save(folder / "config.toml")
    assert stat.S_IMODE(folder.stat().st_mode) == 0o755


def _flaky_replace(monkeypatch, failures: int) -> list:
    """os.replace that fails with PermissionError ``failures`` times (a reader on Windows)."""
    real = os.replace
    calls: list = []

    def replace(src, dst):
        calls.append(src)
        if len(calls) <= failures:
            raise PermissionError("file in use")
        real(src, dst)

    monkeypatch.setattr(config.sys, "platform", "win32")
    monkeypatch.setattr(config.os, "replace", replace)
    monkeypatch.setattr(config.time, "sleep", lambda _s: None)
    return calls


def test_windows_replace_retries_while_the_file_is_open(tmp_path, monkeypatch):
    path = tmp_path / "config.toml"
    path.write_text("autostart = false\n")
    calls = _flaky_replace(monkeypatch, failures=2)
    config._write_atomic(path, b"autostart = true\n")
    assert len(calls) == 3
    assert path.read_text() == "autostart = true\n"
    assert not list(tmp_path.glob(".*.tmp"))


def test_windows_replace_gives_up_and_cleans_up(tmp_path, monkeypatch):
    path = tmp_path / "config.toml"
    path.write_text("autostart = false\n")
    calls = _flaky_replace(monkeypatch, failures=99)
    with pytest.raises(PermissionError):
        config._write_atomic(path, b"autostart = true\n")
    assert len(calls) == 5  # four retries, then the final attempt
    assert path.read_text() == "autostart = false\n"
    assert not list(tmp_path.glob(".*.tmp"))


def test_replace_does_not_retry_off_windows(tmp_path, monkeypatch):
    path = tmp_path / "config.toml"
    path.write_text("autostart = false\n")
    calls = _flaky_replace(monkeypatch, failures=1)
    monkeypatch.setattr(config.sys, "platform", "linux")
    with pytest.raises(PermissionError):
        config._write_atomic(path, b"autostart = true\n")
    assert len(calls) == 1


def test_write_error_does_not_overwrite_hand_edits(tmp_path, monkeypatch):
    ctrl, path = _ctrl(tmp_path, monkeypatch)
    before = path.read_text()

    def lost_temp(*_a):
        raise FileNotFoundError("temp file gone")

    monkeypatch.setattr(common, "save_keys", lost_temp)
    ctrl.cfg.live_captions = False
    ctrl.write_settings("live_captions")
    assert path.read_text() == before  # no full cfg.save over the user's file
    reason = f"config.toml could not be written. {common.UNSAVED_NOTE}"  # captions: kept
    assert ctrl.events.get_nowait() == ("notice", "Settings not saved", reason)


def test_cli_autostart_keeps_hand_edits(tmp_path, monkeypatch):
    from recandcc import autostart, cli

    path = tmp_path / "config.toml"
    path.write_text(HAND_EDIT)
    monkeypatch.setattr(cli, "CONFIG_PATH", path)
    monkeypatch.setattr(autostart, "enable", lambda: None)
    monkeypatch.setattr(autostart, "describe", lambda: "on")
    assert cli.cmd_autostart(types.SimpleNamespace(action="on")) == 0
    data = tomllib.loads(path.read_text())
    assert data == {"summary": {"enabled": True}, "autostart": True}


@pytest.mark.parametrize(
    ("key", "value"),
    [("live_captions", False), ("autostart", True), ("transcription.audio_retention_days", 7)],
)
def test_menu_setting_keeps_unrelated_hand_edits(tmp_path, monkeypatch, key, value):
    ctrl, path = _ctrl(tmp_path, monkeypatch)
    *parent, leaf = key.split(".")
    setattr(getattr(ctrl.cfg, parent[0]) if parent else ctrl.cfg, leaf, value)
    ctrl.save_settings(key)
    _join()
    data = _kept(path)
    assert (data[parent[0]] if parent else data)[leaf] == value


def test_language_menu_keeps_unrelated_hand_edits(tmp_path, monkeypatch):
    ctrl, path = _ctrl(tmp_path, monkeypatch)
    ctrl.toggle_language("he")
    _join()
    assert "he" in _kept(path)["transcription"]["languages"]


def test_unparseable_config_is_left_alone_with_a_notice(tmp_path, monkeypatch):
    ctrl, path = _ctrl(tmp_path, monkeypatch)
    path.write_text("[summary\n")  # mid-edit
    ctrl.cfg.live_captions = False
    ctrl.save_settings("live_captions")
    _join()
    assert path.read_text() == "[summary\n"
    reason = f"config.toml could not be parsed. {common.UNSAVED_NOTE}"  # captions: kept
    assert ctrl.events.get_nowait() == ("notice", "Settings not saved", reason)


def test_missing_config_is_created(tmp_path, monkeypatch):
    ctrl, path = _ctrl(tmp_path, monkeypatch)
    path.unlink()
    ctrl.cfg.live_captions = False
    ctrl.save_settings("live_captions")
    _join()
    assert load_config(path).live_captions is False


def test_retention_choice_saves_its_key_and_purges(tmp_path, monkeypatch):
    ctrl, path = _ctrl(tmp_path, monkeypatch)
    purged: list[int] = []
    monkeypatch.setattr(ctrl, "purge_audio_now", lambda days=None: purged.append(days))
    ctrl.set_retention(7)
    assert ctrl.cfg.transcription.audio_retention_days == 7  # in memory at once: the check
    _join("retention-set")
    assert _kept(path)["transcription"]["audio_retention_days"] == 7
    assert purged == [7]  # after the save, with the new value


def test_retention_is_not_purged_when_the_save_fails(tmp_path, monkeypatch):
    ctrl, path = _ctrl(tmp_path, monkeypatch)
    purged: list[int] = []
    monkeypatch.setattr(ctrl, "purge_audio_now", lambda _days=None: purged.append(1))

    def unwritable(*_a):
        raise OSError("read-only")

    monkeypatch.setattr(common, "save_keys", unwritable)
    before = path.read_text()
    ctrl.set_retention(1)
    _join("retention-set")
    assert path.read_text() == before
    assert purged == []  # no audio deleted under a setting that was not saved
    assert ctrl.cfg.transcription.audio_retention_days == 0  # the menu shows what is saved
    events = [ctrl.events.get_nowait() for _ in range(ctrl.events.qsize())]
    assert events[-1] == ("retention_changed",)  # after the revert: the menus re-render


def test_two_failed_retention_clicks_leave_the_value_on_disk(tmp_path, monkeypatch):
    ctrl, path = _ctrl(tmp_path, monkeypatch)
    path.write_text(path.read_text() + "[transcription]\naudio_retention_days = 90\n")
    ctrl.cfg.transcription.audio_retention_days = 90
    monkeypatch.setattr(ctrl, "purge_audio_now", lambda _days=None: [])
    go = threading.Event()

    def failing_save(*_a):  # config.toml not writable; the second save queues behind it
        assert go.wait(5)
        raise OSError("read-only")

    monkeypatch.setattr(common, "save_keys", failing_save)
    ctrl.set_retention(7)
    ctrl.set_retention(30)  # the value before it is the unsaved 7
    go.set()
    _join("retention-set")  # both workers
    assert ctrl.cfg.transcription.audio_retention_days == 90  # what config.toml holds


def test_menu_purge_uses_its_own_value_not_a_newer_click(tmp_path, monkeypatch):
    ctrl, _path = _ctrl(tmp_path, monkeypatch)
    calls: list[tuple] = []
    monkeypatch.setattr(common, "purge_old_audio", lambda d, days: calls.append((d, days)) or [])
    ctrl.cfg.transcription.audio_retention_days = 1  # click B, assigned after A's check
    ctrl.purge_audio_now(30)  # A's purge
    assert calls == [(ctrl.cfg.output_dir, 30)]  # A's value, not B's live 1
    save_keys(_path, {"transcription.audio_retention_days": 1})  # B saved
    ctrl.purge_audio_now()  # startup / hourly: the current setting
    assert calls[-1] == (ctrl.cfg.output_dir, 1)
    asked: list = []
    monkeypatch.setattr(ctrl, "purge_audio_now", lambda days=None: asked.append(days) or [])
    ctrl.set_retention(30)
    _join("retention-set")
    assert asked == [30]  # the worker passes its own value


def test_unreadable_config_after_a_failed_retention_save_purges_nothing(tmp_path, monkeypatch):
    ctrl, path = _ctrl(tmp_path, monkeypatch)
    purged: list = []
    monkeypatch.setattr(ctrl, "purge_audio_now", lambda days=None: purged.append(days))
    path.write_text("[summary\n")  # mid-edit: neither saved nor readable
    ctrl.set_retention(30)
    _join("retention-set")
    assert path.read_text() == "[summary\n" and purged == []
    # nothing on disk to restore: memory keeps the click until the next readable reload
    assert ctrl.cfg.transcription.audio_retention_days == 30
    events = [ctrl.events.get_nowait() for _ in range(ctrl.events.qsize())]
    assert events[-1] == ("retention_changed",)


def test_menu_purge_posts_a_count_only_notice(tmp_path, monkeypatch):
    ctrl, _path = _ctrl(tmp_path, monkeypatch)
    wavs = [tmp_path / "a" / "me.wav", tmp_path / "a" / "others.wav", tmp_path / "b" / "me.wav"]
    monkeypatch.setattr(ctrl, "purge_audio_now", lambda _days=None: wavs)
    ctrl.set_retention(1)
    _join("retention-set")
    events = [ctrl.events.get_nowait() for _ in range(ctrl.events.qsize())]
    assert ("notice", "Delete audio after", "Deleted audio of 2 sessions") in events


def test_superseded_retention_choice_does_not_purge(tmp_path, monkeypatch):
    ctrl, _path = _ctrl(tmp_path, monkeypatch)
    purged: list[int] = []
    monkeypatch.setattr(ctrl, "purge_audio_now", lambda _days=None: purged.append(1))

    def slow_save(*keys, **_kw):  # the user picks Never while "1 day" is being saved
        ctrl.cfg.transcription.audio_retention_days = 0
        return dict.fromkeys(keys, 1)

    monkeypatch.setattr(ctrl, "_write_settings", slow_save)
    ctrl.set_retention(1)
    _join("retention-set")
    assert purged == []  # the stale "1 day" purge is skipped; Never's own call decides


def test_retention_click_survives_a_reload_before_its_save(tmp_path, monkeypatch):
    ctrl, path = _ctrl(tmp_path, monkeypatch)
    monkeypatch.setattr(ctrl, "purge_audio_now", lambda _days=None: None)
    go, real = threading.Event(), ctrl._write_settings

    def blocked_save(*keys, **kw):  # the worker hasn't written yet
        assert go.wait(5)
        return real(*keys, **kw)

    monkeypatch.setattr(ctrl, "_write_settings", blocked_save)
    path.write_text(path.read_text() + "[transcription]\naudio_retention_days = 0\n")
    ctrl._config_mtime = -1.0  # config.toml changed on disk, still with the old value
    ctrl.set_retention(7)
    ctrl._maybe_reload_config()
    assert ctrl.cfg.transcription.audio_retention_days == 7  # the click is kept
    go.set()
    _join("retention-set")
    assert _kept(path)["transcription"]["audio_retention_days"] == 7
    assert ctrl._dirty == {}


def _fake_autostart(monkeypatch, module) -> None:
    state = {"on": False}
    monkeypatch.setattr(module.autostart, "is_enabled", lambda: state["on"])
    monkeypatch.setattr(module.autostart, "enable", lambda: state.update(on=True))


@pytest.mark.parametrize("foreign_login", [False, True])
def test_tray_toggles_keep_hand_edits(tmp_path, monkeypatch, foreign_login):
    stubs = {
        "pystray": types.SimpleNamespace(Icon=None, MenuItem=None, Menu=None),
        "PIL": types.SimpleNamespace(Image=None, ImageDraw=None),
    }
    for name, mod in stubs.items():
        monkeypatch.setitem(sys.modules, name, mod)
    monkeypatch.delitem(sys.modules, "recandcc.ui.tray", raising=False)
    from recandcc.ui import tray

    try:
        ctrl, path = _ctrl(tmp_path, monkeypatch)
        app = tray.TrayApp.__new__(tray.TrayApp)
        app.ctrl, app.cfg, app._live_id = ctrl, ctrl.cfg, None
        app.captions = types.SimpleNamespace(post=lambda *_a: None)
        _fake_autostart(monkeypatch, tray)
        app._login_enabled = False
        notices = []
        app._notify = lambda title, message: notices.append((title, message))
        if foreign_login:

            def conflict():
                raise tray.autostart.LoginEntryConflict()

            monkeypatch.setattr(tray.autostart, "enable", conflict)
        original_login = _kept(path).get("autostart")
        app._toggle_captions()
        _join()
        app._toggle_login(False)
        _join()
        data = _kept(path)
        assert data["live_captions"] is False
        if foreign_login:
            assert data.get("autostart") == original_login and not app._login_enabled
            assert notices == [("Launch at login", str(tray.autostart.LoginEntryConflict()))]
        else:
            assert data["autostart"] is True and app._login_enabled
    finally:
        sys.modules.pop("recandcc.ui.tray", None)  # don't leak the module built on stubs


@pytest.mark.skipif(sys.platform != "darwin", reason="rumps menu")
def test_mac_toggles_keep_hand_edits(tmp_path, monkeypatch):
    from recandcc.ui import mac

    ctrl, path = _ctrl(tmp_path, monkeypatch)
    app = mac.MacApp.__new__(mac.MacApp)
    app.ctrl, app.cfg, app.captions = ctrl, ctrl.cfg, None
    app._render_retention = lambda: None
    monkeypatch.setattr(ctrl, "purge_audio_now", lambda *_a: None)
    _fake_autostart(monkeypatch, mac)
    app._toggle_captions(types.SimpleNamespace(state=1))
    _join()
    app._toggle_login(types.SimpleNamespace(state=0))
    _join()
    app._set_retention(types.SimpleNamespace(retention_days=30))
    _join("retention-set")
    data = _kept(path)
    assert data["live_captions"] is False and data["autostart"] is True
    assert data["transcription"]["audio_retention_days"] == 30


def test_save_keys_from_another_process_keeps_both_keys(tmp_path):
    """The CLI is a separate process: the lock file serializes it with the app's writes."""
    path = tmp_path / "config.toml"
    path.write_text("a = 0\nb = 0\n")
    ready, go = tmp_path / "ready", tmp_path / "go"
    code = (
        "import sys, time\nfrom pathlib import Path\nfrom recandcc.config import save_keys\n"
        "path, ready, go = map(Path, sys.argv[1:4])\n"
        "ready.touch()\n"
        "end = time.monotonic() + 30\n"
        "while not go.exists():\n"
        "    if time.monotonic() > end:\n        sys.exit(3)\n"
        "    time.sleep(0.005)\n"
        "for i in range(50):\n    save_keys(path, {'b': i})\n"
    )
    child = subprocess.Popen([sys.executable, "-c", code, str(path), str(ready), str(go)])
    try:
        end = time.monotonic() + 60  # interpreter start-up and the import
        while not ready.exists():
            assert child.poll() is None, "child exited early"
            assert time.monotonic() < end, "child never got ready"
            time.sleep(0.01)
        go.touch()  # both sides start writing together
        for i in range(50):
            save_keys(path, {"a": i})
        assert child.wait(60) == 0
    finally:
        if child.poll() is None:
            child.kill()
            child.wait()
    assert tomllib.loads(path.read_text()) == {"a": 49, "b": 49}


class _Clock:
    """Fake time: sleep advances monotonic, so lock timeouts cost no real time."""

    def __init__(self) -> None:
        self.now = 0.0

    def monotonic(self) -> float:
        return self.now

    def sleep(self, s: float) -> None:
        self.now += s


@pytest.fixture
def fake_clock(monkeypatch):
    clock = _Clock()
    monkeypatch.setattr(config.time, "monotonic", clock.monotonic)
    monkeypatch.setattr(config.time, "sleep", clock.sleep)
    monkeypatch.setattr(config, "LOCK_TIMEOUT", 1.0)
    return clock


def _fake_fcntl(monkeypatch, held: list[bool]):
    calls = []
    fake = types.SimpleNamespace(LOCK_EX=1, LOCK_NB=2, LOCK_UN=8)

    def flock(fd, op):
        calls.append(op)
        if op & fake.LOCK_NB and held[0]:
            raise BlockingIOError(11, "held")

    fake.flock = flock
    monkeypatch.setitem(sys.modules, "fcntl", fake)
    monkeypatch.setattr(sys, "platform", "linux")
    return calls


def test_posix_lock_times_out_when_held(tmp_path, monkeypatch, fake_clock):
    _fake_fcntl(monkeypatch, [True])
    with pytest.raises(config.ConfigLockTimeout), config._file_lock(tmp_path / "x.lock"):
        pytest.fail("must not acquire")
    assert fake_clock.now >= 1.0
    assert issubclass(config.ConfigLockTimeout, OSError)


def test_posix_lock_acquires_when_released(tmp_path, monkeypatch, fake_clock):
    held = [True]
    calls = _fake_fcntl(monkeypatch, held)
    orig_sleep = config.time.sleep

    def sleep(s):
        orig_sleep(s)
        held[0] = False  # the holder lets go after the first wait

    monkeypatch.setattr(config.time, "sleep", sleep)
    with config._file_lock(tmp_path / "x.lock"):
        pass
    assert calls[-1] == 8  # unlocked on exit


def _fake_msvcrt(monkeypatch, fail_times: float, err: int = errno.EACCES):
    state = {"n": 0}
    fake = types.SimpleNamespace(LK_NBLCK=2, LK_UNLCK=0, unlocked=False)

    def locking(fd, mode, nbytes):
        if mode == fake.LK_UNLCK:
            fake.unlocked = True
            return
        state["n"] += 1
        if state["n"] <= fail_times:
            raise OSError(err, "held")

    fake.locking = locking
    monkeypatch.setitem(sys.modules, "msvcrt", fake)
    monkeypatch.setattr(sys, "platform", "win32")
    return fake


def test_windows_lock_retries_then_succeeds(tmp_path, monkeypatch, fake_clock):
    fake = _fake_msvcrt(monkeypatch, 3, errno.EDEADLK)
    with config._file_lock(tmp_path / "x.lock"):
        pass
    assert fake.unlocked
    assert 0 < fake_clock.now < 1.0


def test_windows_lock_times_out(tmp_path, monkeypatch, fake_clock):
    fake = _fake_msvcrt(monkeypatch, float("inf"))
    with pytest.raises(config.ConfigLockTimeout), config._file_lock(tmp_path / "x.lock"):
        pytest.fail("must not acquire")
    assert not fake.unlocked
    assert fake_clock.now >= 1.0


def test_windows_lock_other_errors_propagate(tmp_path, monkeypatch, fake_clock):
    _fake_msvcrt(monkeypatch, float("inf"), errno.EBADF)
    with pytest.raises(OSError) as ei, config._file_lock(tmp_path / "x.lock"):
        pass
    assert not isinstance(ei.value, config.ConfigLockTimeout)


def test_write_atomic_logs_chmod_failure(tmp_path, monkeypatch, caplog):
    path = tmp_path / "config.toml"
    path.write_text("a = 1\n")

    def boom(*a, **k):
        raise OSError(errno.EPERM, "nope")

    monkeypatch.setattr(config.os, "chmod", boom)
    with caplog.at_level("DEBUG", logger=config.log.name):
        config._write_atomic(path, b"a = 2\n")
    assert path.read_text() == "a = 2\n"
    assert "config.toml" in caplog.text


@pytest.mark.parametrize(
    ("exc", "message"),
    [
        (config.ConfigLockTimeout("locked"), "config.toml is locked by another process"),
        (OSError(errno.EIO, "disk"), "config.toml could not be written"),
    ],
)
def test_failed_menu_save_restores_the_old_value(tmp_path, monkeypatch, caplog, exc, message):
    ctrl, path = _ctrl(tmp_path, monkeypatch)
    before = path.read_text()

    def fail(*_a):
        raise exc

    monkeypatch.setattr(common, "save_keys", fail)
    tr = ctrl.cfg.transcription
    assert tr.audio_retention_days == 0
    tr.audio_retention_days = 7  # the click
    ctrl.save_settings("transcription.audio_retention_days")
    _join()
    assert tr.audio_retention_days == 0  # back to what config.toml says
    assert path.read_text() == before
    assert ctrl.events.get_nowait() == ("notice", "Settings not saved", message)
    assert not ctrl._dirty  # dirty mark cleared
    if isinstance(exc, config.ConfigLockTimeout):
        assert all(r.exc_info is None for r in caplog.records)


def _join_all() -> None:
    for _ in range(3):  # a save may start another save's thread while it runs
        _join()


def test_a_failed_save_keeps_a_newer_queued_click(tmp_path, monkeypatch):
    """Click 1's save times out while click 2's save waits on _save_lock: the rollback of
    save 1 must not put the old value back, or save 2 would write it and lose click 2."""
    ctrl, path = _ctrl(tmp_path, monkeypatch)
    tr = ctrl.cfg.transcription
    real = common.save_keys
    calls = []

    def first_fails(p, values):
        calls.append(dict(values))
        if len(calls) == 1:
            tr.audio_retention_days = 30  # click 2, while save 1 waits on the file lock
            ctrl.save_settings("transcription.audio_retention_days")  # queued on _save_lock
            raise config.ConfigLockTimeout("locked")
        return real(p, values)

    monkeypatch.setattr(common, "save_keys", first_fails)
    tr.audio_retention_days = 7  # click 1
    ctrl.save_settings("transcription.audio_retention_days")
    _join_all()
    assert calls == [
        {"transcription.audio_retention_days": 7},
        {"transcription.audio_retention_days": 30},
    ]
    assert tr.audio_retention_days == 30  # the latest click survives in memory ...
    assert _kept(path)["transcription"]["audio_retention_days"] == 30  # ... and on disk
    assert not ctrl._dirty


def test_a_failed_save_restores_only_when_no_other_save_is_pending(tmp_path, monkeypatch):
    """Toggled away and back: memory equals what save 1 tried, but save 2 is still pending."""
    ctrl, path = _ctrl(tmp_path, monkeypatch)
    tr = ctrl.cfg.transcription
    real = common.save_keys
    calls = []

    def first_fails(p, values):
        calls.append(dict(values))
        if len(calls) == 1:
            ctrl.save_settings("transcription.audio_retention_days")  # same value, queued
            raise config.ConfigLockTimeout("locked")
        return real(p, values)

    monkeypatch.setattr(common, "save_keys", first_fails)
    tr.audio_retention_days = 7
    ctrl.save_settings("transcription.audio_retention_days")
    _join_all()
    assert len(calls) == 2
    assert tr.audio_retention_days == 7
    assert _kept(path)["transcription"]["audio_retention_days"] == 7


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("live_captions", False),
        ("autostart", True),
        ("detection.room_listening", True),
        ("detection.mode", "auto"),
        ("detection.app_modes", {"us.zoom.xos": "off"}),
        ("transcription.names_from_call_app", True),
    ],
)
def test_a_failed_save_keeps_keys_whose_effect_already_happened(tmp_path, monkeypatch, key, value):
    """The login item / captions panel / recording / room mic already followed the click:
    putting the old value back would undo it only on paper, or resume recording."""
    ctrl, path = _ctrl(tmp_path, monkeypatch)
    before = path.read_text()

    def fail(*_a):
        raise config.ConfigLockTimeout("locked")

    monkeypatch.setattr(common, "save_keys", fail)
    *parents, leaf = key.split(".")
    owner = ctrl.cfg
    for name in parents:
        owner = getattr(owner, name)
    setattr(owner, leaf, value)
    ctrl.save_settings(key)
    _join()
    assert getattr(owner, leaf) == value
    assert path.read_text() == before
    assert ctrl.events.get_nowait()[:2] == ("notice", "Settings not saved")


def test_cli_autostart_changes_nothing_when_the_save_fails(tmp_path, monkeypatch, capsys):
    from recandcc import autostart, cli

    path = tmp_path / "config.toml"  # missing: load_config creates it, under the lock
    monkeypatch.setattr(cli, "CONFIG_PATH", path)
    calls = _fake_login_item(monkeypatch, autostart)

    def locked(*_a, **_k):
        raise config.ConfigLockTimeout("locked")

    monkeypatch.setattr(config.Config, "save", locked)
    assert cli.cmd_autostart(types.SimpleNamespace(action="on")) == 1
    assert calls == []  # the login item follows only a saved config.toml
    assert "launch at login not changed" in capsys.readouterr().err


def _fake_login_item(monkeypatch, autostart, on: bool = False) -> list:
    """Never touch the real LaunchAgent / Run key: every login-item call is faked."""
    calls: list = []
    state = {"on": on}
    monkeypatch.setattr(autostart, "enable", lambda: (calls.append("on"), state.update(on=True)))
    monkeypatch.setattr(autostart, "disable", lambda: (calls.append("off"), state.update(on=False)))
    monkeypatch.setattr(autostart, "is_enabled", lambda: state["on"])
    monkeypatch.setattr(autostart, "describe", lambda: "faked")
    return calls


@pytest.mark.parametrize("action", ["on", "off"])
@pytest.mark.parametrize("broken", ["locked", "invalid"])
def test_cli_autostart_failed_save_leaves_the_file_and_login_item(
    tmp_path, monkeypatch, capsys, action, broken
):
    from recandcc import autostart, cli

    path = tmp_path / "config.toml"
    path.write_text("[summary\n" if broken == "invalid" else "autostart = false\n")
    before = path.read_bytes()
    monkeypatch.setattr(cli, "CONFIG_PATH", path)
    calls = _fake_login_item(monkeypatch, autostart, on=action == "off")
    if broken == "locked":

        def locked(*_a, **_k):
            raise config.ConfigLockTimeout("locked")

        monkeypatch.setattr(cli, "save_keys", locked)
    assert cli.cmd_autostart(types.SimpleNamespace(action=action)) == 1
    assert calls == []
    assert path.read_bytes() == before
    assert "launch at login not changed" in capsys.readouterr().err


@pytest.mark.parametrize("foreign_login", [False, True])
def test_cli_autostart_reverts_the_config_when_the_login_item_fails(
    tmp_path, monkeypatch, capsys, foreign_login
):
    from recandcc import autostart, cli

    path = tmp_path / "config.toml"
    path.write_text("autostart = false\n")
    monkeypatch.setattr(cli, "CONFIG_PATH", path)
    _fake_login_item(monkeypatch, autostart)

    def broken():
        if foreign_login:
            raise autostart.LoginEntryConflict()
        raise OSError("launchctl failed")

    monkeypatch.setattr(autostart, "enable", broken)
    assert cli.cmd_autostart(types.SimpleNamespace(action="on")) == 1
    assert tomllib.loads(path.read_text())["autostart"] is False  # still matches the OS
    message = capsys.readouterr().err
    assert "Can't change launch at login" in message
    if foreign_login:
        assert str(autostart.LoginEntryConflict()) in message


@pytest.mark.parametrize(
    ("action", "text"),
    [("on", "autostart = false\n"), ("off", "autostart = true\n"), ("on", HAND_EDIT)],
)
def test_cli_autostart_revert_restores_the_previous_config_value(
    tmp_path, monkeypatch, capsys, action, text
):
    """The login item can't be changed: config.toml goes back to exactly what it said
    (no key at all stays no key), not to the opposite of the action."""
    from recandcc import autostart, cli

    path = tmp_path / "config.toml"
    path.write_text(text)
    monkeypatch.setattr(cli, "CONFIG_PATH", path)
    _fake_login_item(monkeypatch, autostart, on=action == "off")

    def broken():
        raise PermissionError("login item")

    monkeypatch.setattr(autostart, "enable" if action == "on" else "disable", broken)
    assert cli.cmd_autostart(types.SimpleNamespace(action=action)) == 1
    assert tomllib.loads(path.read_text()) == tomllib.loads(text)
    assert "Can't change launch at login" in capsys.readouterr().err


def test_a_failed_save_keeps_a_newer_unsaved_click(tmp_path, monkeypatch):
    """The value check on its own: memory changed while save 1 waited (the macOS retention
    menu marks the key only when its worker thread starts), no other save pending yet."""
    ctrl, path = _ctrl(tmp_path, monkeypatch)
    tr = ctrl.cfg.transcription

    def first_fails(p, values):
        tr.audio_retention_days = 30  # click 2: memory only, its save not started yet
        raise config.ConfigLockTimeout("locked")

    monkeypatch.setattr(common, "save_keys", first_fails)
    tr.audio_retention_days = 7
    ctrl.save_settings("transcription.audio_retention_days")
    _join()
    assert tr.audio_retention_days == 30


def test_a_failed_mode_save_keeps_both_mode_keys(tmp_path, monkeypatch):
    """The engine saves detection.mode and detection.app_modes together."""
    ctrl, path = _ctrl(tmp_path, monkeypatch)
    det = ctrl.cfg.detection

    def fail(*_a):
        raise config.ConfigLockTimeout("locked")

    monkeypatch.setattr(common, "save_keys", fail)
    det.mode, det.app_modes = Mode.AUTO, {"us.zoom.xos": Mode.OFF}
    ctrl.save_settings("detection.mode", "detection.app_modes")
    _join()
    assert (det.mode, det.app_modes) == (Mode.AUTO, {"us.zoom.xos": Mode.OFF})
    assert ctrl._unsaved == {"detection.mode", "detection.app_modes"}


def _toml(value) -> str:
    return f'"{value}"' if isinstance(value, str) else str(value).lower()


@pytest.mark.parametrize(
    ("key", "on_disk", "click"),
    [
        ("detection.mode", Mode.AUTO, Mode.OFF),
        ("detection.room_listening", True, False),
        ("live_captions", True, False),
        ("transcription.names_from_call_app", True, False),
    ],
)
def test_an_unsaved_click_survives_a_reload_and_is_saved_later(
    tmp_path, monkeypatch, key, on_disk, click
):
    """Mode -> Off, the save times out because the CLI holds the lock; the CLI then writes
    config.toml. The reload must not bring auto-recording (or the room mic) back, and a
    later refresh writes Off once the lock is free."""
    *parents, leaf = key.split(".")
    line = f"{leaf} = {_toml(on_disk)}\n"
    path = tmp_path / "config.toml"
    path.write_text(f"[{parents[0]}]\n{line}" if parents else line)
    monkeypatch.setattr(common, "CONFIG_PATH", path)
    monkeypatch.setattr(common, "load_config", lambda: load_config(path))
    cfg = load_config(path)
    ctrl = Controller(cfg, monitor=Monitor(), recorder=object(), tq=Q(), start_threads=False)
    owner = cfg
    for name in parents:
        owner = getattr(owner, name)
    real = common.save_keys

    def locked(*_a):
        raise config.ConfigLockTimeout("locked")

    monkeypatch.setattr(common, "save_keys", locked)
    setattr(owner, leaf, click)  # the click; its effect already happened
    ctrl.save_settings(key)
    _join()
    ev = ctrl.events.get_nowait()
    assert ev[:2] == ("notice", "Settings not saved") and common.UNSAVED_NOTE in ev[2]
    # the CLI that held the lock writes config.toml: its mtime changes
    path.write_text(path.read_text() + "[summary]\nenabled = true\n")
    os.utime(path, (ctrl._config_mtime + 5, ctrl._config_mtime + 5))
    ctrl._retry_unsaved()  # still locked: quiet, no second notice
    assert ctrl.events.empty()
    ctrl._maybe_reload_config()
    assert cfg.summary.enabled is True  # the reload ran ...
    assert getattr(owner, leaf) == click  # ... and kept the unsaved click
    monkeypatch.setattr(common, "save_keys", real)  # lock released
    ctrl._refresh()  # the next refresh retries the save
    assert ctrl._unsaved == set()
    data = tomllib.loads(path.read_text())
    for name in parents:
        data = data[name]
    assert data[leaf] == click and data.get("enabled", True)  # written, hand edit kept
    path.write_text(path.read_text())
    os.utime(path, (ctrl._config_mtime + 10, ctrl._config_mtime + 10))
    ctrl._maybe_reload_config()
    assert getattr(owner, leaf) == click  # memory and disk agree


def test_a_successful_click_save_clears_the_unsaved_mark(tmp_path, monkeypatch):
    ctrl, path = _ctrl(tmp_path, monkeypatch)
    real = common.save_keys

    def locked(*_a):
        raise config.ConfigLockTimeout("locked")

    monkeypatch.setattr(common, "save_keys", locked)
    ctrl.cfg.detection.room_listening = True
    ctrl.save_settings("detection.room_listening")
    _join()
    assert ctrl._unsaved == {"detection.room_listening"}
    monkeypatch.setattr(common, "save_keys", real)
    ctrl.cfg.detection.room_listening = False
    ctrl.save_settings("detection.room_listening")
    _join()
    assert ctrl._unsaved == set()
    assert _kept(path)["detection"]["room_listening"] is False


def test_retention_purges_only_after_a_successful_save(tmp_path, monkeypatch):
    """A retention value whose save failed must never delete audio."""
    ctrl, path = _ctrl(tmp_path, monkeypatch)
    purged = []
    monkeypatch.setattr(common, "purge_old_audio", lambda _out, days: purged.append(days))
    real = common.save_keys

    def locked(*_a):
        raise config.ConfigLockTimeout("locked")

    monkeypatch.setattr(common, "save_keys", locked)
    tr = ctrl.cfg.transcription
    ctrl.set_retention(1)
    _join("retention-set")
    assert purged == [] and tr.audio_retention_days == 0  # not saved: rolled back, no purge
    monkeypatch.setattr(common, "save_keys", real)
    ctrl.set_retention(7)
    _join("retention-set")
    assert purged == [7]
    assert _kept(path)["transcription"]["audio_retention_days"] == 7


def test_hourly_purge_waits_while_a_retention_save_is_pending(tmp_path, monkeypatch):
    ctrl, path = _ctrl(tmp_path, monkeypatch)
    purged = []
    monkeypatch.setattr(common, "purge_old_audio", lambda _out, days: purged.append(days))
    ctrl.cfg.transcription.audio_retention_days = 1
    ctrl._mark_dirty([common.RETENTION_KEY], 1)  # clicked, save still waiting on the lock
    ctrl.purge_audio_now()
    assert purged == []
    save_keys(path, {"transcription.audio_retention_days": 1})  # the save ran
    ctrl._mark_dirty([common.RETENTION_KEY], -1)
    ctrl.purge_audio_now()
    assert purged == [1]


def test_menu_purge_uses_the_value_written_not_the_click(tmp_path, monkeypatch):
    ctrl, _path = _ctrl(tmp_path, monkeypatch)
    purged: list = []
    monkeypatch.setattr(ctrl, "purge_audio_now", lambda days=None: purged.append(days) or [])
    tr = ctrl.cfg.transcription

    def interleaved(*keys, **_kw):  # click A=7's save, while B and C come in
        tr.audio_retention_days = 30  # B, before A reads memory
        written = {k: ctrl._setting(k) for k in keys}  # A writes B's 30
        tr.audio_retention_days = 7  # C, its save still pending
        return written

    monkeypatch.setattr(ctrl, "_write_settings", interleaved)
    ctrl.set_retention(7)  # A
    _join("retention-set")
    assert purged == []  # not by 7: disk holds 30 and C's 7 may never be saved


def test_menu_purge_skips_when_disk_no_longer_holds_its_value(tmp_path, monkeypatch):
    ctrl, path = _ctrl(tmp_path, monkeypatch)
    purged: list = []
    monkeypatch.setattr(ctrl, "purge_audio_now", lambda days=None: purged.append(days) or [])
    real = ctrl._write_settings

    def interleaved(*keys, **kw):  # A=7 writes 7, then B=30 writes 30, then C=7 in memory
        written = real(*keys, **kw)
        save_keys(path, {"transcription.audio_retention_days": 30})  # B's save
        ctrl.cfg.transcription.audio_retention_days = 7  # C, its save still pending
        return written

    monkeypatch.setattr(ctrl, "_write_settings", interleaved)
    ctrl.set_retention(7)  # A
    _join("retention-set")
    assert purged == []  # disk holds 30: A's 7 is no longer the saved choice


def test_a_non_number_retention_never_breaks_the_hourly_loop(tmp_path, monkeypatch):
    ctrl, path = _ctrl(tmp_path, monkeypatch)
    purged: list = []
    monkeypatch.setattr(common, "purge_old_audio", lambda _out, days: purged.append(days) or [])
    path.write_text('[transcription]\naudio_retention_days = "7"\n')
    ctrl.cfg.transcription.audio_retention_days = "7"  # type: ignore[assignment]  # by hand
    assert ctrl.purge_audio_now() == [] and purged == []  # no TypeError, nothing deleted
    calls: list[str] = []

    def boom(_days=None):
        calls.append("purge")
        raise RuntimeError("x")

    monkeypatch.setattr(ctrl, "purge_audio_now", boom)
    monkeypatch.setattr(common.time, "sleep", lambda _s: setattr(ctrl, "_shut", True))
    ctrl._retention_loop()  # returns at shutdown instead of dying on the error
    assert calls == ["purge"]


def test_hourly_purge_never_uses_an_unsaved_retention_click(tmp_path, monkeypatch):
    ctrl, path = _ctrl(tmp_path, monkeypatch)
    purged: list = []
    monkeypatch.setattr(common, "purge_old_audio", lambda _out, days: purged.append(days) or [])
    save_keys(path, {"transcription.audio_retention_days": 30})
    ctrl.cfg.transcription.audio_retention_days = 30
    readable = path.read_text()
    path.write_text("[summary\n")  # mid-edit: the save fails and nothing can be restored
    ctrl.set_retention(1)  # a stricter click
    _join("retention-set")
    assert ctrl.cfg.transcription.audio_retention_days == 1  # kept in memory, unsaved
    ctrl.purge_audio_now()  # startup / hourly
    path.write_text(readable)  # readable again, still 30 on disk
    ctrl.purge_audio_now()
    assert purged == []  # never by the unsaved 1
    ctrl.set_retention(1)  # now it saves ...
    _join("retention-set")
    ctrl.purge_audio_now()  # ... and the hourly purge follows the saved value
    assert purged == [1, 1]  # the click's own purge, then the hourly one
