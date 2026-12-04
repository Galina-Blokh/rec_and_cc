"""Native Windows Settings lifecycle with simulated message delivery.

Stories: US-30.
"""

import ctypes
import sys

import pytest

from recandcc.config import Config
from recandcc.settings_window import snapshot

pytestmark = pytest.mark.skipif(sys.platform != "win32", reason="Win32 dialog messages")


def test_quit_before_hwnd_is_published(monkeypatch):
    from recandcc.ui import settings_win as win

    d = win.SettingsDialog(snapshot(Config()))
    ended = []
    monkeypatch.setattr(win, "_end", lambda hwnd, code: ended.append((hwnd, code)))
    d.cancel()
    assert d._dispatch(123, 0x110, 0, 0)
    assert ended == [(123, win.Control.CANCEL)]


def test_control_messages_are_posted_and_tied_to_this_window(monkeypatch):
    from recandcc.ui import settings_win as win

    d = win.SettingsDialog(snapshot(Config()))
    d._hwnd = 123
    posted, focused = [], []
    monkeypatch.setattr(win, "_post", lambda *args: posted.append(args))
    monkeypatch.setattr(win, "_iconic", lambda _hwnd: False)
    monkeypatch.setattr(win, "_last_popup", lambda hwnd: hwnd)
    monkeypatch.setattr(win, "_foreground", lambda hwnd: focused.append(hwnd) or True)
    d._set_popup(456)
    d.raise_window()
    assert posted == [(123, win._CONTROL, id(d), win._RAISE)]
    assert not d._dispatch(123, win._CONTROL, id(d) + 1, win._RAISE)
    assert d._dispatch(*posted[0])
    assert focused == [456]
    d.cancel()
    assert posted[-1] == (123, win._CONTROL, id(d), win._CANCEL)
    d._dispatch(123, 0x82, 0, 0)
    d.raise_window()
    assert len(posted) == 2


@pytest.mark.parametrize("message,wp,lp", [(0x10, 0, 0), (0x113, 1, 0), (None, None, None)])
def test_close_nested_shell_notice_before_picker(monkeypatch, message, wp, lp):
    from recandcc.ui import settings_win as win

    d = win.SettingsDialog(snapshot(Config()))
    calls = []
    monkeypatch.setattr(win, "_post", lambda hwnd, *_: calls.append(hwnd))
    monkeypatch.setattr(win, "_end", lambda hwnd, button: calls.append((hwnd, button)))
    monkeypatch.setattr(win, "_last_popup", lambda hwnd: 321 if hwnd == 222 else hwnd)
    d._set_popup(222)
    assert not d._dispatch(111, 0x113, 2, 0) and not calls  # unrelated timer
    if message is None:
        message, wp, lp = win._CONTROL, id(d), win._CANCEL
    d._dispatch(111, message, wp, lp)
    assert calls == [321, 222, (111, win.Control.CANCEL)] and d._result is None
    d._set_popup(333)  # BFFM_INITIALIZED can follow Quit during shell initialization.
    assert calls[-1] == 333


def test_callback_failed_during_save_is_unavailable(monkeypatch):
    from recandcc.ui import settings_win as win

    d = win.SettingsDialog(snapshot(Config()))
    monkeypatch.setattr(win, "_end", lambda *_: True)
    monkeypatch.setattr(win, "_instance", lambda _: 0)
    monkeypatch.setattr(win, "_dpi", lambda _: 0)
    monkeypatch.setattr(win, "system_font", lambda: ("Segoe UI", 9))

    def broken_save(*_):
        raise OSError("private path")

    def modal(_instance, _template, _parent, callback, _value):
        d._presented = True
        callback(111, 0x111, win.Control.SAVE, 0)
        return win.Control.CANCEL

    monkeypatch.setattr(d, "_command", broken_save)
    monkeypatch.setattr(win, "_dialog", modal)
    with pytest.raises(OSError, match="Windows could not complete") as err:
        d.show(1)
    assert "private path" not in str(err.value)


@pytest.mark.parametrize(
    "path,drive,selected",
    [
        (r"C:\local", 3, True),
        (r"C:relative", 3, False),
        (r"\\host\share", 3, False),
        (r"P:\mapped", 4, False),
        (r"E:\removable", 2, False),
    ],
)
def test_picker_initial_selection_only_on_fixed_local_drive(monkeypatch, path, drive, selected):
    from recandcc.ui import settings_win_shell as shell

    calls, popups = [], []
    monkeypatch.setattr(shell, "_initialize", lambda *_: 0)
    monkeypatch.setattr(shell, "_drive_type", lambda _: drive)
    monkeypatch.setattr(shell, "_select", lambda hwnd, msg, flag, value: calls.append(value))
    monkeypatch.setattr(shell, "_free", lambda pidl: calls.append("free"))
    monkeypatch.setattr(shell, "_uninitialize", lambda: calls.append("uninitialize"))

    def browse(pointer):
        info = ctypes.cast(pointer, ctypes.POINTER(shell._BrowseInfo)).contents
        assert info.flags == 0x201  # selection only; no shell edit/create/context commands
        info.callback(222, 1, 0, 0)
        return None

    monkeypatch.setattr(shell, "_browse", browse)
    assert shell.choose_folder(111, path, popups.append) is None
    assert calls == ([path] if selected else []) + ["free", "uninitialize"]
    assert popups == [222, None]


def test_browse_after_cancel_discards_result(monkeypatch):
    from recandcc.ui import settings_win as win

    d = win.SettingsDialog(snapshot(Config()))
    writes = []
    monkeypatch.setattr(win, "_folder", lambda _: "")
    monkeypatch.setattr(win, "_set_text", lambda *args: writes.append(args))

    def choose(*_args):
        d.cancel()
        return r"C:\private"

    monkeypatch.setattr(win, "choose_folder", choose)
    assert d._command(111, win.Control.BROWSE, 0) and not writes


@pytest.mark.parametrize("field", [None, "folder", "model", "mode"])
def test_save_or_focus_the_invalid_field(monkeypatch, tmp_path, field):
    from recandcc.ui import settings_win as win

    d = win.SettingsDialog(snapshot(Config()))
    c = win.Control
    messages, focused, ended = [], [], []
    monkeypatch.setattr(win, "_checked", lambda *_: 0)
    monkeypatch.setattr(
        win, "_folder", lambda _: "relative" if field == "folder" else str(tmp_path)
    )
    monkeypatch.setattr(
        win, "_send", lambda _, cid, *_rest: -1 if (cid.name.lower() == field) else 0
    )
    monkeypatch.setattr(win, "_end", lambda _, button: ended.append(button))
    monkeypatch.setattr(win, "_message", lambda _, msg, *_rest: messages.append(msg))
    monkeypatch.setattr(win, "_item", lambda _, cid: cid)
    monkeypatch.setattr(win, "_post", lambda _, msg, cid, flag: focused.append(cid))
    d._command(111, c.SAVE, 0)
    if field is None:
        assert ended == [c.SAVE] and d._result["output_dir"] == str(tmp_path)
        assert not messages and not focused
    else:
        assert not ended and d._result is None
        assert focused == [c[field.upper()]]
        assert field in messages[0].lower()
