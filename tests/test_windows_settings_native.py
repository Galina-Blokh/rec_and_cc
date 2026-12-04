"""Native Windows Settings lifecycle with simulated message delivery.

Stories: US-30.
"""

import ctypes
import sys

import pytest

from recandcc.config import Config
from recandcc.settings_window import snapshot

pytestmark = pytest.mark.skipif(sys.platform != "win32", reason="Win32 dialog messages")


def test_native_layout_abi():
    from recandcc.ui import settings_win_shell as shell

    assert ctypes.sizeof(shell._LogFont) == 92 and ctypes.sizeof(shell._Metrics) == 504
    assert ctypes.sizeof(shell._BrowseInfo) == (64 if ctypes.sizeof(ctypes.c_void_p) == 8 else 32)
    assert ctypes.sizeof(shell._MonitorInfo) == 40


def test_refit_before_show_can_still_be_cancelled(monkeypatch):
    from recandcc.ui import settings_win as win

    d = win.SettingsDialog(snapshot(Config()))
    sizes, codes = [], []
    monkeypatch.setattr(win, "_end", lambda _, code: codes.append(code))
    monkeypatch.setattr(win, "system_font", lambda: ("Segoe UI", 18))
    monkeypatch.setattr(win, "fit_dialog_font", lambda *_: 14)

    def modal(_instance, _template, _parent, callback, _value):
        sizes.append(d._points)
        if len(sizes) == 2:
            d.cancel()
        callback(111, 0x110, 0, 0)
        callback(111, 0x82, 0, 0)
        return codes[-1]

    monkeypatch.setattr(win, "_dialog", modal)
    assert d.show(900) is None
    assert (
        d._timeout_ms == 900_000 and sizes == [18, 14] and codes == [win._REFIT, win.Control.CANCEL]
    )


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
    monkeypatch.setattr(win, "_get_window", lambda hwnd, _: hwnd)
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
    monkeypatch.setattr(win, "_get_window", lambda hwnd, _: hwnd)
    monkeypatch.setattr(win, "_last_popup", lambda hwnd: 321 if hwnd == 111 else hwnd)
    d._set_popup(222)
    assert not d._dispatch(111, 0x113, 2, 0) and not calls  # unrelated timer
    if message is None:
        message, wp, lp = win._CONTROL, id(d), win._CANCEL
    d._dispatch(111, message, wp, lp)
    assert calls == [321, 222, (111, win.Control.CANCEL)] and d._result is None
    d._set_popup(333)  # BFFM_INITIALIZED can follow Quit during shell initialization.
    assert calls[-1] == 333


@pytest.mark.parametrize("picker", [None, 222])
def test_raise_and_close_enabled_notice_without_foreground(monkeypatch, picker):
    from recandcc.ui import settings_win as win

    d = win.SettingsDialog(snapshot(Config()))
    d._set_popup(picker)
    calls = []
    monkeypatch.setattr(win, "_iconic", lambda _: False)
    monkeypatch.setattr(win, "_last_popup", lambda hwnd: hwnd)  # background process
    monkeypatch.setattr(
        win, "_get_window", lambda hwnd, _: 444 if hwnd == (picker or 111) else hwnd
    )
    monkeypatch.setattr(win, "_foreground", lambda hwnd: calls.append(hwnd) or True)
    monkeypatch.setattr(win, "_post", lambda hwnd, *_: calls.append(hwnd))
    monkeypatch.setattr(win, "_end", lambda hwnd, button: calls.append((hwnd, button)))
    d._dispatch(111, win._CONTROL, id(d), win._RAISE)
    d._dispatch(111, 0x10, 0, 0)
    assert calls == [444, 444, *([222] if picker else []), (111, win.Control.CANCEL)]
    assert d._result is None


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
        (r"\\?\UNC\host\share", 3, False),
        (r"\\?\C:\local", 3, False),
    ],
)
def test_picker_initial_selection_only_on_fixed_local_drive(monkeypatch, path, drive, selected):
    from recandcc.ui import settings_win_shell as shell

    calls, popups, drives = [], [], []
    monkeypatch.setattr(shell, "_initialize", lambda *_: 0)
    monkeypatch.setattr(shell, "_drive_type", lambda root: drives.append(root) or drive)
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
    assert drives == ([path[:3]] if path[:3] in ("C:\\", "P:\\", "E:\\") else [])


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


@pytest.mark.parametrize("field", [None, "folder", "model", "mode", "home"])
def test_save_or_focus_the_invalid_field(monkeypatch, tmp_path, field):
    from recandcc.ui import settings_win as win

    d = win.SettingsDialog(snapshot(Config()))
    c = win.Control
    messages, focused, ended = [], [], []
    monkeypatch.setattr(win, "_checked", lambda *_: 0)
    path = {"folder": "relative", "home": r"~another-user\output"}.get(field, str(tmp_path))
    if field == "home":
        monkeypatch.setenv("USERPROFILE", str(tmp_path))
        monkeypatch.setenv("USERNAME", "renamed-profile")
        field = "folder"
    monkeypatch.setattr(win, "_folder", lambda _: path)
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
