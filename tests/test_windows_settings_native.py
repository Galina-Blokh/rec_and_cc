"""Native Windows Settings lifecycle with simulated message delivery.

Stories: US-30.
"""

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
