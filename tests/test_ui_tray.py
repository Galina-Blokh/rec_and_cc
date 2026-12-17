"""Windows tray menu snapshots, native popup hooks and controller actions.

The portable tests stub pystray and Pillow, including language selection, search,
exports and retention. Windows also checks the installed Win32 backend hook.

Stories: US-03, US-11, US-15, US-18, US-19, US-20, US-25, US-28, US-30.
"""

from __future__ import annotations

import importlib
import queue
import sys
import threading
import types
from datetime import datetime

import pytest

from recandcc.config import Config
from recandcc.engine import IDLE, EngineState
from recandcc.models import Mode
from recandcc.search import Hit


class _Item(tuple):
    """A stub pystray.MenuItem: its positional args, plus ``kw`` (checked=, radio=...)."""

    kw: dict


def _item(*a, **k):
    item = _Item(a)
    item.kw = k
    return item


def _menu(*items):
    return items


_menu.SEPARATOR = None  # type: ignore[attr-defined]


@pytest.fixture
def tray(monkeypatch):
    stubs = {
        "pystray": types.SimpleNamespace(Icon=lambda *a, **k: None, MenuItem=_item, Menu=_menu),
        "PIL": types.SimpleNamespace(Image=None, ImageDraw=None),
    }
    for name, mod in stubs.items():
        monkeypatch.setitem(sys.modules, name, mod)
    monkeypatch.delitem(sys.modules, "recandcc.ui.tray", raising=False)
    yield importlib.import_module("recandcc.ui.tray")
    sys.modules.pop("recandcc.ui.tray", None)  # don't leak the module built on stubs


class FakeWindow:
    def __init__(self):
        self.posted: list[tuple] = []

    def post(self, *cmd) -> None:
        self.posted.append(cmd)


def _app(tray):
    app = tray.TrayApp.__new__(tray.TrayApp)  # only the search wiring: no icon or runtime
    app.cfg = Config()
    app._login_enabled = False
    app.ctrl = types.SimpleNamespace(
        events=queue.Queue(), engine=types.SimpleNamespace(state=EngineState(IDLE, Mode.OFF))
    )
    app._live_id, app._live_dir, app._last_kept_live_dir = None, None, None
    app.notices, app.search = [], FakeWindow()
    app._summary_open, app._naming_lock = False, threading.Lock()
    app._notice_lock, app._ask_notice_id = threading.Lock(), None
    app.icon = types.SimpleNamespace(
        notify=lambda msg, title: app.notices.append((title, msg)),
        remove_notification=lambda: app.notices.append(("removed", "")),
    )
    return app


def test_open_popup_keeps_its_snapshot_and_rebuild_follows_state(tray):
    app = _app(tray)
    state = EngineState(tray.RECORDING, Mode.AUTO)
    app.ctrl.engine = types.SimpleNamespace(state=state)
    app._live_dir = None
    popup = app._menu()
    items = {i[0]: i for i in popup if i and isinstance(i[0], str)}
    record_visible = items["Record now"].kw["visible"]
    live_enabled = items["Open live transcript"].kw["enabled"]
    assert not record_visible(None)
    assert not live_enabled(None)

    app.ctrl.engine.state = EngineState(tray.PROMPTING, Mode.ASK)
    observed = []
    app.ctrl.status_line = lambda shown: observed.append(shown)
    app.ctrl.engine.record_from_menu = observed.append
    popup[0][0](None)  # status line
    next(i[1] for i in popup if i and callable(i[0]) and i[1] is not None)()
    assert observed[0] is state and observed[1] is state
    assert not record_visible(None)  # the open popup keeps its original snapshot
    record_visible = next(i for i in app._menu() if i and i[0] == "Record now").kw["visible"]
    app._live_dir = "live-session"
    assert record_visible(None)
    assert live_enabled(None)


def test_search_menu_item_opens_the_window(tray):
    app = _app(tray)
    actions = {i[0]: i[1] for i in app._menu() if i and isinstance(i[0], str)}
    actions["Search transcripts…"]()
    assert app.search.posted == [("ask",)]


def test_settings_and_config_editor_and_live_captions(tray, monkeypatch):
    app = _app(tray)
    opened, settings = queue.Queue(), []
    app.ctrl.open_settings_async = lambda: settings.append(True)
    app.captions = FakeWindow()
    monkeypatch.setattr(tray, "open_path", lambda *args: opened.put(args))
    actions = {i[0]: i[1] for i in app._menu() if i and isinstance(i[0], str)}
    actions["Settings…"]()
    actions["Edit config.toml"]()
    assert settings == [True] and opened.get(timeout=1) == (tray.CONFIG_PATH, True)
    app._live_id = "synthetic"
    for enabled in (False, True):
        app.cfg.live_captions = enabled
        app.ctrl.events.put(("settings_saved", {"live_captions": enabled}))
        app._drain()
    assert app.captions.posted == [("hide",), ("reveal",)]
    app.ctrl.events.put(("settings_fallback",))
    app._drain()
    assert opened.get(timeout=3) == (tray.CONFIG_PATH, True)
    assert app.notices[-1][0] == "Settings window unavailable"


def test_search_events_reach_the_window_including_failures(tray):
    app = _app(tray)
    hit, err = object(), RuntimeError("disk")
    for hits in ([hit], [], err):
        app.ctrl.events.put(("search", "budget", hits))
    app._drain()
    assert app.search.posted == [
        ("results", "budget", [hit]),
        ("results", "budget", []),
        ("results", "budget", err),
    ]
    assert app.notices == []  # the window shows the status; no toast carries the query


@pytest.mark.parametrize("interrupt", [False, True])
def test_settings_close_when_tray_exits(tray, interrupt):
    app = _app(tray)
    closed = []
    app._poll = app._onboard = lambda: None
    app.ctrl.close_settings_and_wait = lambda: closed.append(True)

    def run():
        if interrupt:
            raise KeyboardInterrupt

    app.icon = types.SimpleNamespace(run=run)
    if interrupt:
        with pytest.raises(KeyboardInterrupt):
            app.run()
    else:
        app.run()
    assert closed == [True]


def test_search_window_submits_queries_and_opens_matches(tray, tmp_path, monkeypatch):
    queries, opened, done = [], [], threading.Event()
    win = tray.TkSearch(queries.append)
    shown: list[str] = []
    win._status = shown.append
    win.submit("  ")
    win.submit(" budget ")
    assert queries == ["budget"]
    assert shown == [tray.SEARCHING]
    monkeypatch.setattr(tray, "open_path", lambda p: (opened.append(p), done.set()))
    win.hits = [Hit(tmp_path, "s1", "", 1.0, "Me", "en", "x")]
    win.open(5)  # no such row: nothing
    win.open(0)
    assert done.wait(5)
    assert opened == [tmp_path]  # no transcript.md yet: its session folder


def test_search_window_stops_queueing_when_tk_fails(tray, monkeypatch):
    monkeypatch.setitem(sys.modules, "tkinter", None)  # import fails, as without Tk
    win = tray.TkSearch(lambda q: None)
    win.post("ask")
    assert win._thread is not None
    win._thread.join(5)
    assert win.failed
    win.post("ask")
    assert win._q.qsize() == 1  # nothing queued after the failure


def test_notes_menu_item_and_events_reach_the_notes_window(tray):
    app = _app(tray)
    calls: list[str] = []
    app.ctrl.notes_async = lambda: calls.append("scan")
    app.notes = FakeWindow()
    actions = {i[0]: i[1] for i in app._menu() if i and isinstance(i[0], str)}
    actions["Meeting notes…"]()
    assert calls == ["scan"]
    app.ctrl.events.put(("notes", []))
    app._drain()
    assert app.notes.posted == [("notes", [])]


def test_notes_window_actions(tray, tmp_path, monkeypatch):
    from recandcc.ui.notes import Note

    done = threading.Event()
    opened, asked, acted = [], [], []
    ctrl = types.SimpleNamespace(note_action_async=lambda *a: acted.append(a))
    monkeypatch.setattr(tray, "open_path", lambda p: (opened.append(p), done.set()))
    win = tray.TkNotes(ctrl)
    win.notes = [Note(tmp_path, "zoom.us", datetime(2026, 10, 26), 60.0, True)]
    answers = {"rename": "Budget", "delete": False}

    def ask(kind, note):
        asked.append(kind)
        return answers[kind]

    win.act(3, "Rename…", ask)  # no such row: nothing
    win.act(0, "Open summary", ask)  # no summary.md: nothing
    win.act(0, "Rename…", ask)
    win.act(0, "Delete…", ask)  # not confirmed
    answers["delete"] = True
    win.act(0, "Delete…", ask)
    win.act(0, "Reveal folder", ask)
    assert done.wait(5)
    assert asked == ["rename", "delete", "delete"]
    assert acted == [(tmp_path, "rename", "Budget"), (tmp_path, "delete")]
    assert opened == [tmp_path]


def test_summarize_menu_item_scans_for_the_picker(tray):
    app = _app(tray)
    scans: list[str] = []
    app.ctrl.notes_async = lambda purpose="notes": scans.append(purpose)
    actions = {i[0]: i[1] for i in app._menu() if i and isinstance(i[0], str)}
    actions["Summarize a meeting…"]()
    assert scans == ["summarize"]


def test_summarize_picker_lists_only_meetings_with_a_transcript(tray, tmp_path):
    from recandcc.ui.notes import Note, note_label

    done, shown, acted = threading.Event(), [], []
    app = _app(tray)
    app._dialog = lambda title, text, choices, ok: (shown.append((title, choices)), 0)[1]
    app.ctrl.note_action_async = lambda d, action, reopen=True: (
        acted.append((d, action, reopen)),
        done.set(),
    )
    with_text = Note(tmp_path / "a", "zoom.us", datetime(2026, 10, 26), 60.0, True,
                     has_transcript=True)  # fmt: skip
    no_text = Note(tmp_path / "b", "Manual recording", datetime(2026, 10, 27), None, False)
    app.ctrl.events.put(("summary_notes", [no_text, with_text]))
    app._drain()
    assert done.wait(5)
    assert shown == [("Summarize a meeting", [note_label(with_text)])]
    assert acted == [(tmp_path / "a", "summarize", False)]
    app.ctrl.events.put(("summary_notes", [no_text]))
    app._drain()
    assert app.notices == [("No transcripts to summarize yet", "Transcribe a meeting first.")]


def test_summary_ready_notifies_and_opens_the_file(tray, tmp_path, monkeypatch):
    done, opened = threading.Event(), []
    monkeypatch.setattr(tray, "open_path", lambda p: (opened.append(p), done.set()))
    app = _app(tray)
    app.ctrl.events.put(("summary_ready", tmp_path / "summary.md", "zoom.us"))
    app._drain()
    assert done.wait(5) and opened == [tmp_path / "summary.md"]
    assert app.notices == [("Summary ready", "zoom.us")]


def test_export_item_runs_the_controller_export(tray):
    app = _app(tray)
    calls: list[str] = []
    app.ctrl.export_async = lambda: calls.append("export")  # spawns its own worker
    actions = {i[0]: i[1] for i in app._menu() if i and isinstance(i[0], str)}
    actions["Export latest transcript (DOCX + PDF)"]()
    assert calls == ["export"]
    app.ctrl.events.put(("notice", "Export", "Saved transcript.docx"))
    app._drain()
    assert app.notices == [("Export", "Saved transcript.docx")]  # the tray's notify path


def test_any_language_selects_automatic_detection(tray):
    app = _app(tray)
    app.cfg.transcription.languages = ["en"]
    selected = []
    app.ctrl.toggle_language = selected.append
    (build,) = next(item[1] for item in app._menu() if item and item[0] == "Languages")
    any_language = next(item for item in build() if item[0] == "Any language")
    assert any_language.kw["enabled"] and not any_language.kw["checked"](None)
    any_language[1]()
    assert selected == [""]


def test_retention_submenu_saves_the_choice_and_moves_the_check(tray):
    app = _app(tray)
    app.cfg.transcription.audio_retention_days = 0
    saved: list[int] = []

    def set_retention(days):
        saved.append(days)
        app.cfg.transcription.audio_retention_days = days

    app.ctrl.set_retention = set_retention
    refreshed: list[int] = []
    app.icon = types.SimpleNamespace(update_menu=lambda: refreshed.append(1))
    submenu = {i[0]: i[1] for i in app._menu() if i and isinstance(i[0], str)}

    def rows():
        (build,) = submenu["Delete audio after"]  # a callable menu, rebuilt on each open
        return {i[0]: i for i in build()}

    def checked():
        return [title for title, i in rows().items() if i.kw["checked"](i)]

    assert checked() == ["Never (keep audio)"]
    assert all(i.kw["radio"] for i in rows().values())
    rows()["30 days"][1]()
    assert saved == [30]
    assert refreshed == []  # the next open materializes a fresh menu
    assert checked() == ["30 days"]
    app.cfg.transcription.audio_retention_days = 5  # set by hand in config.toml
    extra = rows()["5 days (from settings)"]
    assert extra[1] is None and extra.kw["enabled"] is False
    assert checked() == ["5 days (from settings)"]


def test_retention_change_event_leaves_open_menu_intact(tray):
    app = _app(tray)
    refreshed: list[int] = []
    app.icon = types.SimpleNamespace(update_menu=lambda: refreshed.append(1))
    app.ctrl.events.put(("retention_changed",))  # e.g. reverted after a failed save
    app._drain()
    assert refreshed == [] and app.notices == []


def test_native_popup_holds_handle_through_reentrant_notifications(tray):
    destroyed, clicked = [], []
    win32 = types.SimpleNamespace(WM_RBUTTONUP=9, DestroyMenu=destroyed.append)

    class Base:
        def __init__(self):
            self._menu_handle = (1, [])
            self.n = 1

        def _create_menu(self, menu, callbacks):
            self.n += 1
            callbacks.append(menu)
            return self.n

        def update_menu(self):
            pytest.fail("unexpected rebuild during tracking")

        def _on_notify(self, wparam, lparam):
            original = self._menu_handle
            self.update_menu()
            self._on_notify(wparam, lparam)
            assert self._menu_handle is original
            clicked.append(original[1][0])

    state = iter(("first", "second"))
    icon = tray._popup_icon(Base, win32, lambda: next(state))
    icon._on_notify(0, 9)
    icon._on_notify(0, 9)
    icon._on_notify(0, 9)  # building the third menu raises; the previous menu still works
    assert clicked == ["first", "second", "second"]
    assert destroyed == [1, 2]


@pytest.mark.skipif(sys.platform != "win32", reason="real Windows pystray backend")
def test_installed_backend_supports_popup_hook():
    from pystray._util import win32
    from pystray._win32 import Icon

    assert all(callable(getattr(Icon, n)) for n in ("_on_notify", "_create_menu", "update_menu"))
    assert callable(win32.DestroyMenu)


def test_prompt_is_dispatched_to_existing_tk_owner_with_its_identity(tray):
    app = _app(tray)
    app.captions = FakeWindow()
    app.ctrl.engine.state = types.SimpleNamespace(prompt_id=41)
    app.ctrl.events.put(("prompt", "test app", tray.TriggerKind.MEDIA, 41))
    app._drain()
    assert app.captions.posted == [
        ("prompt", app._prompt_window, "test app", tray.TriggerKind.MEDIA, 41)
    ]
    app._retire_ask_notice(41)
    assert len(app.notices) == 1
    app._retire_ask_notice(None)
    assert app.notices[-1] == ("removed", "")


def test_stale_ask_is_dropped_and_hotkey_notice_survives_prompt_retirement(tray):
    app = _app(tray)
    app.captions = FakeWindow()
    prompt = ("prompt", "test", tray.TriggerKind.MEDIA, 5)
    app.ctrl.events.put(prompt)
    app._drain()
    assert not app.captions.posted and not app.notices

    app.ctrl.engine.state = types.SimpleNamespace(prompt_id=5)
    app.ctrl.events.put(prompt)
    app._drain()
    app.ctrl.events.put(("notice", "Recording stopped", ""))
    app._drain()
    app._retire_ask_notice(None)
    assert app.notices[-1] == ("Recording stopped", "")


def test_notice_failures_retire_the_last_shown_ask_once(tray):
    app = _app(tray)
    app._notify("Ask", "", prompt_id=3)
    calls = []

    def unavailable(*args):
        calls.append(args)
        raise OSError("tray unavailable")

    app.icon.notify = app.icon.remove_notification = unavailable
    app._notify("New", "")
    app._retire_ask_notice(None)
    app._retire_ask_notice(None)
    assert calls == [("", "New"), ()]


def test_recording_end_hides_only_its_captions_and_restores_last_kept_target(tray):
    app = _app(tray)
    app.captions, app.notes = FakeWindow(), FakeWindow()

    def deliver(*events):
        for event in events:
            app.ctrl.events.put(event)
        app._drain()

    deliver(("live_start", "a", "A", "dir-a"), ("capture_end", "a", "dir-a", True))
    assert app.captions.posted == [("show", "A", True), ("end",)]
    app._apply_captions()
    deliver(("live", "a", []), ("live_end", "a"))
    assert len(app.captions.posted) == 2
    deliver(("live_start", "b", "B", "dir-b"), ("live", "a", []), ("live_end", "a"))
    assert app._live_dir == "dir-b" and app.captions.posted[-1] == ("show", "B", True)
    deliver(("live", "b", []), ("capture_end", "b", "dir-b", False), ("live", "b", []))
    assert app.captions.posted[-2:] == [("append", []), ("end",)]
    assert app._live_dir == "dir-a" and app._live_id is None
    assert not app.search.posted and not app.notes.posted


def test_failed_caption_worker_hides_before_first_session_is_discarded(tray):
    app = _app(tray)
    app.captions = FakeWindow()
    app.ctrl.events.put(("live_start", "a", "First", "dir-a"))
    app.ctrl.events.put(("live_end", "a"))
    app._drain()
    assert app.captions.posted == [("show", "First", True), ("end",)]
    assert app._live_dir == "dir-a"
    app.ctrl.events.put(("capture_end", "a", "dir-a", False))
    app._drain()
    assert app._live_id is None and app._live_dir is None


def test_prompt_uses_toplevel_and_cancels_timer_on_close(tray, monkeypatch):
    app = _app(tray)
    app.cfg = types.SimpleNamespace(
        detection=types.SimpleNamespace(ask_timeout_s=30, ask_timeout_action="record")
    )
    app.ctrl.engine = types.SimpleNamespace(state=types.SimpleNamespace(prompt_id=7))
    parent = object()
    events, buttons = [], {}

    class Window:
        def __init__(self, owner):
            assert owner is parent
            events.append("created")

        def title(self, *_):
            pass

        def attributes(self, *_):
            pass

        def resizable(self, *_):
            pass

        def protocol(self, *_):
            pass

        def after(self, ms, command):
            events.append("scheduled")
            return "timer"

        def after_cancel(self, token):
            events.append(("cancel", token))

        def destroy(self):
            events.append("destroy")

    class Widget:
        def __init__(self, owner, **kwargs):
            if "command" in kwargs:
                buttons[kwargs["text"]] = kwargs["command"]

        def pack(self, **kwargs):
            pass

    monkeypatch.setitem(
        sys.modules,
        "tkinter",
        types.SimpleNamespace(Toplevel=Window, Label=Widget, Frame=Widget, Button=Widget),
    )
    app._answer = lambda pid, answer: events.append((pid, answer))
    app._prompt_window(parent, "test", tray.TriggerKind.MEDIA, 3)
    assert events == []
    app._prompt_window(parent, "test", tray.TriggerKind.MEDIA, 7)
    buttons["Keep"]()
    assert events == ["created", "scheduled", (7, "record"), ("cancel", "timer"), "destroy"]


def test_unavailable_captions_root_drops_pending_prompts(tray, monkeypatch):
    def fail():
        raise RuntimeError("no display")

    monkeypatch.setitem(sys.modules, "tkinter", types.SimpleNamespace(Tk=fail, font=object()))
    ui = tray.TkCaptions()
    ui.post("prompt", None, "test", tray.TriggerKind.MEDIA, 7)
    ui._thread.join(3)
    assert not ui._thread.is_alive()
    ui.post("append", [])
    assert ui._failed and ui._q.empty()
