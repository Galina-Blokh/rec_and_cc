"""Windows tray UI (pystray). Native popup tracking and mode selection verified on Windows 11.

pystray runs its own message loop in ``icon.run()``; a poll thread drains
``Controller.events`` every 0.5 s and updates the icon image and tooltip. The GUI thread owns the
native popup and rebuilds it on open, keeping its handle valid throughout Win32 menu tracking.
Record prompts: a tray notification plus a small always-on-top tkinter window with
Keep / Always / Discard buttons on the captions Tk thread. The prompt and its active tray
notification retire when the decision expires. Closing the dialog leaves the timeout in effect.
Live captions: ``TkCaptions`` displays active sessions on its Tk thread. Capture end closes
the window while kept transcripts finish on a worker. See #5 for hardware coverage.
Meeting notes: ``TkNotes``, the same pattern (list, open/rename/delete via the Controller).
Transcript search: ``TkSearch``, a small window on its own Tk thread (query entry, results
list); the search runs on a Controller worker and its hits arrive as a ``search`` event,
which the poll thread forwards to the window's queue.
Export and "Delete audio after" use the same Controller calls as the macOS menu
(``export_async`` on a worker, its result a ``notice``; ``set_retention``).
Global shortcut (default Ctrl+Shift+R): ``hotkey.WinHotkeyListener``, owned by the Controller;
the Start/Stop item shows it after a tab (Win32 menus right-align text after ``\t``).
Speaker names (US-26): "Recent transcripts > Name speakers…" (greyed out unless
``transcription.speaker_names``) and "Forget all voices…" use the macOS menu's Controller
calls; their dialogs (``tk_dialog``, own Tk root, time out as Cancel) run on worker threads.
"""

from __future__ import annotations

import contextlib
import gc
import logging
import os
import queue
import threading
import time
from collections.abc import Callable

import pystray  # pyright: ignore[reportMissingImports] - Windows-only dependency
from PIL import Image, ImageDraw  # pyright: ignore[reportMissingImports] - Windows-only dependency

from .. import autostart
from ..config import CONFIG_PATH, KEY_PROVIDERS
from ..engine import PROMPTING, RECORDING
from ..models import Mode, TriggerKind
from . import notes as notes_ui
from .captions import (
    MAX_LINES,
    CaptionBuffer,
    geometry_width,
    header_text,
    text_area_width,
    tk_label_tag,
    tk_parts,
)
from .common import (
    DIALOG_TIMEOUT_S,
    ONBOARDING_TEXT,
    PERM_KINDS,
    PERM_LABELS,
    PERM_TITLES,
    PROMPT_BUTTONS,
    ROOM_ITEM,
    SENSITIVITY_HINT,
    SENSITIVITY_ITEM,
    SENSITIVITY_PRESETS,
    Controller,
    keep_prompt_text,
    open_output_folder,
    open_path,
    open_session_async,
    reveal_logs,
    transcript_label,
)
from .present import (
    ANY_LANGUAGE,
    FORGET_VOICES_TEXT,
    SEARCHING,
    SIGN_IN_TEXT,
    SIGN_IN_TITLES,
    SIGN_OUT_TITLE,
    forgot_notice,
    language_menu,
    named_notice,
    prompt_notice,
    record_item_title,
    retention_menu,
    search_hit_row,
    search_open_target,
    search_status,
    speaker_choice_label,
    speakers_notice,
    summary_provider_rows,
)

log = logging.getLogger(__name__)

COLORS = {
    "off": (150, 150, 150),
    "ask": (240, 190, 0),
    "auto": (60, 160, 255),
    "prompt": (255, 140, 0),
    "rec": (220, 30, 30),
}


def make_icon(color: tuple[int, int, int], pending: bool, warn: bool) -> Image.Image:
    img = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.ellipse((6, 6, 58, 58), fill=color + (255,), outline=(40, 40, 40, 255), width=3)
    if pending:
        d.ellipse((40, 40, 62, 62), fill=(255, 255, 255, 255), outline=(40, 40, 40, 255), width=3)
    if warn:
        d.polygon([(2, 26), (14, 2), (26, 26)], fill=(255, 220, 0, 255), outline=(0, 0, 0, 255))
    return img


class TkCaptions:
    """Topmost live-captions window. Live updates were observed on Windows 11 (#5).

    All tkinter calls happen on one dedicated thread that owns its own ``Tk`` root; other
    threads only ``post()`` commands onto a queue that the Tk thread polls. Commands:
    ``("show", title, display)``, ``("append", segments)``, ``("end",)``, ``("hide",)``,
    ``("reveal",)`` and ``("prompt", show_prompt, app, kind, prompt_id)``. The captions thread
    calls ``show_prompt`` with its hidden root as the parent. Closing captions hides the window.
    """

    POLL_MS = 150

    def __init__(self):
        self._q: queue.Queue = queue.Queue()
        self._start_lock = threading.Lock()
        self._failed = False
        self._thread: threading.Thread | None = None

    def post(self, *cmd) -> None:
        with self._start_lock:
            if self._failed:
                return
            self._q.put_nowait(cmd)
            if self._thread is None:
                self._thread = threading.Thread(target=self._run, daemon=True, name="captions-tk")
                self._thread.start()

    def _run(self) -> None:
        try:
            import tkinter as tk
            from tkinter import font as tkfont

            root = tk.Tk()
        except Exception:
            log.info("Tk unavailable; Windows captions and recording prompt disabled")
            with self._start_lock:
                self._failed = True
                while not self._q.empty():
                    self._q.get_nowait()
            return
        root.withdraw()
        win = tk.Toplevel(root)
        win.withdraw()
        win.attributes("-topmost", True)
        with contextlib.suppress(Exception):
            win.attributes("-alpha", 0.92)
        sw, sh = root.winfo_screenwidth(), root.winfo_screenheight()
        w, h = min(760, int(sw * 0.8)), 190
        win.geometry(f"{w}x{h}+{(sw - w) // 2}+{sh - h - 120}")
        text = tk.Text(
            win,
            wrap="word",
            bg="#1c1c1e",
            fg="#f2f2f2",
            font=("Segoe UI", 13),
            padx=10,
            pady=8,
            borderwidth=0,
            highlightthickness=0,
        )
        text.tag_configure("Me", foreground="#8cdc9e", font=("Segoe UI", 10, "bold"))
        text.tag_configure("Others", foreground="#85bdff", font=("Segoe UI", 10, "bold"))
        tags: set[str] = set()
        text.tag_configure("line", lmargin2=64, tabs=(64,))
        # Right-to-left (Hebrew) lines: right-justified; tk_parts() reorders the text to visual
        # order and puts the label last, because Tk does not apply the bidi algorithm itself.
        text.tag_configure("rtl", justify="right", rmargin=10)
        text.pack(fill="both", expand=True)
        text.configure(state="disabled")

        buf = CaptionBuffer()
        st = {"title": "", "started": None, "visible": False}

        fonts: dict = {}  # one Font per kind, reused for every measure
        wrapped: dict = {}  # (line, width) -> pieces, so an append doesn't re-measure all lines

        def wrap_limit() -> tuple[float | None, Callable[[str], float], Callable[[str], float]]:
            # Usable text width and font measures; RTL lines are wrapped before reordering.
            # A withdrawn window has no real width yet: use the one it will get from geometry.
            try:
                rmargin = float(text.tag_cget("rtl", "rmargin") or 0)
            except ValueError:  # a unit string such as '10c'
                rmargin = 0.0
            widget_w = text.winfo_width()
            if widget_w < 100:
                widget_w = geometry_width(win.geometry())
            width = text_area_width(
                widget_w,
                float(text.cget("padx")),
                float(text.cget("borderwidth")),
                float(text.cget("highlightthickness")),
                rmargin,
            )
            if width is None:  # no usable size at all: fall back to a character count
                return None, len, len
            if not fonts:
                fonts["text"] = tkfont.Font(font=text.cget("font"))
                fonts["label"] = tkfont.Font(font=("Segoe UI", 10, "bold"))
            return width, fonts["text"].measure, fonts["label"].measure

        def render(force_scroll: bool = False) -> None:
            st["width"] = text.winfo_width()
            width, measure, label_measure = wrap_limit()  # once per render, not per line
            if len(wrapped) > 2 * MAX_LINES:
                wrapped.clear()
            follow = force_scroll or text.yview()[1] >= 0.999
            text.configure(state="normal")
            text.delete("1.0", "end")
            for i, ln in enumerate(buf.lines):
                # one Tk tag per colour, created on this (the Tk) thread
                tag = tk_label_tag(text, tags, ln.label, ("Segoe UI", 10, "bold"))
                para = ("rtl",) if ln.rtl else ("line",)
                key = (ln, width)
                if key not in wrapped:
                    wrapped[key] = tk_parts(ln, width, measure, label_measure)
                for piece, is_label in wrapped[key]:
                    text.insert("end", piece, (tag, *para) if is_label else para)
                if i < len(buf) - 1:
                    text.insert("end", "\n", para)
            text.configure(state="disabled")
            if follow:
                text.see("end")

        st["width"] = 0
        st["resize"] = None

        def on_resize(_event=None) -> None:
            # Re-wrap RTL lines when the width changes (debounced); this also covers the first
            # real width after the window was unmapped (reveal).
            if st["resize"] is not None:
                text.after_cancel(st["resize"])

            def apply() -> None:
                st["resize"] = None
                w = text.winfo_width()
                if w != st["width"]:
                    render()

            st["resize"] = text.after_idle(apply)

        text.bind("<Configure>", on_resize)

        def set_visible(on: bool) -> None:
            st["visible"] = on
            if on:
                win.deiconify()
                win.attributes("-topmost", True)
                win.update_idletasks()
                render()
            else:
                win.withdraw()

        win.protocol("WM_DELETE_WINDOW", lambda: set_visible(False))

        def poll() -> None:
            try:
                while True:
                    cmd = self._q.get_nowait()
                    op = cmd[0]
                    if op == "show":
                        buf.clear()
                        st.update(title=cmd[1] or "", started=time.monotonic())
                        render(True)
                        set_visible(bool(cmd[2]))
                    elif op == "prompt":
                        _, show_prompt, app, kind, prompt_id = cmd
                        show_prompt(root, app, kind, prompt_id)
                    elif op == "append":
                        if buf.add(cmd[1]):
                            render()
                    elif op == "end":
                        set_visible(False)
                        st.update(title="", started=None)
                        buf.clear()
                        wrapped.clear()
                        render()
                    elif op == "hide":
                        set_visible(False)
                    elif op == "reveal" and st["started"] is not None:
                        render(True)
                        set_visible(True)
            except queue.Empty:
                pass
            except Exception:
                log.exception("captions window update failed")
            if st["started"] is not None:
                elapsed = time.monotonic() - st["started"]
                win.title(header_text(st["title"], elapsed))
            root.after(self.POLL_MS, poll)

        root.after(self.POLL_MS, poll)
        root.mainloop()


class TkSearch:
    """ "Search transcripts…" window. Query and result display checked on Windows 11 (#5).

    Like ``TkCaptions``: one thread owns its own ``Tk`` root and all tkinter calls; others
    only ``post()`` ``("ask",)`` (show the query entry) or ``("results", query, hits)``.
    ``submit`` (a query, from the Tk thread) hands it to ``search``, which must not block;
    results for a query other than the one in the entry are dropped. Double-clicking a match
    opens it on a worker thread (the file check may be slow). If Tk fails, ``post`` stops.
    """

    POLL_MS = 150
    COLUMNS = (  # id, heading, width; the order of present.search_hit_row
        ("session", "Session", 150),
        ("at", "Time", 50),
        ("who", "Speaker", 80),
        ("text", "Snippet", 420),
    )

    def __init__(self, search):
        self._search = search
        self._q: queue.Queue = queue.Queue()
        self._thread: threading.Thread | None = None
        self.hits: list = []
        self.failed = False
        self._status = None  # set by the Tk thread: shows a status line

    def post(self, *cmd) -> None:
        if self.failed:
            return
        if self._thread is None:
            self._thread = threading.Thread(target=self._run, daemon=True, name="search-tk")
            self._thread.start()
        self._q.put(cmd)

    def submit(self, query: str) -> None:
        if query := query.strip():
            if self._status is not None:
                self._status(SEARCHING)
            self._search(query)

    def open(self, index: int) -> None:
        if 0 <= index < len(self.hits):
            hit = self.hits[index]
            threading.Thread(
                target=lambda: open_path(search_open_target(hit)), daemon=True, name="search-open"
            ).start()

    def _run(self) -> None:
        try:
            import tkinter as tk
            from tkinter import ttk

            root = tk.Tk()
            root.withdraw()
            win = tk.Toplevel(root)
            win.withdraw()
            win.title("Search transcripts")
            win.geometry("720x360")
            win.protocol("WM_DELETE_WINDOW", win.withdraw)
            query = tk.StringVar(master=root)
            top = tk.Frame(win, padx=8, pady=8)
            top.pack(fill="x")
            entry = tk.Entry(top, textvariable=query)
            entry.pack(side="left", fill="x", expand=True)
            tk.Button(top, text="Search", command=lambda: self.submit(query.get())).pack(
                side="left"
            )
            entry.bind("<Return>", lambda _e: self.submit(query.get()))
            status = tk.Label(win, anchor="w", padx=8)
            status.pack(fill="x")
            tree = ttk.Treeview(win, columns=[c[0] for c in self.COLUMNS], show="headings")
            tree.pack(fill="both", expand=True, padx=8, pady=(0, 8))
            for col, head, width in self.COLUMNS:
                tree.heading(col, text=head)
                tree.column(col, width=width, stretch=col == "text")
            tree.bind(
                "<Double-1>", lambda _e: self.open(tree.index(f) if (f := tree.focus()) else -1)
            )
            self._status = lambda text: status.configure(text=text)
        except Exception as e:
            self.failed = True
            log.warning("no search window (tkinter unavailable): %s", type(e).__name__)
            return

        def poll() -> None:
            try:
                while True:
                    cmd = self._q.get_nowait()
                    if cmd[0] == "ask":
                        win.deiconify()
                        win.lift()
                        entry.focus_set()
                    elif cmd[0] == "results" and cmd[1] == query.get().strip():
                        self.hits = [] if isinstance(cmd[2], Exception) else list(cmd[2])
                        tree.delete(*tree.get_children())
                        for hit in self.hits:
                            tree.insert("", "end", values=search_hit_row(hit))
                        status.configure(text=search_status(cmd[1], cmd[2]))
            except queue.Empty:
                pass
            except Exception as e:  # its text may quote a transcript: log the type only
                log.error("search window update failed: %s", type(e).__name__)
            root.after(self.POLL_MS, poll)

        root.after(self.POLL_MS, poll)
        root.mainloop()


class TkNotes:
    """ "Meeting notes…" window. The window opened and Rename and Refresh worked on Windows 11 (#5).

    Like ``TkSearch``: one thread owns its own ``Tk`` root and all tkinter calls; others only
    ``post()`` ``("notes", notes)`` (show the window with a fresh list). Scans, opening files,
    rename and delete go to ``ctrl`` (worker threads), which posts the next list as an event.
    """

    POLL_MS = 150
    COLUMNS = (  # id, heading, width; the order of notes.note_columns
        ("title", "Title", 200),
        ("when", "Date", 120),
        ("dur", "Duration", 70),
        ("who", "Speakers", 150),
        ("lang", "Languages", 70),
        ("status", "Status", 80),
    )

    def __init__(self, ctrl):
        self.ctrl = ctrl
        self._q: queue.Queue = queue.Queue()
        self._thread: threading.Thread | None = None
        self.notes: list = []
        self.failed = False

    def post(self, *cmd) -> None:
        if self.failed:
            return
        if self._thread is None:
            self._thread = threading.Thread(target=self._run, daemon=True, name="notes-tk")
            self._thread.start()
        self._q.put(cmd)

    def act(self, index: int, action: str, ask=None) -> None:
        """Run ``action`` (one of ``notes.ACTIONS``) on row ``index``; ``ask(kind, note)``
        (Tk thread) returns the new title / True to delete, or None to cancel."""
        if not 0 <= index < len(self.notes):
            return
        note = self.notes[index]
        if action == "Rename…":
            if (title := ask and ask("rename", note)) is not None:
                note.act(self.ctrl.note_action_async, "rename", title)
        elif action == "Delete…":
            if ask and ask("delete", note):
                note.act(self.ctrl.note_action_async, "delete")
        elif action == notes_ui.SUMMARIZE:
            if action in notes_ui.note_actions(note):
                note.act(self.ctrl.note_action_async, "summarize")
        elif action in notes_ui.note_actions(note):
            threading.Thread(
                target=notes_ui.open_note, args=(note, action, open_path), daemon=True
            ).start()

    def _run(self) -> None:
        try:
            import tkinter as tk
            from tkinter import messagebox, simpledialog, ttk

            root = tk.Tk()
            root.withdraw()
            win = tk.Toplevel(root)
            win.withdraw()
            win.title("Meeting notes")
            win.geometry("760x400")
            win.protocol("WM_DELETE_WINDOW", win.withdraw)
            tree = ttk.Treeview(win, columns=[c[0] for c in self.COLUMNS], show="headings")
            tree.pack(fill="both", expand=True, padx=8, pady=8)
            for col, head, width in self.COLUMNS:
                tree.heading(col, text=head)
                tree.column(col, width=width, stretch=col == "title")
            excerpt = tk.Label(win, anchor="w", justify="left", padx=8, wraplength=740)
            excerpt.pack(fill="x")
            bar = tk.Frame(win, padx=8, pady=8)
            bar.pack(fill="x")

            def ask(kind, note):
                if kind == "rename":
                    return simpledialog.askstring(
                        "Rename meeting", "New title (empty: the default):",
                        initialvalue=note.title, parent=win,
                    )  # fmt: skip
                return messagebox.askyesno(
                    "Delete meeting", notes_ui.delete_prompt(note), parent=win
                )

            def selected() -> int:
                return tree.index(f) if (f := tree.focus()) else -1

            for action in notes_ui.ACTIONS:
                tk.Button(
                    bar, text=action, command=lambda a=action: self.act(selected(), a, ask)
                ).pack(side="left", padx=2)
            tk.Button(bar, text="Refresh", command=self.ctrl.notes_async).pack(side="right")
            tree.bind(  # the row under the pointer, not a stale focus (header, empty space)
                "<Double-1>",
                lambda e: (
                    (row := tree.identify_row(e.y)) and self.act(tree.index(row), "Open transcript")
                ),
            )
            tree.bind(
                "<<TreeviewSelect>>",
                lambda _e: excerpt.configure(
                    text=self.notes[i].excerpt if 0 <= (i := selected()) < len(self.notes) else ""
                ),
            )
        except Exception as e:
            self.failed = True
            log.warning("no meeting notes window (tkinter unavailable): %s", type(e).__name__)
            return

        def poll() -> None:
            try:
                while True:
                    cmd = self._q.get_nowait()
                    if cmd[0] == "notes":
                        self.notes = list(cmd[1])
                        tree.delete(*tree.get_children())
                        for note in self.notes:
                            tree.insert("", "end", values=notes_ui.note_columns(note))
                        excerpt.configure(text="" if self.notes else "No meetings yet")
                        win.deiconify()
                        win.lift()
            except queue.Empty:
                pass
            except Exception as e:  # titles and excerpts are meeting text: log the type only
                log.error("meeting notes update failed: %s", type(e).__name__)
            root.after(self.POLL_MS, poll)

        root.after(self.POLL_MS, poll)
        root.mainloop()


def tk_dialog(
    title: str,
    text: str,
    *,
    choices: list[str] | None = None,
    entry: bool = False,
    ok: str = "OK",
    danger: bool = False,
    timeout_s: float = DIALOG_TIMEOUT_S,
):
    """A small topmost dialog with its own ``Tk`` root, run on the calling (worker) thread.
    Returns the chosen index (``choices``), the typed text (``entry``) or True; None on
    Cancel, close, timeout or when Tk fails. ``danger``: Cancel has the focus and Return does
    not confirm. The summary picker worked on Windows 11. Speaker dialogs remain unverified (#5)."""
    result = None
    root = None
    try:
        import tkinter as tk

        root = tk.Tk()
        root.title(title)
        root.attributes("-topmost", True)
        root.resizable(False, False)
        tk.Label(root, text=text, padx=16, pady=10, justify="left", wraplength=480).pack(anchor="w")
        box = field = None
        if choices is not None:
            box = tk.Listbox(root, width=70, height=min(12, max(3, len(choices))))
            for c in choices:
                box.insert("end", c)
            box.selection_set(0)
            box.pack(padx=16, fill="both", expand=True)
        elif entry:
            field = tk.Entry(root, width=40)
            field.pack(padx=16, fill="x")

        finished = False

        def done(accept: bool) -> None:
            nonlocal result, finished
            if finished:
                return
            finished = True
            if accept and box is not None:
                result = sel[0] if (sel := box.curselection()) else None
            elif accept and field is not None:
                result = field.get().strip() or None
            elif accept:
                result = True
            if root is not None:
                root.destroy()

        row = tk.Frame(root, pady=10)
        row.pack()
        cancel = tk.Button(row, text="Cancel", width=10, command=lambda: done(False))
        cancel.pack(side="left", padx=4)
        tk.Button(row, text=ok, width=max(10, len(ok) + 2), command=lambda: done(True)).pack(
            side="left", padx=4
        )
        root.protocol("WM_DELETE_WINDOW", lambda: done(False))
        root.bind("<Escape>", lambda _e: done(False))
        if not danger:
            root.bind("<Return>", lambda _e: done(True))
        if box is not None:
            box.bind("<Double-1>", lambda _e: done(True))
        (cancel if danger else box or field or cancel).focus_force()
        root.after(int(timeout_s * 1000), lambda: done(False))  # unanswered = Cancel
        root.mainloop()
    except Exception as e:  # labels may quote a transcript: log the type only
        log.warning("dialog failed (tkinter unavailable?): %s", type(e).__name__)
        if root is not None:  # a widget failed after Tk(): don't leave an orphan window
            with contextlib.suppress(Exception):
                root.destroy()
        return None
    finally:
        # The callbacks form a cycle with the root; free the Tk app here, on its own thread,
        # not later from the cyclic GC on another thread (Tcl aborts with
        # "Tcl_AsyncDelete: async handler deleted by the wrong thread").
        root = None
        gc.collect()
    return result


# Two dialogs plus the speakers worker; a naming flow older than this is assumed lost.
NAMING_STALE_S = 2 * DIALOG_TIMEOUT_S + 60


def _popup_icon(base, win32, build_menu, *args, **kwargs):
    """pystray 0.19.5 registers _on_notify on its Win32 message-loop thread."""
    if not all(hasattr(base, name) for name in ("_on_notify", "_create_menu", "update_menu")):
        log.warning("Unsupported pystray menu backend; only Quit is available")
        return base(*args, **kwargs)

    class PopupIcon(base):
        _tracking = False

        def update_menu(self):
            if not self._tracking:
                super().update_menu()

        def _on_notify(self, wparam, lparam):
            if lparam != win32.WM_RBUTTONUP:
                return super()._on_notify(wparam, lparam)
            if self._tracking:
                return
            self._tracking = True
            try:
                try:
                    menu = build_menu()
                    callbacks = []
                    handle = self._create_menu(menu, callbacks)
                    if not handle:
                        raise RuntimeError("Could not create menu")
                    old = self._menu_handle
                    self._menu, self._menu_handle = menu, (handle, callbacks)
                    if old:
                        win32.DestroyMenu(old[0])
                except Exception as exc:
                    # Keep the previous working handle and descriptor list together.
                    log.warning("Could not refresh Windows tray menu: %s", type(exc).__name__)
                return super()._on_notify(wparam, lparam)
            finally:
                self._tracking = False

    return PopupIcon(*args, **kwargs)


class TrayApp:
    _dialog = staticmethod(tk_dialog)  # tests replace it

    def __init__(self, ctrl: Controller):
        self.ctrl = ctrl
        self.cfg = ctrl.cfg
        self._stop = threading.Event()
        self._last_look = None
        self.captions = TkCaptions()
        self.search = TkSearch(ctrl.search_async)
        self.notes = TkNotes(ctrl)
        self._live_id: str | None = None
        self._live_dir: str | None = None
        self._last_kept_live_dir: str | None = None
        self._notice_lock = threading.Lock()
        self._ask_notice_id: int | None = None
        self._naming_open = False  # a speaker chooser/name dialog is up
        self._naming_since = 0.0  # monotonic start of the open flow
        self._naming_lock = threading.Lock()
        self._forget_open = False  # the forget confirmation is up
        self._summary_open = False  # the "Summarize a meeting…" list is up
        from pystray._util import win32  # pyright: ignore[reportMissingImports] - Windows backend

        self._login_enabled = autostart.is_enabled()
        self.icon = _popup_icon(
            pystray.Icon,
            win32,
            self._menu,
            "RecAndCC",
            make_icon(COLORS["ask"], False, False),
            "RecAndCC",
            menu=pystray.Menu(pystray.MenuItem("Quit", self._quit)),
        )

    # ------------------------------------------------------------------ menu
    def _menu(self) -> pystray.Menu:
        st = self.ctrl.engine.state
        captions, room, login = (
            self.cfg.live_captions,
            self.cfg.detection.room_listening,
            self._login_enabled,
        )
        Item = pystray.MenuItem

        def mode_item(label, mode):
            return Item(
                label,
                lambda: self.ctrl.set_mode(mode),
                checked=lambda _i: st.mode == mode,
                radio=True,
            )

        def sensitivity_item(name):
            return Item(
                name,
                lambda: self.ctrl.set_sensitivity(name),
                checked=lambda _i: self.ctrl.sensitivity_preset() == name,
                radio=True,
            )

        def recent():
            def item(path):
                return Item(
                    transcript_label(path), lambda: open_session_async(path.parent, open_path)
                )

            items = [item(path) for path in self.ctrl.recent]
            return [
                *(items or [Item("(none yet)", None, enabled=False)]),
                pystray.Menu.SEPARATOR,  # greyed out unless transcription.speaker_names is on
                Item("Name speakers…", self._name_speakers, enabled=self._can_name()),
            ]

        def language_item(code: str | None, title: str, on: bool):
            def toggle():
                current = self.cfg.transcription.languages
                checked = not current if code == ANY_LANGUAGE else code in current
                if code is not None and checked == on:
                    self.ctrl.toggle_language(code)

            action = toggle if code is not None else None
            return Item(title, action, checked=lambda _i: on, enabled=code is not None)

        def languages():
            rows = language_menu(self.cfg.transcription.languages)
            return [language_item(*row) for row in rows]

        def retention_item(days: int | None, title: str, on: bool):
            action = None if days is None else lambda: self._set_retention(days)
            return Item(title, action, checked=lambda _i: on, radio=True, enabled=days is not None)

        def retention():
            rows = retention_menu(self.cfg.transcription.audio_retention_days)
            return [retention_item(*row) for row in rows]

        def summary_item(provider: str, title: str, on: bool):
            action = lambda: self._choose_summary(provider)  # noqa: E731
            return Item(title, action, checked=lambda _i: on, radio=True)

        def sign_in_item(provider: str):
            return Item(SIGN_IN_TITLES[provider], lambda: self._sign_in(provider))

        def summaries():
            rows = summary_provider_rows(self.cfg.summary.provider)
            items = [summary_item(*row) for row in rows]
            items.append(pystray.Menu.SEPARATOR)
            items += [sign_in_item(p) for p in KEY_PROVIDERS]
            items.append(Item(SIGN_OUT_TITLE, lambda: self._sign_out()))
            return items

        def perms():
            perm = self.ctrl.permissions
            items = [
                Item(
                    f"{PERM_TITLES[k]}: {PERM_LABELS.get(perm.get(k, 'unknown'))}",
                    None,
                    enabled=False,
                )
                for k in PERM_KINDS
                if k in perm
            ]
            items.append(
                Item(
                    "Microphone privacy settings…",
                    lambda: os.startfile("ms-settings:privacy-microphone"),  # type: ignore[attr-defined]
                )
            )
            return items

        return pystray.Menu(
            Item(lambda _i: self.ctrl.status_line(st), None, enabled=False),
            pystray.Menu.SEPARATOR,
            Item(
                "Record now",
                lambda: self._answer(st.prompt_id, "record") if st.prompt_id is not None else None,
                visible=lambda _i: st.status == PROMPTING,  # pyright: ignore[reportArgumentType] - pystray evaluates callables
            ),
            Item(
                "Mode",
                pystray.Menu(
                    mode_item("Off", Mode.OFF),
                    mode_item("Ask", Mode.ASK),
                    mode_item("Auto", Mode.AUTO),
                ),
            ),
            Item(
                lambda _i: record_item_title(
                    st.status == RECORDING, self.ctrl.hotkey_label, sep="\t"
                ),
                lambda: self.ctrl.engine.record_from_menu(st),
            ),
            pystray.Menu.SEPARATOR,
            Item(
                "Show live captions",
                lambda: self._toggle_captions() if self.cfg.live_captions == captions else None,
                checked=lambda _i: bool(captions),
            ),
            Item(
                ROOM_ITEM,
                lambda: self.ctrl.set_room_listening(not room),
                checked=lambda _i: bool(room),
            ),
            Item(
                SENSITIVITY_ITEM,
                pystray.Menu(
                    *(sensitivity_item(n) for n in SENSITIVITY_PRESETS),
                    pystray.Menu.SEPARATOR,
                    Item(SENSITIVITY_HINT, None, enabled=False),
                ),
            ),
            Item(
                "Open live transcript",
                self._open_live,
                enabled=lambda _i: bool(self._live_dir),  # pyright: ignore[reportArgumentType] - pystray evaluates callables
            ),
            pystray.Menu.SEPARATOR,
            Item("Open transcripts folder", self._open_folder),
            Item("Recent transcripts", pystray.Menu(recent)),
            Item("Search transcripts…", lambda: self.search.post("ask")),
            Item("Export latest transcript (DOCX + PDF)", lambda: self.ctrl.export_async()),
            Item("Meeting notes…", lambda: self.ctrl.notes_async()),
            Item("Summarize a meeting…", lambda: self.ctrl.notes_async(purpose="summarize")),
            Item("Forget all voices…", self._forget_voices),
            Item("Permissions", pystray.Menu(perms)),
            Item("Languages", pystray.Menu(languages)),
            Item("Delete audio after", pystray.Menu(retention)),
            Item("Summaries with", pystray.Menu(summaries)),
            Item("Launch at login", lambda: self._toggle_login(login), checked=lambda _i: login),
            Item("Settings…", lambda: self.ctrl.open_settings_async()),
            Item("Edit config.toml", lambda: open_path(CONFIG_PATH, True)),
            Item("Reveal logs", lambda: reveal_logs()),
            pystray.Menu.SEPARATOR,
            Item("Quit", self._quit),
        )

    def _open_folder(self) -> None:
        if err := open_output_folder(self.cfg.output_dir):
            self._notify("Can't open transcripts folder", err)

    def _set_retention(self, days: int) -> None:
        self.ctrl.set_retention(days)

    def _choose_summary(self, provider: str) -> None:
        self.ctrl.set_summary_provider(provider, self._ask_key)

    def _sign_in(self, provider: str) -> None:
        self.ctrl.sign_in_async(provider, self._ask_key)

    def _sign_out(self) -> None:
        self.ctrl.sign_out_async()

    def _ask_key(self, provider: str) -> str:
        """The sign-in prompt: a Tk entry that shows the key as asterisks. It runs on the worker
        that asked, with its own Tk root (as the notes window has its own thread)."""
        import tkinter as tk
        from tkinter import simpledialog

        root = tk.Tk()
        root.withdraw()
        try:
            key = simpledialog.askstring("RecAndCC", SIGN_IN_TEXT[provider], show="*", parent=root)
            return key or ""
        finally:
            root.destroy()

    def _toggle_captions(self) -> None:
        self.ctrl.menu_set("live_captions", not self.cfg.live_captions)
        self._apply_captions()

    def _apply_captions(self) -> None:
        if not self.cfg.live_captions:
            self.captions.post("hide")
        elif self._live_id is not None:
            self.captions.post("reveal")

    def _open_live(self) -> None:
        if self._live_dir:
            open_session_async(self._live_dir, open_path, live=True)

    def _toggle_login(self, shown: bool) -> None:
        try:
            if autostart.is_enabled() != shown:
                return
            if shown:
                autostart.disable()
                self._login_enabled = False
                self.ctrl.menu_set("autostart", False)
            else:
                autostart.enable()
                self._login_enabled = True
                self.ctrl.menu_set("autostart", True)
        except autostart.LoginEntryConflict as e:
            self._notify("Launch at login", str(e))
        except Exception:
            log.exception("autostart toggle failed")

    def _quit(self) -> None:
        self._stop.set()
        try:
            self.ctrl.shutdown()
        finally:
            self.icon.stop()

    # ------------------------------------------------------------------ speaker names
    def _can_name(self) -> bool:
        return bool(self.ctrl.speaker_names_enabled and self.ctrl.recent)

    def _begin_naming(self) -> bool:
        """One naming flow at a time. A flow older than NAMING_STALE_S (longer than its dialogs
        can stay open) is treated as lost, so a worker that never reported can't block naming
        until restart."""
        with self._naming_lock:
            now = time.monotonic()
            if self._naming_open and now - self._naming_since < NAMING_STALE_S:
                return False
            self._naming_open, self._naming_since = True, now
            return True

    def _end_naming(self) -> None:
        with self._naming_lock:
            self._naming_open = False

    def _name_speakers(self) -> None:
        """Pick a recent session (dialog on a worker), then list its speakers (Controller
        worker, ``speakers`` event). One flow, one dialog at a time."""
        recent = list(self.ctrl.recent)
        if not self._can_name():
            return
        if not self._begin_naming():
            self._notify("Naming already in progress", "Finish or cancel the open dialog first.")
            return  # cleared by the "named" event or a cancel/notice below

        def run() -> None:
            handed_over = False
            try:
                labels = [transcript_label(p) for p in recent]
                i = self._dialog(
                    "Name speakers", "Name the speakers of:", choices=labels, ok="Next"
                )
                if isinstance(i, int) and 0 <= i < len(recent):
                    self.ctrl.speakers_async(recent[i].parent)
                    handed_over = True  # the "speakers" event continues the flow
            finally:
                if not handed_over:
                    self._end_naming()

        threading.Thread(target=run, daemon=True, name="name-speakers-pick").start()

    def _pick_speaker(self, directory, speakers) -> None:
        if notice := speakers_notice(speakers):
            self._end_naming()
            self._notify(*notice)
            return

        def run() -> None:
            dispatched = False
            try:
                labels = [
                    speaker_choice_label(n, lbl, ln) for n, (lbl, ln) in enumerate(speakers, 1)
                ]
                i = self._dialog(
                    "Name speakers", "Who is this? (first lines shown)", choices=labels, ok="Name…"
                )
                if not (isinstance(i, int) and 0 <= i < len(speakers)):
                    return
                label = speakers[i][0]
                name = self._dialog("Name speakers", f"Name for {label}:", entry=True, ok="Save")
                if isinstance(name, str) and name.strip():
                    dispatched = True  # the "named" event clears the guard
                    self.ctrl.name_speaker_async(directory, label, name.strip())
            finally:
                if not dispatched:
                    self._end_naming()

        threading.Thread(target=run, daemon=True, name="name-speaker-dialog").start()

    def _forget_voices(self) -> None:
        """Confirm, then delete through ``voices.forget_all`` (as ``voices delete --all``).
        Cancel, closing or leaving the dialog until it times out deletes nothing."""

        with self._naming_lock:  # a second click while the confirmation is up does nothing
            if self._forget_open:
                return
            self._forget_open = True

        def run() -> None:
            try:
                if (
                    self._dialog(
                        "Forget all voices", FORGET_VOICES_TEXT, ok="Forget all voices", danger=True
                    )
                    is True
                ):
                    self.ctrl.forget_voices_async()
            finally:
                with self._naming_lock:
                    self._forget_open = False

        threading.Thread(target=run, daemon=True, name="forget-voices-dialog").start()

    def _summary_pick(self, notes) -> None:
        """The "Summarize a meeting…" picker: one list of the meetings with a transcript, in a
        dialog on a worker thread (as the speaker pickers are); the pick goes to the Controller.
        One list at a time, as on macOS."""
        choices = notes_ui.summary_choices(notes)
        if not choices:
            self._notify("No transcripts to summarize yet", "Transcribe a meeting first.")
            return
        with self._naming_lock:
            if self._summary_open:
                return
            self._summary_open = True
        labels = [notes_ui.note_label(n) for n in choices]
        pick = notes_ui.SUMMARY_PICK

        def run() -> None:
            try:
                i = self._dialog(pick["title"], pick["prompt"], choices=labels, ok=pick["ok"])
                if isinstance(i, int) and 0 <= i < len(choices):
                    choices[i].act(self.ctrl.note_action_async, "summarize", reopen=False)
            finally:
                with self._naming_lock:
                    self._summary_open = False

        threading.Thread(target=run, daemon=True, name="summary-pick").start()

    # ------------------------------------------------------------------ polling
    def _poll(self) -> None:
        while not self._stop.wait(0.5):
            try:
                self._drain()
                self._render()
                self.ctrl.refresh_async()
            except Exception:
                log.exception("tray poll failed")

    def _notify(self, title: str, msg: str, *, prompt_id: int | None = None) -> None:
        with self._notice_lock:
            try:
                self.icon.notify(msg, title)
                self._ask_notice_id = prompt_id
            except Exception:
                log.debug("notify failed", exc_info=True)

    def _retire_ask_notice(self, current_id: int | None) -> None:
        # Win32 removes the current balloon for this icon, irrespective of its origin.
        with self._notice_lock:
            if self._ask_notice_id is not None and self._ask_notice_id != current_id:
                self._ask_notice_id = None
                try:
                    self.icon.remove_notification()
                except Exception:
                    log.debug("removing Ask notification failed", exc_info=True)

    def _drain(self) -> None:
        while True:
            try:
                ev = self.ctrl.events.get_nowait()
            except Exception:
                return
            if ev[0] == "prompt":
                _, app, kind, pid = ev
                if pid is None or self.ctrl.engine.state.prompt_id != pid:
                    continue
                self._notify(*prompt_notice(app, kind), prompt_id=pid)
                self.captions.post("prompt", self._prompt_window, app, kind, pid)
            elif ev[0] == "notice":
                self._notify(ev[1], ev[2])
            elif ev[0] == "settings_saved":
                if "live_captions" in ev[1]:
                    self._apply_captions()
                self._notify("Settings saved", "Applied")
            elif ev[0] == "settings_fallback":
                self._notify("Settings window unavailable", "Opening config.toml")
                threading.Thread(target=open_path, args=(CONFIG_PATH, True), daemon=True).start()
            elif ev[0] == "live_start":
                _, self._live_id, title, self._live_dir = ev
                self.captions.post("show", title, bool(self.cfg.live_captions))
            elif ev[0] == "live":
                if ev[1] == self._live_id:
                    self.captions.post("append", ev[2])
            elif ev[0] in ("capture_end", "live_end") and ev[1] == self._live_id:
                self.captions.post("end")
                if ev[0] == "capture_end":
                    _, _, directory, kept = ev
                    self._live_id = None
                    if kept:
                        self._last_kept_live_dir = directory
                    self._live_dir = self._last_kept_live_dir
            elif ev[0] == "speakers":
                self._pick_speaker(ev[1], ev[2])
            elif ev[0] == "named":  # notices never carry a name or label
                self._end_naming()
                self._notify(*named_notice(ev[3]))
            elif ev[0] == "forgot":
                self._notify(*forgot_notice(ev[1]))
            elif ev[0] == "search":
                self.search.post("results", ev[1], ev[2])  # failures and no matches too
            elif ev[0] == "notes":
                self.notes.post("notes", ev[1])
            elif ev[0] == "summary_notes":
                self._summary_pick(ev[1])
            elif ev[0] == "summary_ready":
                self._notify("Summary ready", ev[2])
                threading.Thread(target=open_path, args=(ev[1],), daemon=True).start()
            elif ev[0] == "summary_needs_key":
                self.ctrl.on_summary_needs_key(ev[1], ev[2], self._ask_key)
            elif ev[0] == "transcribed":
                _, s, res = ev
                self._notify(
                    "Transcription failed" if isinstance(res, Exception) else "Transcript ready",
                    s.trigger_app or s.directory.name,
                )

    def _render(self) -> None:
        st = self.ctrl.engine.state
        self._retire_ask_notice(st.prompt_id)
        if st.status == RECORDING:
            color = COLORS["rec"]
        elif st.status == PROMPTING:
            color = COLORS["prompt"]
        else:
            color = COLORS[str(st.mode)] if str(st.mode) in COLORS else COLORS["ask"]
        try:
            pending = self.ctrl.tq.pending() > 0
        except Exception:
            pending = False
        warn = bool(self.ctrl.missing_permissions())
        look = (color, pending, warn)
        if look != self._last_look:
            self._last_look = look
            self.icon.icon = make_icon(color, pending, warn)
        self.icon.title = f"RecAndCC — {self.ctrl.title(st)}"[:127]
        self._login_enabled = autostart.is_enabled()

    # ------------------------------------------------------------------ prompts
    def _answer(self, prompt_id, choice: str) -> None:
        self.ctrl.engine.respond(choice, prompt_id)

    def _prompt_window(self, parent, app: str, kind: TriggerKind, prompt_id) -> None:
        import tkinter as tk

        if prompt_id is None or self.ctrl.engine.state.prompt_id != prompt_id:
            return
        root = tk.Toplevel(parent)
        timer = None
        root.title("RecAndCC")
        root.attributes("-topmost", True)
        root.resizable(False, False)
        tk.Label(
            root,
            text=keep_prompt_text(app, kind, self.cfg.detection.ask_timeout_action),
            padx=20,
            pady=12,
            justify="left",
        ).pack()
        row = tk.Frame(root, pady=8)
        row.pack()

        def close():
            nonlocal timer
            if timer is not None:
                root.after_cancel(timer)
                timer = None
            root.destroy()

        def choose(c):
            self._answer(prompt_id, c)
            close()

        root.protocol("WM_DELETE_WINDOW", close)

        for label, c in PROMPT_BUTTONS:
            tk.Button(row, text=label, width=10, command=lambda c=c: choose(c)).pack(
                side="left", padx=4
            )
        deadline = time.monotonic() + max(5, self.cfg.detection.ask_timeout_s)

        def check():
            nonlocal timer
            timer = None
            st = self.ctrl.engine.state
            if time.monotonic() > deadline or st.prompt_id != prompt_id:
                close()
            else:
                timer = root.after(500, check)

        timer = root.after(500, check)

    def _onboard(self) -> None:
        # Windows has no TCC-style prompts; just point at the privacy settings if needed.
        if not self.ctrl.missing_permissions():
            return
        try:
            import tkinter as tk
            from tkinter import messagebox

            root = tk.Tk()
            root.withdraw()
            try:
                if messagebox.askyesno(
                    "Welcome to RecAndCC",
                    ONBOARDING_TEXT + "\n\nOpen microphone privacy settings now?",
                    parent=root,
                ):
                    os.startfile("ms-settings:privacy-microphone")  # type: ignore[attr-defined]
            finally:
                root.destroy()
        except Exception:
            log.debug("onboarding dialog failed", exc_info=True)

    def run(self) -> None:
        threading.Thread(target=self._poll, daemon=True, name="tray-poll").start()
        threading.Thread(target=self._onboard, daemon=True, name="onboarding").start()
        try:
            self.icon.run()
        finally:
            self.ctrl.close_settings_and_wait()


def run_app(ctrl: Controller) -> None:
    TrayApp(ctrl).run()
