"""Native Settings: a Windows dialog or ``rcc-audiotap settings`` (macOS, SwiftUI).

Both frontends receive a snapshot of settings and return the values on Save. The controller
validates and persists only the changes. Windows passes the snapshot in memory. On macOS,
the helper reads a temporary JSON snapshot and prints one JSON line when its window closes.

Protocol (stdout, one line): ``{"settings": "saved", "values": {...}}`` or
``{"settings": "cancelled"}``. An old helper has no ``settings`` subcommand: it exits with
status 2 and no JSON, which ``run_settings`` reports as ``SettingsUnavailable``.
"""

from __future__ import annotations

import contextlib
import json
import logging
import signal
import subprocess
import sys
import tempfile
import threading
from pathlib import Path
from typing import Protocol

from .config import Config

log = logging.getLogger(__name__)

# The window waits for the owner: generous, but never hangs forever.
SETTINGS_TIMEOUT_S = 15 * 60.0


class _OpenDialog(Protocol):
    def raise_window(self) -> None: ...
    def cancel(self) -> None: ...


_proc_lock = threading.Lock()
_proc: subprocess.Popen | None = None  # the open window's helper, so quitting can close it
_dialog: _OpenDialog | None = None
_ready = threading.Event()  # the open window printed "ready": its signal handlers are in
_closing = threading.Event()  # set when the app quits: a window starting now is killed


class SettingsUnavailable(RuntimeError):
    """The native settings frontend is unavailable."""


def offered_models() -> tuple[str, ...]:
    """The model picker's choices: the Whisper names the app offers, each pinned to a commit
    (transcribe/revisions.py), so a pick never fetches an unpinned repo."""
    from .transcribe.revisions import OFFERED_MODELS

    return OFFERED_MODELS


def snapshot(cfg: Config) -> dict:
    """The values the window shows. Settings only, no transcript or audio content.
    ``model`` is a choice saved in this window but not loaded until the app restarts."""
    tr = cfg.transcription
    return {
        "mode": str(cfg.detection.mode),
        "output_dir": str(cfg.output_dir),
        "languages": list(tr.languages),
        "keep_audio": tr.keep_audio,
        "live": tr.live,
        "live_captions": cfg.live_captions,
        "model": getattr(tr, "_pending_model", None) or tr.model,
        "models": list(offered_models()),
        "speaker_names": tr.speaker_names,
        "hotkey": cfg.hotkey,
    }


def _changed(key: str, before, after) -> bool:
    """Did the user change this value? The window returns languages in its own fixed order
    (en, ru, he first), so the set is compared: a reorder is not an edit, and the user's own
    spelling ("iw") and order in config.toml are left alone."""
    if key == "languages" and isinstance(before, list) and isinstance(after, list):
        try:
            return set(before) != set(after)
        except TypeError:
            return True
    return before != after


def _kill(proc: subprocess.Popen) -> None:
    with contextlib.suppress(OSError):
        proc.kill()


def raise_settings() -> None:
    """Ask the open settings frontend to bring its active window to the front."""
    if sys.platform == "win32":
        with _proc_lock:
            dialog = _dialog
        if dialog is not None:
            dialog.raise_window()
        return
    with _proc_lock:
        proc = _proc
    if proc is not None and _ready.is_set() and proc.poll() is None:
        with contextlib.suppress(OSError):  # it may have just exited
            proc.send_signal(signal.SIGUSR1)


def close_settings() -> None:
    """Close the settings window if one is open (the app is quitting)."""
    _closing.set()
    with _proc_lock:
        proc = _proc
        dialog = _dialog
    if dialog is not None:
        dialog.cancel()
    if proc is not None and proc.poll() is None:
        with contextlib.suppress(OSError):  # it may have just exited
            proc.terminate()  # never waits here: this runs on the UI thread during Quit
        killer = threading.Timer(2.0, _kill, args=(proc,))  # in case it ignores SIGTERM
        killer.daemon = True
        killer.start()


def _run_windows(shown: dict, timeout: float) -> dict | None:
    global _dialog
    if sys.platform != "win32":
        raise SettingsUnavailable("Windows Settings requires Win32")
    try:
        from .ui.settings_win import SettingsDialog

        dialog = SettingsDialog(shown)
        with _proc_lock:
            if _closing.is_set():
                return None
            _dialog = dialog
        try:
            return dialog.show(timeout)
        finally:
            with _proc_lock:
                _dialog = None
    except (ImportError, OSError, AttributeError) as error:
        raise SettingsUnavailable(
            f"Windows could not open Settings ({type(error).__name__})"
        ) from error


def _changes(shown: dict, values: dict | None) -> dict | None:
    if values is None:
        return None
    return {k: v for k, v in values.items() if _changed(k, shown.get(k), v)}


def run_settings(cfg: Config, timeout: float = SETTINGS_TIMEOUT_S) -> dict | None:
    """Show the window and wait for it to close (blocks: call off the UI thread).

    Returns the changed fields on Save, or None on cancellation. Raises SettingsUnavailable
    when the platform frontend cannot show the window."""
    if sys.platform == "win32":
        shown = snapshot(cfg)
        return _changes(shown, _run_windows(shown, timeout))
    if sys.platform != "darwin":
        raise SettingsUnavailable("this platform has no native settings window")
    from .native import HelperNotFoundError, find_helper

    try:
        helper = find_helper()
    except HelperNotFoundError as e:
        raise SettingsUnavailable(str(e)) from e
    if _closing.is_set():
        return None
    shown = snapshot(cfg)  # what the window starts with: the baseline for "changed"
    with tempfile.TemporaryDirectory(prefix="rcc-settings-") as tmp:
        snap = Path(tmp) / "settings.json"
        snap.write_text(json.dumps(shown), encoding="utf-8")
        global _proc
        try:
            proc = subprocess.Popen(  # noqa: S603 - fixed argv: our own helper, no shell
                [str(helper), "settings", "--config", str(snap)],
                stdin=subprocess.PIPE,  # held open: EOF (we died) closes the window
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,  # nothing worth keeping, and never a full pipe
                text=True,
            )
        except OSError as e:
            raise SettingsUnavailable(f"settings window failed: {e}") from e
        with _proc_lock:
            _proc = proc
            if _closing.is_set():
                _kill(proc)  # quit raced with the start: don't leave a Dock icon behind
        _ready.clear()
        timer = threading.Timer(timeout, _kill, args=(proc,))
        timer.daemon = True
        timer.start()
        out: list[str] = []
        try:
            for line in proc.stdout or ():  # until the helper exits
                out.append(line)
                if '"ready"' in line:
                    _ready.set()
            stdout = "".join(out)
            proc.wait()
            timed_out = not timer.is_alive() and proc.returncode == -signal.SIGKILL
        finally:
            timer.cancel()
            _ready.clear()
            with _proc_lock:
                _proc = None
            if proc.stdin is not None:
                proc.stdin.close()
        if timed_out:
            log.warning("settings window timed out; treated as cancelled")
            return None
    lines = [ln for ln in stdout.splitlines() if ln.strip() and '"ready"' not in ln]
    try:
        reply = json.loads(lines[-1])
        state = reply["settings"]
    except (IndexError, ValueError, KeyError, TypeError) as e:
        if proc.returncode == 0 or proc.returncode < 0:
            return None  # closed by SIGTERM (app quitting) or killed: same as cancelled
        log.info("rcc-audiotap settings gave no answer (exit %s)", proc.returncode)
        raise SettingsUnavailable("the helper has no settings window (rebuild it)") from e
    if state == "saved" and isinstance(reply.get("values"), dict):
        # only what the user changed: edits made to config.toml meanwhile are not reverted
        return _changes(shown, reply["values"])
    return None
