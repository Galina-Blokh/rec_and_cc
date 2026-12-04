"""Check the installed tray's Win32 message window from its own disposable profile."""

import ctypes
import subprocess
import sys
import time
from ctypes import wintypes
from pathlib import Path

import psutil
from pystray._util.win32 import WM_STOP, PostMessage

from recandcc.config import load_config


def tray_windows(pids: set[int]) -> list[int]:
    user = ctypes.WinDLL("user32", use_last_error=True)
    callback_type = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    user.EnumWindows.argtypes = [callback_type, wintypes.LPARAM]
    user.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
    user.GetClassNameW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
    found = []

    @callback_type
    def visit(hwnd, _):
        pid = wintypes.DWORD()
        user.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        if pid.value in pids:
            name = ctypes.create_unicode_buffer(256)
            user.GetClassNameW(hwnd, name, len(name))
            if name.value.endswith("SystemTrayIcon"):
                found.append(hwnd)
        return True

    if not user.EnumWindows(visit, 0):
        raise ctypes.WinError(ctypes.get_last_error())
    return found


if __name__ == "__main__":
    cfg = load_config()
    if cfg.detection.mode != "off" or cfg.detection.room_listening or cfg.hotkey:
        raise SystemExit("The tray check requires Off and a disabled shortcut.")
    exe = Path(sys.argv[1]).resolve(strict=True)
    with subprocess.Popen([exe, "run"]) as launcher:  # noqa: S603
        parent = psutil.Process(launcher.pid)
        try:
            end = time.monotonic() + 90
            while time.monotonic() < end and launcher.poll() is None:
                windows = tray_windows({p.pid for p in parent.children(recursive=True)})
                if windows:
                    for hwnd in windows:
                        PostMessage(hwnd, WM_STOP, 0, 0)
                    break
                time.sleep(0.25)
            else:
                raise RuntimeError("The installed tray did not create its Windows message window.")
            if launcher.wait(timeout=30):
                raise RuntimeError("The installed tray exited with an error.")
        finally:
            if launcher.poll() is None:
                for child in parent.children(recursive=True):
                    child.terminate()
                launcher.terminate()
