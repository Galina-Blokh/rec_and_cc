"""Launch-at-login: macOS LaunchAgent / Windows HKCU Run key.

macOS: if RecAndCC.app exists (we're running inside it — ``RCC_APP_BUNDLE`` — or it's
installed in ~/Applications or /Applications) the agent launches the *app* via
``/usr/bin/open -a``, so TCC permissions (microphone, system audio) belong to RecAndCC.app.
Otherwise it falls back to ``<current python> -m recandcc run``.

The plist only takes effect at the next login (we deliberately don't ``launchctl load`` it,
which would start a second instance right now).

Windows registry enable/disable was checked on Windows 11. The first tray after sign-in
still needs owner verification (#5). The Run value is
``HKCU\\Software\\Microsoft\\Windows\\CurrentVersion\\Run\\RecAndCC``.
"""

from __future__ import annotations

import ntpath
import os
import plistlib
import re
import sys
from pathlib import Path, PureWindowsPath

from .config import LOG_DIR

LABEL = "com.gblokh.recandcc"
PLIST_PATH = Path.home() / "Library" / "LaunchAgents" / f"{LABEL}.plist"
WIN_RUN_KEY = r"Software\Microsoft\Windows\CurrentVersion\Run"
WIN_VALUE = "RecAndCC"
APP_NAME = "RecAndCC.app"


def find_app_bundle() -> Path | None:
    env = os.environ.get("RCC_APP_BUNDLE")
    candidates = [Path(env)] if env else []
    candidates += [Path.home() / "Applications" / APP_NAME, Path("/Applications") / APP_NAME]
    for c in candidates:
        if c.suffix == ".app" and c.is_dir():
            return c
    return None


def mac_program_arguments() -> list[str]:
    app = find_app_bundle()
    if app is not None:
        return ["/usr/bin/open", "-a", str(app)]
    return [sys.executable, "-m", "recandcc", "run"]


def _mac_plist() -> dict:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    return {
        "Label": LABEL,
        "ProgramArguments": mac_program_arguments(),
        "RunAtLoad": True,
        "KeepAlive": False,
        "ProcessType": "Interactive",
        "StandardOutPath": str(LOG_DIR / "launchd.out.log"),
        "StandardErrorPath": str(LOG_DIR / "launchd.err.log"),
        "WorkingDirectory": str(Path.home()),
    }


def _installed_launcher() -> Path | None:
    """Identify the installer's versioned layout, independent of the active revision."""
    runtime = Path(sys.executable).parent
    root = runtime.parent
    if (
        root.name.lower() == "app"
        and root.parent.name.lower() == "recandcc"
        and re.fullmatch(r"v-[0-9a-f]{40}", runtime.name)
        and (runtime / "build-inputs.json").is_file()
    ):
        return root / "RecAndCC.exe"
    return None


def _win_command() -> str:
    launcher = _installed_launcher()
    if launcher is not None:
        return f'"{launcher}" run'
    exe = Path(sys.executable)
    pyw = exe.with_name("pythonw.exe")  # no console window
    return f'"{pyw if pyw.exists() else exe}" -m recandcc run'


class LoginEntryConflict(OSError):
    """The Run value belongs to a different installation or command."""

    def __init__(self) -> None:
        super().__init__(
            "Another command owns the RecAndCC login entry. Turn off launch at login in the "
            rf"owning installation, or inspect HKCU\{WIN_RUN_KEY}\{WIN_VALUE} in Registry Editor."
        )


def _win_entry(key) -> bool:
    """Return whether our command is present, or raise on a name collision."""
    if sys.platform != "win32":
        raise OSError("Windows registry access requires Windows")
    import winreg

    try:
        value, kind = winreg.QueryValueEx(key, WIN_VALUE)
    except FileNotFoundError:
        return False
    launcher = _installed_launcher()
    if launcher is not None:
        suffix = '" run'
        if (
            kind == winreg.REG_SZ
            and isinstance(value, str)
            and value.startswith('"')
            and value.endswith(suffix)
            and ntpath.normcase(value[1 : -len(suffix)]) == ntpath.normcase(launcher)
        ):
            return True
        raise LoginEntryConflict()
    suffix = '" -m recandcc run'
    if (
        kind == winreg.REG_SZ
        and isinstance(value, str)
        and value.startswith('"')
        and value.endswith(suffix)
    ):
        exe = PureWindowsPath(sys.executable)
        candidates = {exe, exe.with_name("pythonw.exe")}
        if exe.name.lower() == "pythonw.exe":
            candidates.add(exe.with_name("python.exe"))
        # Only the path is case-insensitive. Keep quotes, arguments and value type exact.
        if ntpath.normcase(value[1 : -len(suffix)]) in {ntpath.normcase(p) for p in candidates}:
            return True
    raise LoginEntryConflict()


def _win_enabled() -> bool:
    if sys.platform != "win32":
        return False
    import winreg

    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, WIN_RUN_KEY) as key:
            return _win_entry(key)
    except FileNotFoundError:
        return False


def enable() -> None:
    if sys.platform == "darwin":
        PLIST_PATH.parent.mkdir(parents=True, exist_ok=True)
        with open(PLIST_PATH, "wb") as f:
            plistlib.dump(_mac_plist(), f)
    elif sys.platform == "win32":
        import winreg

        access = winreg.KEY_QUERY_VALUE | winreg.KEY_SET_VALUE
        with winreg.CreateKeyEx(winreg.HKEY_CURRENT_USER, WIN_RUN_KEY, 0, access) as k:
            if not _win_entry(k):
                launcher = _installed_launcher()
                if launcher is not None and not launcher.is_file():
                    raise OSError(
                        "The installed launcher is missing. Run setup again to repair it."
                    )
                winreg.SetValueEx(k, WIN_VALUE, 0, winreg.REG_SZ, _win_command())
    else:
        raise NotImplementedError(sys.platform)


def disable() -> None:
    if sys.platform == "darwin":
        PLIST_PATH.unlink(missing_ok=True)
    elif sys.platform == "win32":
        import winreg

        try:
            access = winreg.KEY_QUERY_VALUE | winreg.KEY_SET_VALUE
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, WIN_RUN_KEY, 0, access) as k:
                if _win_entry(k):
                    winreg.DeleteValue(k, WIN_VALUE)
        except FileNotFoundError:
            pass
    else:
        raise NotImplementedError(sys.platform)


def is_enabled() -> bool:
    if sys.platform == "darwin":
        return PLIST_PATH.exists()
    if sys.platform == "win32":
        try:
            return _win_enabled()
        except LoginEntryConflict:
            return False
    return False


def describe() -> str:
    if sys.platform == "darwin":
        where = str(PLIST_PATH)
        cmd = " ".join(mac_program_arguments())
        enabled = is_enabled()
    elif sys.platform == "win32":
        where, cmd = rf"HKCU\{WIN_RUN_KEY}\{WIN_VALUE}", _win_command()
        try:
            enabled = _win_enabled()
        except LoginEntryConflict as e:
            return str(e)
    else:
        return "unsupported platform"
    return f"{'enabled' if enabled else 'disabled'} ({where}; command: {cmd})"
