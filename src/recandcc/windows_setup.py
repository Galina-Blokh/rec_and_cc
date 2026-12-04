"""Keep Windows setup from modifying a runtime while a CLI command is using it."""

from __future__ import annotations

import sys
from collections.abc import Iterator
from contextlib import contextmanager

from .windows_identity import current_user_sid, security_attributes


class SetupInProgress(OSError):
    """Setup and app operations need exclusive use of the installed runtime."""


def mutex_prefix(sid: str) -> str:
    return "Global\\RecAndCC." + sid + "."


@contextmanager
def runtime_guard() -> Iterator[None]:
    """Keep Runtime alive while a command runs. Setup uses the inverse handshake."""
    if sys.platform != "win32":
        raise OSError("Windows only")
    import ctypes
    from ctypes import wintypes

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateMutexExW.argtypes = [
        ctypes.c_void_p,
        wintypes.LPCWSTR,
        wintypes.DWORD,
        wintypes.DWORD,
    ]
    kernel.CreateMutexExW.restype = wintypes.HANDLE
    kernel.OpenMutexW.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.LPCWSTR]
    kernel.OpenMutexW.restype = wintypes.HANDLE
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]

    sid = current_user_sid()
    prefix = mutex_prefix(sid)
    with security_attributes(f"D:P(A;;GA;;;{sid})(A;;GA;;;SY)") as attributes:
        running = kernel.CreateMutexExW(attributes, prefix + "Runtime", 0, 0x00100000)
        if not running:
            raise ctypes.WinError(ctypes.get_last_error())
    try:
        setup = kernel.OpenMutexW(0x00100000, False, prefix + "Setup")  # SYNCHRONIZE
        if setup:
            kernel.CloseHandle(setup)
            raise SetupInProgress("RecAndCC setup is active. Try again after setup closes.")
        error = ctypes.get_last_error()
        if error == 5:  # Existence is enough. Setup may be running at a higher integrity level.
            raise SetupInProgress("RecAndCC setup is active or its lock is inaccessible.")
        if error != 2:  # ERROR_FILE_NOT_FOUND is the only safe absence.
            raise ctypes.WinError(error)
        yield
    finally:
        kernel.CloseHandle(running)
