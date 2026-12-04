"""Keep Windows setup from modifying a runtime while a CLI command is using it."""

from __future__ import annotations

import sys
from collections.abc import Iterator
from contextlib import contextmanager

from .windows_identity import current_user_sid


class SetupInProgress(OSError):
    """Setup and app operations need exclusive use of the installed runtime."""


@contextmanager
def runtime_guard() -> Iterator[None]:
    """Keep Runtime alive while a command runs. Setup uses the inverse handshake."""
    if sys.platform != "win32":
        raise OSError("Windows only")
    import ctypes
    from ctypes import wintypes

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateMutexW.argtypes = [ctypes.c_void_p, wintypes.BOOL, wintypes.LPCWSTR]
    kernel.CreateMutexW.restype = wintypes.HANDLE
    kernel.OpenMutexW.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.LPCWSTR]
    kernel.OpenMutexW.restype = wintypes.HANDLE
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]

    prefix = "Global\\RecAndCC." + current_user_sid() + "."
    running = kernel.CreateMutexW(None, False, prefix + "Runtime")
    if not running:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        setup = kernel.OpenMutexW(0x00100000, False, prefix + "Setup")  # SYNCHRONIZE
        if setup:
            kernel.CloseHandle(setup)
            raise SetupInProgress("RecAndCC setup is active. Try again after setup closes.")
        error = ctypes.get_last_error()
        if error != 2:  # ERROR_FILE_NOT_FOUND is the only safe absence.
            raise ctypes.WinError(error)
        yield
    finally:
        kernel.CloseHandle(running)
