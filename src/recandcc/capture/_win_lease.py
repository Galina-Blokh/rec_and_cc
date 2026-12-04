"""Hold the verified Windows process object while its PID is used to start capture."""

from __future__ import annotations

import ctypes as ct
import ntpath
import sys
from contextlib import contextmanager

if sys.platform == "win32":
    from ctypes.wintypes import BOOL, DWORD, HANDLE

    _kernel = ct.WinDLL("kernel32", use_last_error=True)
    _open = _kernel.OpenProcess
    _open.argtypes, _open.restype = [DWORD, BOOL, DWORD], HANDLE
    _wait = _kernel.WaitForSingleObject
    _wait.argtypes, _wait.restype = [HANDLE, DWORD], DWORD
    _close = _kernel.CloseHandle
    _close.argtypes, _close.restype = [HANDLE], BOOL


@contextmanager
def pin_process(root):
    if sys.platform != "win32":
        raise OSError("Requires Windows")
    import psutil

    handle = _open(0x101000, False, root.pid)  # SYNCHRONIZE | PROCESS_QUERY_LIMITED_INFORMATION
    if not handle:
        raise OSError("Cannot hold the selected Windows process")
    try:

        def ended():
            return _wait(handle, 0) != 258  # WAIT_TIMEOUT alone identifies a live process

        process = psutil.Process(root.pid)
        if (
            process.create_time() != root.birth
            or ntpath.normcase(process.exe()) != root.path
            or ended()
        ):
            raise OSError("Selected process identity changed")
        yield ended
    finally:
        _close(handle)
