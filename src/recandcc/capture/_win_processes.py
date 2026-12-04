"""Read process names and parents in one OS snapshot; open only candidate executables."""

from __future__ import annotations

import ctypes as ct
import ntpath
import sys
from dataclasses import dataclass

from ..models import AppTarget

if sys.platform == "win32":
    from ctypes.wintypes import BOOL, DWORD, HANDLE, LONG, WCHAR

    class _Entry(ct.Structure):
        _fields_ = [
            ("size", DWORD),
            ("usage", DWORD),
            ("pid", DWORD),
            ("heap", ct.c_size_t),
            ("module", DWORD),
            ("threads", DWORD),
            ("parent", DWORD),
            ("priority", LONG),
            ("flags", DWORD),
            ("name", WCHAR * 260),
        ]

    _kernel = ct.WinDLL("kernel32", use_last_error=True)
    _snapshot = _kernel.CreateToolhelp32Snapshot
    _snapshot.argtypes, _snapshot.restype = [DWORD, DWORD], HANDLE
    _first, _next = _kernel.Process32FirstW, _kernel.Process32NextW
    for _read in (_first, _next):
        _read.argtypes, _read.restype = [HANDLE, ct.POINTER(_Entry)], BOOL
    _close = _kernel.CloseHandle
    _close.argtypes, _close.restype = [HANDLE], BOOL


@dataclass(frozen=True)
class Process:
    pid: int
    parent: int
    name: str
    path: str
    birth: float | None


def _names() -> dict[int, tuple[int, str]]:
    if sys.platform != "win32":
        raise OSError("Requires Windows")
    handle = _snapshot(2, 0)  # TH32CS_SNAPPROCESS
    if handle == ct.c_void_p(-1).value:
        raise ct.WinError(ct.get_last_error())
    try:
        entry = _Entry()
        entry.size = ct.sizeof(entry)
        result = {}
        more = _first(handle, ct.byref(entry))
        while more:
            result[entry.pid] = (entry.parent, entry.name.lower())
            more = _next(handle, ct.byref(entry))
        if ct.get_last_error() != 18:  # ERROR_NO_MORE_FILES
            raise ct.WinError(ct.get_last_error())
        return result
    finally:
        _close(handle)


def inventory(target: AppTarget, restart: str | None) -> dict[int, Process]:
    import psutil

    entries = _names()
    wanted = {entries[pid][1] for pid in target.pids if pid in entries}
    if restart:
        wanted = {ntpath.basename(restart)}
    result = {}
    for pid, (parent, name) in entries.items():
        path, birth = "", None
        if name in wanted:
            try:
                proc = psutil.Process(pid)
                birth, path = proc.create_time(), ntpath.normcase(proc.exe())
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                path = ""  # Keep unreadable candidates so ambiguity cannot disappear.
        result[pid] = Process(pid, parent, name, path, birth)
    return result
