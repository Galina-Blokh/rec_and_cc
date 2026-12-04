"""Native dialog font and selection-only Windows folder picker."""

from __future__ import annotations

import ctypes as ct
import logging
import ntpath
import sys
from collections.abc import Callable
from ctypes import wintypes as wt

from .settings_form import fitting_points

if sys.platform != "win32":
    raise ImportError("Windows settings require Win32")

user = ct.WinDLL("user32", use_last_error=True)
kernel = ct.WinDLL("kernel32", use_last_error=True)
_shell = ct.WinDLL("shell32", use_last_error=True)
_ole = ct.WinDLL("ole32", use_last_error=True)


def bind(dll, name, result, *args):
    func = getattr(dll, name)
    func.restype = result
    func.argtypes = args
    return func


class _LogFont(ct.Structure):
    _fields_ = [
        ("height", wt.LONG),
        ("other_longs", wt.LONG * 4),
        ("attributes", wt.BYTE * 8),
        ("face", wt.WCHAR * 32),
    ]


class _Metrics(ct.Structure):
    _fields_ = [
        ("size", wt.UINT),
        ("border_scroll_caption", ct.c_int * 5),
        ("caption", _LogFont),
        ("small_caption_size", ct.c_int * 2),
        ("small_caption", _LogFont),
        ("menu_size", ct.c_int * 2),
        ("menu", _LogFont),
        ("status", _LogFont),
        ("message", _LogFont),
        ("padded_border", ct.c_int),
    ]


_metrics = bind(
    user, "SystemParametersInfoForDpi", wt.BOOL, wt.UINT, wt.UINT, ct.c_void_p, wt.UINT, wt.UINT
)


class _MonitorInfo(ct.Structure):
    _fields_ = [("size", wt.DWORD), ("monitor", wt.RECT), ("work", wt.RECT), ("flags", wt.DWORD)]


_monitor = bind(user, "MonitorFromWindow", wt.HANDLE, wt.HWND, wt.DWORD)
_monitor_info = bind(user, "GetMonitorInfoW", wt.BOOL, wt.HANDLE, ct.POINTER(_MonitorInfo))
_window_rect = bind(user, "GetWindowRect", wt.BOOL, wt.HWND, ct.POINTER(wt.RECT))
_client_rect = bind(user, "GetClientRect", wt.BOOL, wt.HWND, ct.POINTER(wt.RECT))


def fit_dialog_font(hwnd: int, points: int) -> int:
    """Measure before showing. Preserve the message font up to the available work area."""
    info = _MonitorInfo()
    info.size = ct.sizeof(info)
    window, client = wt.RECT(), wt.RECT()
    if not (
        _monitor_info(_monitor(hwnd, 2), ct.byref(info))
        and _window_rect(hwnd, ct.byref(window))
        and _client_rect(hwnd, ct.byref(client))
    ):
        return points
    border_x = window.right - window.left - client.right
    border_y = window.bottom - window.top - client.bottom
    available = (
        info.work.right - info.work.left - border_x,
        info.work.bottom - info.work.top - border_y,
    )
    return fitting_points(points, (client.right, client.bottom), available)


def system_font() -> tuple[str, int]:
    data = _Metrics()
    data.size = ct.sizeof(data)
    if _metrics(0x29, data.size, ct.byref(data), 0, 96):  # SPI_GETNONCLIENTMETRICS
        return data.message.face, max(1, round(abs(data.message.height) * 72 / 96))
    logging.getLogger(__name__).debug("Windows message font unavailable; using Segoe UI")
    return "Segoe UI", 9


_BrowseProc = ct.WINFUNCTYPE(ct.c_int, wt.HWND, wt.UINT, wt.LPARAM, wt.LPARAM)


class _BrowseInfo(ct.Structure):
    _fields_ = [
        ("owner", wt.HWND),
        ("root", ct.c_void_p),
        ("display", wt.LPWSTR),
        ("title", wt.LPCWSTR),
        ("flags", wt.UINT),
        ("callback", _BrowseProc),
        ("data", wt.LPARAM),
        ("image", ct.c_int),
    ]


_browse = bind(_shell, "SHBrowseForFolderW", ct.c_void_p, ct.POINTER(_BrowseInfo))
_path = bind(_shell, "SHGetPathFromIDListEx", wt.BOOL, ct.c_void_p, wt.LPWSTR, wt.DWORD, wt.DWORD)
_free = bind(_ole, "CoTaskMemFree", None, ct.c_void_p)
_initialize = bind(_ole, "CoInitializeEx", wt.LONG, ct.c_void_p, wt.DWORD)
_uninitialize = bind(_ole, "CoUninitialize", None)
_drive_type = bind(kernel, "GetDriveTypeW", wt.UINT, wt.LPCWSTR)
_select = bind(user, "SendMessageW", wt.LPARAM, wt.HWND, wt.UINT, wt.WPARAM, wt.LPCWSTR)


def choose_folder(owner: int, current: str, popup: Callable[[int | None], None]) -> str | None:
    """Browse existing folders. New paths go through the Controller's private mkdir."""
    drive = ntpath.splitdrive(current)[0]
    local = (
        ntpath.isabs(current)
        and len(drive) == 2
        and drive[1] == ":"
        and _drive_type(drive + "\\") == 3
    )

    @_BrowseProc
    def on_browse(hwnd, message, _arg, _data):
        if message == 1:  # BFFM_INITIALIZED
            popup(hwnd)
            if local:
                _select(hwnd, 0x467, 1, current)  # BFFM_SETSELECTIONW
        return 0

    # Classic picker, no edit box or shell context/new-folder commands. The caller is an STA.
    display = ct.create_unicode_buffer(260)
    info = _BrowseInfo(
        owner,
        None,
        ct.cast(display, wt.LPWSTR),
        "Choose an existing transcripts folder",
        0x001 | 0x200,
        on_browse,
        0,
        0,
    )
    if _initialize(None, 2) < 0:  # COINIT_APARTMENTTHREADED
        return None
    try:
        pidl = _browse(ct.byref(info))
        try:
            buf = ct.create_unicode_buffer(32768)
            return buf.value if pidl and _path(pidl, buf, len(buf), 0) else None
        finally:
            _free(pidl)
    finally:
        popup(None)
        _uninitialize()
