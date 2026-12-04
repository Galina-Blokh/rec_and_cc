"""Windows Settings. The dialog manager owns keyboard navigation and all controls."""

from __future__ import annotations

import ctypes as ct
import logging
import sys
import threading
from ctypes import wintypes as wt

from .settings_form import (
    LANGUAGES,
    MODES,
    TOGGLES,
    Control,
    MissingSelection,
    dialog_template,
    model_choices,
    saved_values,
)

if sys.platform != "win32":
    raise ImportError("Windows settings require Win32")

from .settings_win_shell import bind, choose_folder, fit_dialog_font, kernel, system_font, user

log = logging.getLogger(__name__)
_DialogProc = ct.WINFUNCTYPE(wt.LPARAM, wt.HWND, wt.UINT, wt.WPARAM, wt.LPARAM)
_dialog = bind(
    user,
    "DialogBoxIndirectParamW",
    wt.LPARAM,
    wt.HINSTANCE,
    ct.c_void_p,
    wt.HWND,
    _DialogProc,
    wt.LPARAM,
)
_instance = bind(kernel, "GetModuleHandleW", wt.HMODULE, wt.LPCWSTR)
_end = bind(user, "EndDialog", wt.BOOL, wt.HWND, wt.LPARAM)
_post = bind(user, "PostMessageW", wt.BOOL, wt.HWND, wt.UINT, wt.WPARAM, wt.LPARAM)
_item = bind(user, "GetDlgItem", wt.HWND, wt.HWND, ct.c_int)
_send = bind(
    user, "SendDlgItemMessageW", wt.LPARAM, wt.HWND, ct.c_int, wt.UINT, wt.WPARAM, wt.LPARAM
)
_set_text = bind(user, "SetDlgItemTextW", wt.BOOL, wt.HWND, ct.c_int, wt.LPCWSTR)
_length = bind(user, "GetWindowTextLengthW", ct.c_int, wt.HWND)
_text = bind(user, "GetDlgItemTextW", wt.UINT, wt.HWND, ct.c_int, wt.LPWSTR, ct.c_int)
_check = bind(user, "CheckDlgButton", wt.BOOL, wt.HWND, ct.c_int, wt.UINT)
_checked = bind(user, "IsDlgButtonChecked", wt.UINT, wt.HWND, ct.c_int)
_enable = bind(user, "EnableWindow", wt.BOOL, wt.HWND, wt.BOOL)
_last_popup = bind(user, "GetLastActivePopup", wt.HWND, wt.HWND)
_get_window = bind(user, "GetWindow", wt.HWND, wt.HWND, wt.UINT)
_foreground = bind(user, "SetForegroundWindow", wt.BOOL, wt.HWND)
_iconic = bind(user, "IsIconic", wt.BOOL, wt.HWND)
_show = bind(user, "ShowWindow", wt.BOOL, wt.HWND, ct.c_int)
_flash = bind(user, "FlashWindow", wt.BOOL, wt.HWND, wt.BOOL)
_message = bind(user, "MessageBoxW", ct.c_int, wt.HWND, wt.LPCWSTR, wt.LPCWSTR, wt.UINT)
_timer = bind(user, "SetTimer", wt.WPARAM, wt.HWND, wt.WPARAM, wt.UINT, ct.c_void_p)
_dpi = bind(user, "SetThreadDpiAwarenessContext", wt.HANDLE, wt.HANDLE)
_CONTROL = 0x8000 + 161  # private message; wParam identifies this dialog's lifetime
_RAISE, _CANCEL = 1, 2
_REFIT = 3  # private modal result before any controls are shown


def _folder(hwnd: int) -> str:
    buf = ct.create_unicode_buffer(_length(_item(hwnd, Control.FOLDER)) + 1)
    _text(hwnd, Control.FOLDER, buf, len(buf))
    return buf.value


def _choices(hwnd: int, control: Control, labels: list[str], selected: int) -> None:
    for label in labels:
        text = ct.c_wchar_p(label)
        _send(hwnd, control, 0x143, 0, ct.cast(text, ct.c_void_p).value)  # CB_ADDSTRING
    _send(hwnd, control, 0x14E, selected, 0)  # CB_SETCURSEL


class SettingsDialog:
    def __init__(self, shown: dict):
        self.shown = shown
        self.models = model_choices(shown)
        self._lock = threading.Lock()
        self._hwnd: int | None = None
        self._nested: int | None = None
        self._cancelled = False
        self._result: dict | None = None
        self._presented = False
        self._failed = False
        self._callback = _DialogProc(self._handle)

    def raise_window(self) -> None:
        with self._lock:
            if self._hwnd is not None:
                _post(self._hwnd, _CONTROL, id(self), _RAISE)

    def cancel(self) -> None:
        with self._lock:
            self._cancelled = True
            if self._hwnd is not None:
                _post(self._hwnd, _CONTROL, id(self), _CANCEL)

    def show(self, timeout: float) -> dict | None:
        self._timeout_ms = max(1, round(timeout * 1000))
        previous = _dpi(-4)  # PER_MONITOR_AWARE_V2, only on this worker
        try:
            face, self._points = system_font()
            status = _REFIT
            while status == _REFIT:
                template = ct.create_string_buffer(dialog_template(self.shown, face, self._points))
                # No cross-thread owner: the dialog cannot disable or stall the tray/captions.
                status = _dialog(_instance(None), template, None, self._callback, 0)
            if status == -1 or not self._presented or self._failed:
                raise OSError("Windows could not complete the settings dialog")
            return self._result
        finally:
            if previous:
                _dpi(previous)
            with self._lock:
                self._hwnd = None

    def _handle(self, hwnd, message, wparam, lparam):
        # ctypes cannot propagate an exception through a native callback.
        try:
            return self._dispatch(hwnd, message, wparam, lparam)
        except Exception as error:
            log.warning("Windows settings failed: %s", type(error).__name__)
            self._failed = True
            self._result = None
            _end(hwnd, Control.CANCEL)
            return 1

    def _dispatch(self, hwnd, message, wparam, lparam) -> int:
        if message == 0x110:  # WM_INITDIALOG
            with self._lock:
                self._hwnd = hwnd
                cancelled = self._cancelled
            if cancelled:
                self._presented = True
                _end(hwnd, Control.CANCEL)
                return 1
            fitted = fit_dialog_font(hwnd, self._points)
            if fitted < self._points:
                self._points = fitted
                _end(hwnd, _REFIT)
                return 1
            modes = [key for key, _ in MODES]
            _choices(
                hwnd, Control.MODE, [name for _, name in MODES], modes.index(self.shown["mode"])
            )
            model = self.shown["model"]
            _choices(
                hwnd,
                Control.MODEL,
                self.models,
                self.models.index(model) if model in self.models else -1,
            )
            for control, key in TOGGLES.items():
                _check(hwnd, control, bool(self.shown[key]))
            for control, code in LANGUAGES.items():
                _check(hwnd, control, code in self.shown["languages"])
            _enable(_item(hwnd, Control.SAVE), bool(_folder(hwnd).strip()))
            if not _timer(hwnd, 1, self._timeout_ms, None):
                raise OSError("Windows settings timer unavailable")
            self._presented = True
            _foreground(hwnd)
            return 1
        if message == _CONTROL and wparam == id(self) and lparam == _RAISE:
            if _iconic(hwnd):
                _show(hwnd, 9)  # SW_RESTORE
            target = self._active_popup(hwnd)
            if not _foreground(target):
                _flash(target, True)  # Windows may reserve focus for another foreground app.
            return 1
        if (
            message == 0x10
            or (message == 0x113 and wparam == 1)
            or (message == _CONTROL and wparam == id(self) and lparam == _CANCEL)
        ):
            self._cancelled = True
            popup = self._active_popup(hwnd)
            if popup != hwnd:
                _post(popup, 0x10, 0, 0)
            if self._nested and self._nested != popup:
                _post(self._nested, 0x10, 0, 0)
            _end(hwnd, Control.CANCEL)
            return 1
        if message == 0x111:  # WM_COMMAND
            return self._command(hwnd, wparam & 0xFFFF, wparam >> 16)
        if message == 0x82:  # WM_NCDESTROY
            with self._lock:
                self._hwnd = None
        return 0

    def _command(self, hwnd, control, notification):
        if control == Control.FOLDER and notification == 0x300:  # EN_CHANGE
            _enable(_item(hwnd, Control.SAVE), bool(_folder(hwnd).strip()))
        elif control == Control.CANCEL:
            _end(hwnd, control)
        elif control == Control.BROWSE:
            path = choose_folder(hwnd, _folder(hwnd), self._set_popup)
            if path is not None and not self._cancelled:
                _set_text(hwnd, Control.FOLDER, path)
        elif control == Control.SAVE:
            checked = {key for key in (*TOGGLES, *LANGUAGES) if _checked(hwnd, key) == 1}
            try:
                self._result = saved_values(
                    self.shown,
                    _send(hwnd, Control.MODE, 0x147, 0, 0),  # CB_GETCURSEL
                    _send(hwnd, Control.MODEL, 0x147, 0, 0),
                    _folder(hwnd),
                    checked,
                )
            except ValueError as error:
                field, message = Control.FOLDER, "Enter an absolute transcripts folder path."
                if isinstance(error, MissingSelection):
                    field, message = error.control, str(error)
                _message(hwnd, message, "RecAndCC Settings", 0x30)
                _post(hwnd, 0x28, _item(hwnd, field), 1)  # WM_NEXTDLGCTL
                return 1
            _end(hwnd, control)
        else:
            return 0
        return 1

    def _set_popup(self, hwnd: int | None) -> None:
        self._nested = hwnd
        if hwnd and self._cancelled:  # Quit arrived while the shell was creating the picker.
            _post(hwnd, 0x10, 0, 0)

    def _active_popup(self, hwnd: int) -> int:
        owner = self._nested or hwnd
        enabled = _get_window(owner, 6)  # GW_ENABLEDPOPUP finds an owned picker notice
        if enabled and enabled != owner:
            return enabled
        # GetLastActivePopup requires the unowned top-level dialog.
        popup = _last_popup(hwnd)
        return popup if popup and popup != hwnd else owner
