"""Windows process-loopback activation. Import on the controller before creating the MTA reader.

Call with_process_client on a fresh dedicated worker thread. Its callback borrows the
client only for the duration of that call. No endpoint or microphone fallback occurs here.
"""

from __future__ import annotations

import ctypes as ct
import logging
import math
import sys
import threading
from contextlib import suppress
from typing import Any

if sys.platform == "win32":
    from _ctypes import CopyComPointer  # pyright: ignore[reportAttributeAccessIssue]
    from ctypes import HRESULT
    from ctypes.wintypes import DWORD, LPCWSTR, WORD

    import comtypes  # pyright: ignore[reportMissingImports]
    from comtypes import COMMETHOD, GUID, COMObject, IUnknown  # pyright: ignore[reportMissingImports]
    from pycaw.api.audioclient import IAudioClient  # pyright: ignore[reportMissingImports]

    class _Operation(IUnknown):
        _iid_ = GUID("{72A22D78-CDE4-431D-B8CC-843A71199B6D}")
        _methods_ = [
            COMMETHOD(
                [],
                HRESULT,
                "GetActivateResult",
                (["out"], ct.POINTER(ct.c_long), "result"),
                (["out"], ct.POINTER(ct.POINTER(IUnknown)), "interface"),
            )
        ]

    class _Handler(IUnknown):
        _iid_ = GUID("{41D949AB-9862-444A-80F6-C261334DA5EB}")
        _methods_ = [
            COMMETHOD(
                [], HRESULT, "ActivateCompleted", (["in"], ct.POINTER(_Operation), "operation")
            )
        ]

    class _Marshal(IUnknown):
        _iid_ = GUID("{00000003-0000-0000-C000-000000000046}")
        _methods_ = []

    class _Agile(IUnknown):
        _iid_ = GUID("{94EA2B94-E9CC-49E0-C0FF-EE64CA8F5B90}")
        _methods_ = []

    class _Params(ct.Structure):
        _fields_ = [("type", DWORD), ("pid", DWORD), ("mode", DWORD)]

    class _Blob(ct.Structure):
        _fields_ = [("size", DWORD), ("data", ct.c_void_p)]

    class _Variant(ct.Structure):
        _fields_ = [("vt", WORD), ("reserved", WORD * 3), ("blob", _Blob)]

    class _Completion(COMObject):
        _com_interfaces_ = [_Handler, _Agile]

        def __init__(self, pid, done):
            self.done = done
            self.params = _Params(1, pid, 0)  # PROCESS_LOOPBACK, INCLUDE_TARGET_PROCESS_TREE
            self.variant = _Variant(
                vt=65, blob=_Blob(ct.sizeof(self.params), ct.addressof(self.params))
            )
            self.marshaler = ct.POINTER(IUnknown)()

        def IUnknown_QueryInterface(self, this, iid, result):
            if iid[0] == _Marshal._iid_ and self.marshaler:
                marshaler = self.marshaler.QueryInterface(_Marshal)  # pyright: ignore[reportAttributeAccessIssue]
                return CopyComPointer(marshaler, result)
            return super().IUnknown_QueryInterface(this, iid, result)

        def _final_release_(self):
            self.marshaler = ct.POINTER(IUnknown)()

        def ActivateCompleted(self, operation):
            # Windows owns this callback and may call it after the initiating worker timed out.
            # It never borrows or returns the activated client on the callback apartment.
            with suppress(Exception):
                self.done.set()

    _ole = ct.OleDLL("ole32")
    _marshal = _ole.CoCreateFreeThreadedMarshaler
    _marshal.argtypes = [ct.POINTER(IUnknown), ct.POINTER(ct.POINTER(IUnknown))]
    _activate = ct.OleDLL("mmdevapi").ActivateAudioInterfaceAsync
    _activate.argtypes = [
        LPCWSTR,
        ct.POINTER(GUID),
        ct.POINTER(_Variant),
        ct.POINTER(_Handler),
        ct.POINTER(ct.POINTER(_Operation)),
    ]
    _get_apartment = _ole.CoGetApartmentType
    _get_apartment.argtypes = [ct.POINTER(ct.c_int), ct.POINTER(ct.c_int)]

log = logging.getLogger(__name__)
_pending_lock = threading.Lock()
_pending: threading.Event | None = None


class ProcessLoopbackError(OSError):
    """A reportable stage and native error code, without apartment-owned objects."""

    def __init__(self, stage: str, hresult: int | None = None):
        self.stage, self.hresult = stage, hresult
        detail = f" (0x{hresult & 0xFFFFFFFF:08X})" if hresult is not None else ""
        super().__init__(f"Windows process-loopback {stage}{detail}")


def _code(exc):
    return (
        getattr(exc, "hresult", None)
        or getattr(exc, "winerror", None)
        or getattr(exc, "errno", None)
    )


def _new_completion() -> threading.Event:
    global _pending
    with _pending_lock:
        if _pending is not None and not _pending.is_set():
            raise ProcessLoopbackError("pending")
        _pending = threading.Event()
        return _pending


def _request(pid, done) -> tuple[Any, Any]:
    if sys.platform != "win32":
        raise OSError("Requires Windows")
    handler = _Completion(pid, done)
    completion = handler.QueryInterface(_Handler)
    _marshal(completion.QueryInterface(IUnknown), ct.byref(handler.marshaler))
    operation = ct.POINTER(_Operation)()
    _activate(
        r"VAD\Process_Loopback",
        ct.byref(IAudioClient._iid_),
        ct.byref(handler.variant),
        completion,
        ct.byref(operation),
    )
    return operation, completion


def _result(operation):
    result, interface = operation.GetActivateResult()
    if result < 0 or not interface:
        raise ProcessLoopbackError("result", result if result < 0 else None)
    if sys.platform != "win32":
        raise OSError("Requires Windows")
    return interface.QueryInterface(IAudioClient)


def _use_client(pid, use, timeout):
    done = _new_completion()
    try:
        operation, _completion = _request(pid, done)
    except BaseException:
        done.set()
        raise
    if not done.wait(timeout):
        log.warning("Windows process-loopback activation is still pending")
        raise ProcessLoopbackError("timeout")
    try:
        client = _result(operation)
    except Exception as exc:
        raise ProcessLoopbackError("result", _code(exc)) from None
    try:
        use(client)
    except Exception as exc:
        raise ProcessLoopbackError("use", _code(exc)) from None


def with_process_client(pid: int, use, timeout: float = 2.0) -> None:
    """Activate only the supplied process tree on the calling MTA worker.

    The controller must verify the target's identity before and after activation.
    Rooting a capture at a shell or launcher could include unrelated programs.
    The callback must not retain or return any COM interface or native exception.
    Callers serialize activation requests. A late callback must complete before a retry.
    """
    if type(pid) is not int or not 0 < pid <= 0xFFFFFFFF:
        raise ValueError("Expected a nonzero Windows process ID")
    if (
        type(timeout) not in (int, float)
        or not math.isfinite(timeout)
        or not 0 < timeout <= threading.TIMEOUT_MAX
    ):
        raise ValueError("Expected a finite positive activation timeout")
    if sys.platform != "win32" or sys.getwindowsversion().build < 22000:
        raise OSError("Process-loopback capture requires Windows 11 or later")
    comtypes.CoInitializeEx(comtypes.COINIT_MULTITHREADED)
    try:
        apartment, qualifier = ct.c_int(), ct.c_int()
        _get_apartment(ct.byref(apartment), ct.byref(qualifier))
        if apartment.value != 1:  # APTTYPE_MTA
            raise RuntimeError("Process-loopback reader is outside the MTA")
        try:
            _use_client(pid, use, timeout)
        except Exception as exc:
            # Drop the traceback's native pointers here, before CoUninitialize. The
            # caller may report this error to another apartment after the worker exits.
            failure = ProcessLoopbackError(getattr(exc, "stage", "activate"), _code(exc))
        else:
            return
        raise failure
    finally:
        comtypes.CoUninitialize()
