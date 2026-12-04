"""Copy process-loopback packets on the client-owning MTA thread."""

from __future__ import annotations

import ctypes as ct
import logging
import queue
import sys
import time
from dataclasses import dataclass
from typing import Protocol

if sys.platform == "win32":
    from ctypes import HRESULT
    from ctypes.wintypes import BOOL, DWORD, HANDLE, LPCWSTR

    from comtypes import COMMETHOD, GUID, IUnknown  # pyright: ignore[reportMissingImports]
    from pycaw.api.audioclient.depend import WAVEFORMATEX  # pyright: ignore[reportMissingImports]

    class _Capture(IUnknown):
        _iid_ = GUID("{C8ADBD64-E71E-48A0-A4DE-185C395CD317}")
        _methods_ = [
            COMMETHOD(
                [],
                HRESULT,
                "GetBuffer",
                (["out"], ct.POINTER(ct.c_void_p), "data"),
                (["out"], ct.POINTER(ct.c_uint32), "frames"),
                (["out"], ct.POINTER(DWORD), "flags"),
                (["out"], ct.POINTER(ct.c_uint64), "device_position"),
                (["out"], ct.POINTER(ct.c_uint64), "qpc_position"),
            ),
            COMMETHOD([], HRESULT, "ReleaseBuffer", (["in"], ct.c_uint32, "frames")),
            COMMETHOD(
                [], HRESULT, "GetNextPacketSize", (["out"], ct.POINTER(ct.c_uint32), "frames")
            ),
        ]

    _kernel = ct.WinDLL("kernel32", use_last_error=True)
    _new_event = _kernel.CreateEventW
    _new_event.argtypes = [ct.c_void_p, BOOL, BOOL, LPCWSTR]
    _new_event.restype = HANDLE
    _wait = _kernel.WaitForSingleObject
    _wait.argtypes = [HANDLE, DWORD]
    _wait.restype = DWORD
    _close = _kernel.CloseHandle
    _close.argtypes = [HANDLE]
    _close.restype = BOOL


@dataclass(frozen=True, slots=True)
class PcmFormat:
    rate: int
    channels: int
    bits: int = 16

    @property
    def block_align(self):
        return self.channels * self.bits // 8


PRIMARY = PcmFormat(16000, 1)
COMPATIBLE = PcmFormat(44100, 2)
DATA_DISCONTINUITY = 1
SILENT = 2
TIMESTAMP_ERROR = 4
log = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class Packet:
    pcm: bytes | None
    frames: int
    flags: int
    device_position: int
    qpc_100ns: int
    arrived: float
    perf_ns: int


def _drain(capture, fmt, buffer_frames, output, stop):
    while not stop.is_set() and capture.GetNextPacketSize():
        address, frames, flags, position, qpc = capture.GetBuffer()
        if not frames:  # AUDCLNT_S_BUFFER_EMPTY
            break
        try:
            arrived = time.monotonic()
            perf = time.perf_counter_ns()
            if frames > buffer_frames or (not address and not flags & SILENT):
                raise ValueError("Invalid Windows process-loopback buffer")
            pcm = None if flags & SILENT else ct.string_at(address, frames * fmt.block_align)
        finally:
            capture.ReleaseBuffer(frames)
        output.put_nowait(Packet(pcm, frames, flags, position, qpc, arrived, perf))


def _read_stream(client, fmt, stop, output, ready):
    if sys.platform != "win32":
        raise OSError("Requires Windows")
    capture = client.GetService(ct.byref(_Capture._iid_)).QueryInterface(_Capture)
    frames = client.GetBufferSize()
    handle = _new_event(None, False, False, None)
    if not handle:
        raise ct.WinError(ct.get_last_error())
    try:
        client.SetEventHandle(handle)
        if stop.is_set():
            return
        client.Start()
        try:
            ready(fmt)
            while not stop.is_set():
                wait_result = _wait(handle, 50)
                if wait_result == 0:
                    _drain(capture, fmt, frames, output, stop)
                elif wait_result != 258:  # WAIT_TIMEOUT
                    raise ct.WinError(ct.get_last_error())
        finally:
            try:
                client.Stop()
            except Exception as exc:
                log.warning(
                    "Windows process loopback Stop failed (code %s)", getattr(exc, "hresult", None)
                )
    finally:
        _close(handle)


def _initialize(client, fmt):
    if sys.platform != "win32":
        raise OSError("Requires Windows")
    pcm = WAVEFORMATEX()
    pcm.wFormatTag = 1
    pcm.nChannels = fmt.channels
    pcm.nSamplesPerSec = fmt.rate
    pcm.nAvgBytesPerSec = fmt.rate * fmt.block_align
    pcm.nBlockAlign = fmt.block_align
    pcm.wBitsPerSample = fmt.bits
    # LOOPBACK | EVENTCALLBACK | AUTOCONVERTPCM, plus SRC_DEFAULT_QUALITY for 16 kHz.
    flags = 0x80060000
    duration = 0
    if fmt == PRIMARY:
        flags |= 0x08000000
        duration = 1_000_000  # 100 ns units
    client.Initialize(0, flags, duration, 0, ct.byref(pcm), None)


class StopSignal(Protocol):
    def is_set(self) -> bool: ...


def read_packets(pid: int, stop: StopSignal, output: queue.Queue, ready) -> None:
    """Serve one include-tree scope until stopped. Call on a dedicated MTA worker.

    A full bounded output queue ends this generation; never stall the reader or
    silently discard bytes. A stop discards packets the client has not handed off yet.
    The controller's ready callback must only signal/queue.
    """
    from ._win_activation import with_process_client

    for fmt in (PRIMARY, COMPATIBLE):
        if stop.is_set():
            return
        retry = False
        saturated = False

        def run(client, fmt=fmt):
            nonlocal retry, saturated
            try:
                _initialize(client, fmt)
            except Exception as exc:
                code = (getattr(exc, "hresult", None) or 0) & 0xFFFFFFFF
                if fmt != PRIMARY or code != 0x88890008:  # AUDCLNT_E_UNSUPPORTED_FORMAT
                    raise
                retry = True
                return
            try:
                _read_stream(client, fmt, stop, output, ready)
            except queue.Full:
                saturated = True

        with_process_client(pid, run)
        if saturated:
            raise queue.Full("Windows process audio queue saturated")
        if not retry:
            return
