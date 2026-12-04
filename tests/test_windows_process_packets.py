"""Packet ownership and negotiation without a device or real audio.

Stories: US-08.
"""

from __future__ import annotations

import ctypes
import queue
import threading
from types import SimpleNamespace

import pytest

from recandcc.capture import _win_activation as activation
from recandcc.capture import _win_packets as packets


class FakeCapture:
    def __init__(self, buffers):
        self.buffers = list(buffers)
        self.released = []

    def GetNextPacketSize(self):
        return int(bool(self.buffers))

    def GetBuffer(self):
        return self.buffers.pop(0)

    def ReleaseBuffer(self, frames):
        self.released.append(frames)


def test_copy_and_release_silent_and_nonempty_packets():
    data = ctypes.create_string_buffer(b"\x01\x02" * 4)
    capture = FakeCapture(
        [(ctypes.addressof(data), 4, 1, 120, 99), (None, 2, 2 | 4, 124, 0), (None, 0, 0, 0, 0)]
    )
    output = queue.Queue()
    packets._drain(capture, packets.PRIMARY, 4, output, threading.Event())
    ctypes.memset(ctypes.addressof(data), 0, 8)
    first = output.get_nowait()
    assert first.pcm == b"\x01\x02" * 4
    assert (first.frames, first.flags, first.device_position, first.qpc_100ns) == (4, 1, 120, 99)
    assert first.arrived > 0 and first.perf_ns > 0
    assert output.get_nowait().pcm is None
    assert capture.released == [4, 2]


@pytest.mark.parametrize(("address", "frames"), [(None, 1), (1, 5)])
def test_invalid_buffer_is_released(address, frames):
    capture = FakeCapture([(address, frames, 0, 0, 0)])
    with pytest.raises(ValueError, match="Invalid"):
        packets._drain(capture, packets.PRIMARY, 4, queue.Queue(), threading.Event())
    assert capture.released == [frames]


def test_queue_saturation_cannot_hold_native_buffer():
    capture = FakeCapture([(None, 1, 2, 0, 0)])
    output = queue.Queue(maxsize=1)
    output.put_nowait(None)
    with pytest.raises(queue.Full):
        packets._drain(capture, packets.PRIMARY, 4, output, threading.Event())
    assert capture.released == [1]


@pytest.mark.parametrize("code", [None, 0x88890008, 0x80070005])
def test_only_format_failure_retries_with_fresh_client(monkeypatch, code):
    clients, formats, starts = [], [], []

    def activate(pid, callback):
        assert pid == 42
        client = object()
        clients.append(client)
        callback(client)

    def initialize(client, fmt):
        assert client is clients[-1]
        formats.append(fmt)
        if len(formats) == 1 and code is not None:
            exc = RuntimeError()
            exc.hresult = ctypes.c_int32(code).value
            raise exc

    monkeypatch.setattr(activation, "with_process_client", activate)
    monkeypatch.setattr(packets, "_initialize", initialize)
    monkeypatch.setattr(packets, "_read_stream", lambda *args: starts.append(args[1]))
    if code == 0x80070005:
        with pytest.raises(RuntimeError):
            packets.read_packets(42, threading.Event(), queue.Queue(), None)
        assert formats == [packets.PRIMARY] and not starts
    else:
        packets.read_packets(42, threading.Event(), queue.Queue(), None)
        expected = [packets.PRIMARY, packets.COMPATIBLE] if code else [packets.PRIMARY]
        assert formats == expected and starts == expected[-1:]
        assert len(clients) == len(set(clients)) == len(formats)


def test_cleanup_when_ready_raises(monkeypatch):
    monkeypatch.setattr(packets.sys, "platform", "win32")
    lifecycle = []
    client = SimpleNamespace(
        GetService=lambda _: SimpleNamespace(QueryInterface=lambda _: None),
        GetBufferSize=lambda: 480,
        SetEventHandle=lambda _: lifecycle.append("handle"),
        Start=lambda: lifecycle.append("start"),
        Stop=lambda: lifecycle.append("stop"),
    )
    monkeypatch.setattr(packets, "_Capture", SimpleNamespace(_iid_=ctypes.c_int()), raising=False)
    monkeypatch.setattr(packets, "_new_event", lambda *_: 1, raising=False)
    monkeypatch.setattr(packets, "_close", lambda _: lifecycle.append("close"), raising=False)

    def ready(_):
        raise RuntimeError("ready failed")

    with pytest.raises(RuntimeError, match="ready failed"):
        packets._read_stream(client, packets.PRIMARY, threading.Event(), queue.Queue(), ready)
    assert lifecycle == ["handle", "start", "stop", "close"]
