"""Lifetime, isolation and scope confirmation for an app-only Windows source.

Stories: US-08.
"""

import queue
import sys
import threading
import time
from contextlib import contextmanager, nullcontext
from types import SimpleNamespace

import numpy as np
import pytest

from recandcc.capture import _win_lease, _win_packets
from recandcc.capture import system_win_app as win
from recandcc.capture._win_packets import PRIMARY, Packet
from recandcc.models import AppTarget


def test_unverified_target_never_starts_or_widens(monkeypatch):
    def missing(*_):
        raise ValueError("ambiguous")

    monkeypatch.setattr(win, "resolve", missing)
    monkeypatch.setattr(
        _win_packets, "read_packets", lambda *_: pytest.fail("capture should stay closed")
    )
    source = win.WinProcessSource(AppTarget(("test",), (20,), ((20, 1.0),)))
    seen = []
    source.start(seen.append)
    assert source.confirmed_scope(2) == "failed"
    source.stop()
    source.stop()
    assert not seen and not source.add_target(source.target)
    with pytest.raises(RuntimeError, match="stopped"):
        source.start(seen.append)


@pytest.mark.parametrize("case", ["open", "birth", "path", "ended", "normal", "exception"])
def test_lease_pins_exact_live_object_and_releases_handle(monkeypatch, case):
    root = SimpleNamespace(pid=31, birth=2.0, path=r"c:\app\test.exe")
    process = SimpleNamespace(
        create_time=lambda: 3.0 if case == "birth" else 2.0,
        exe=lambda: "other" if case == "path" else root.path,
    )
    closed = []
    wait = [0 if case == "ended" else 258]
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setitem(sys.modules, "psutil", SimpleNamespace(Process=lambda _: process))
    monkeypatch.setattr(_win_lease, "_open", lambda *_: 0 if case == "open" else 42, raising=False)
    monkeypatch.setattr(_win_lease, "_wait", lambda *_: wait[0], raising=False)
    monkeypatch.setattr(_win_lease, "_close", closed.append, raising=False)
    if case in {"normal", "exception"}:
        expected = pytest.raises(RuntimeError) if case == "exception" else nullcontext()
        with expected, _win_lease.pin_process(root) as ended:
            assert not ended()
            wait[0] = 0xFFFFFFFF
            assert ended()
            if case == "exception":
                raise RuntimeError("caller failed")
    else:
        with pytest.raises(OSError), _win_lease.pin_process(root):
            pytest.fail("unverified process was accepted")
    assert closed == ([] if case == "open" else [42])


def test_root_exit_during_activation_never_confirms(monkeypatch):
    root = SimpleNamespace(pid=20, path="safe")
    released = []

    @contextmanager
    def expired(_):
        try:
            yield lambda: True
        finally:
            released.append(root)

    monkeypatch.setattr(win, "resolve", lambda *_: root)
    monkeypatch.setattr(win, "pin_process", expired)
    monkeypatch.setattr(
        _win_packets, "read_packets", lambda _pid, _stop, _queue, ready: ready(PRIMARY)
    )
    source = win.WinProcessSource(AppTarget(("test",), (20,)))
    source.start(lambda _: pytest.fail("expired root delivered audio"))
    try:
        assert source.confirmed_scope(2) == "failed"
    finally:
        source.stop()
    assert released == [root]


def test_reacquire_only_the_verified_replacement(monkeypatch):
    target = AppTarget(("test",), (20,), ((20, 1.0),))
    first = SimpleNamespace(pid=20, path="safe")
    second = SimpleNamespace(pid=30, path="safe")
    lost = threading.Event()
    replacement = threading.Event()
    after_restart = threading.Event()
    waves = queue.Queue()
    releases = []

    def resolve(t, path=None):
        if t != target:
            raise ValueError("other tree")
        if path is None:
            return first
        assert path == "safe"
        if replacement.is_set():
            return second
        raise ValueError("no active replacement")

    @contextmanager
    def pin(root):
        try:
            yield lambda: root == first and lost.is_set()
        finally:
            releases.append(root.pid)

    def read(pid, stop, packets, ready):
        assert pid in (20, 30)
        ready(PRIMARY)
        frames = np.full(160, 500, dtype="<i2").tobytes()
        packets.put_nowait(Packet(frames, 160, 4, 0, 0, time.monotonic(), 0))
        if pid == 30:
            after_restart.set()
        while not stop.is_set():
            time.sleep(0.01)

    monkeypatch.setattr(win, "resolve", resolve)
    monkeypatch.setattr(win, "pin_process", pin)
    monkeypatch.setattr(_win_packets, "read_packets", read)
    source = win.WinProcessSource(target)
    source.start(waves.put_nowait)
    try:
        assert source.confirmed_scope(2) == "app"
        assert source.add_target(target)
        assert not source.add_target(AppTarget(("other",), (99,)))
        lost.set()
        assert not after_restart.wait(0.35) and releases == [20]
        replacement.set()
        assert after_restart.wait(3)
    finally:
        source.stop()
    assert releases == [20, 30]
    stats = source.diagnostics()
    assert stats["restarts"] == stats["interruptions"] == 1
    assert stats["invalid_timestamps"] == 2
    samples = sum(block.size for block in waves.queue)
    assert abs(samples - round((source._stopped_at - source.timeline_start) * 16000)) <= 160
