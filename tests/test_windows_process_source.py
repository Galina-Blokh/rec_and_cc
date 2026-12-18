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


@pytest.fixture(autouse=True)
def supported_fake_build(monkeypatch):
    if sys.platform == "win32" and sys.getwindowsversion().build < 22000:
        monkeypatch.setattr(sys, "getwindowsversion", lambda: SimpleNamespace(build=22000))


def test_unsupported_build_reports_failed_scope_and_logs_once(monkeypatch, caplog):
    monkeypatch.setattr(win.sys, "platform", "win32")
    monkeypatch.setattr(
        win.sys, "getwindowsversion", lambda: SimpleNamespace(build=19045), raising=False
    )
    win._warn_unsupported.cache_clear()
    try:
        for _ in range(2):
            src = win.WinProcessSource(AppTarget(("test",), (20,)))
            src.start(lambda _: pytest.fail("unsupported source should never read audio"))
            assert src.confirmed_scope(0) == "failed"
            src.stop()
        assert caplog.text.count("requires Windows 11 build 22000") == 1
    finally:
        win._warn_unsupported.cache_clear()


def test_stalled_reader_has_bounded_joins_and_cancels_conversion():
    source = win.WinProcessSource(AppTarget(("test",), (20,)))
    waits = []
    source._reader = SimpleNamespace(ident=1, join=waits.append, is_alive=lambda: True)
    source._converter = SimpleNamespace(ident=2, join=waits.append)
    source.stop()
    assert waits == [3, 2] and source._abandon.is_set() and source._stop.is_set()


@pytest.mark.parametrize(
    ("pid", "birth", "ended", "included"),
    [(7, 1.0, False, True), (7, 2.0, False, False), (8, 1.0, False, False), (7, 1.0, True, False)],
)
def test_different_image_can_join_only_as_a_verified_live_descendant(
    monkeypatch, pid, birth, ended, included
):
    root = SimpleNamespace(pid=7, birth=1.0)
    child = SimpleNamespace(pid=15)
    ancestor = SimpleNamespace(pid=pid, create_time=lambda: birth)
    process = SimpleNamespace(parents=lambda: [ancestor])
    monkeypatch.setitem(sys.modules, "psutil", SimpleNamespace(Process=lambda _: process))
    monkeypatch.setattr(_win_lease, "pin_process", lambda _: nullcontext(lambda: ended))
    assert _win_lease.includes_process(root, child) == included


def test_reader_finishing_after_an_empty_wait_preserves_its_last_packet():
    source = win.WinProcessSource(AppTarget(("test",), (20,)))
    source._scope = "app"
    origin = time.monotonic()
    source._stopped_at = origin + 0.01

    class FinalPacket(queue.Queue):
        def get(self, *args, **kwargs):
            if not source._ended.is_set():
                self.put_nowait(PRIMARY)
                self.put_nowait(
                    Packet(
                        np.full(160, 16384, dtype="<i2").tobytes(), 160, 4, 0, 0, origin + 0.01, 0
                    )
                )
                source._ended.set()
                raise queue.Empty
            return super().get(*args, **kwargs)

    source._packets = FinalPacket()
    blocks = []
    source._convert(origin, blocks.append)
    assert len(blocks) == 1 and np.all(blocks[0] == 0.5)


def test_converter_failure_is_counted_without_widening_scope():
    def failed_sink(_):
        raise OSError("test callback unavailable")

    source = win.WinProcessSource(AppTarget(("test",), (20,)))
    source._scope = "app"
    origin = time.monotonic()
    source._packets.put_nowait(PRIMARY)
    source._packets.put_nowait(Packet(None, 160, 6, 0, 0, origin + 0.01, 0))
    source._convert(origin, failed_sink)
    assert source._stop.is_set() and source.confirmed_scope(0) == "failed"
    assert source.diagnostics()["conversion_failures"] == 1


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
        exe=lambda: "other" if case == "path" else root.path.upper(),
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
    delivered = []
    source.start(delivered.append)
    try:
        assert source.confirmed_scope(2) == "failed"
    finally:
        source.stop()
    assert released == [root] and not delivered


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
    assert stats["reanchors"] == 0
    samples = sum(block.size for block in waves.queue)
    assert abs(samples - round((source._stopped_at - source.timeline_start) * 16000)) <= 160
