"""Process-tree capture on Windows 11. The native reader only copies and queues packets."""

from __future__ import annotations

import logging
import queue
import sys
import threading
import time
from functools import cache

from ..models import AppTarget
from ._win_lease import includes_process, pin_process
from ._win_target import Unresolved, resolve
from .base import AudioSource, FrameCallback

log = logging.getLogger(__name__)


@cache
def _warn_unsupported() -> None:
    log.warning("Process-scoped audio requires Windows 11 build 22000 or later")


class _StopWhen:
    def __init__(self, stop, ended):
        self.stop = stop
        self.ended = ended

    def is_set(self) -> bool:
        return self.stop.is_set() or self.ended()


class WinProcessSource(AudioSource):
    """Single-use source. A missing or ambiguous replacement remains silent."""

    name = "system"
    scope = "app"
    needs_scope_confirmation = supplies_capture_clock = True

    def __init__(self, target: AppTarget):
        self.target = target
        self._ready = threading.Event()
        self._stop = threading.Event()
        self._ended = threading.Event()
        self._abandon = threading.Event()
        self._packets: queue.Queue = queue.Queue(maxsize=512)
        self._reader: threading.Thread | None = None
        self._converter: threading.Thread | None = None
        self._root = None
        self._scope = "pending"
        self._stopped_at: float | None = None
        self._counts = {
            "restarts": 0,
            "interruptions": 0,
            "discontinuities": 0,
            "reanchors": 0,
            "invalid_timestamps": 0,
            "conversion_failures": 0,
        }

    def start(self, on_frames: FrameCallback) -> None:
        if self._stop.is_set():
            raise RuntimeError("Windows process-loopback source was already stopped")
        if self._reader is not None:
            return
        if sys.platform == "win32" and sys.getwindowsversion().build < 22000:
            _warn_unsupported()
            self._scope = "failed"
            self._ready.set()
            return
        # First import must happen before the new MTA thread; comtypes initializes
        # its importing thread's default apartment.
        from . import _win_activation, _win_packets, _win_timeline  # noqa: F401

        origin = self.timeline_origin if self.timeline_origin is not None else time.monotonic()
        self.timeline_start = origin
        self._converter = threading.Thread(
            target=self._convert,
            args=(origin, on_frames),
            name="process-loopback-converter",
            daemon=True,
        )
        self._reader = threading.Thread(
            target=self._capture, name="process-loopback-reader", daemon=True
        )
        self._converter.start()
        self._reader.start()

    def _capture(self):
        from ._win_packets import read_packets

        path = None
        retry_s = 0.25
        try:
            while not self._stop.is_set():
                try:
                    root = resolve(self.target, path)
                    with pin_process(root) as ended:
                        lifetime = _StopWhen(self._stop, ended)

                        def ready(fmt, lifetime=lifetime, root=root):
                            nonlocal path, retry_s
                            if lifetime.is_set():
                                raise OSError("Process ended before scope confirmation")
                            self._packets.put_nowait(fmt)
                            if path is not None:
                                self._counts["restarts"] += 1
                            path = root.path
                            self._root = root
                            self._scope = "app"
                            self._ready.set()
                            retry_s = 0.25

                        read_packets(root.pid, lifetime, self._packets, ready)
                except Exception as exc:
                    if not self._stop.is_set() and (self._root is not None or path is None):
                        stage = (
                            str(exc)
                            if isinstance(exc, Unresolved)
                            else getattr(exc, "stage", type(exc).__name__)
                        )
                        log.warning(
                            "Windows process loopback interrupted at %s (code %s)",
                            stage,
                            getattr(exc, "hresult", None),
                        )
                if self._root is not None and not self._stop.is_set():
                    self._counts["interruptions"] += 1
                    log.info(
                        "Waiting for a verified active replacement for the Windows process tree"
                    )
                self._root = None
                if path is None:
                    self._scope = "failed"
                    return
                self._stop.wait(retry_s)
                retry_s = min(2.0, retry_s * 2)
        finally:
            self._ended.set()
            self._ready.set()

    def _convert(self, origin, on_frames):
        from ._win_packets import PcmFormat
        from ._win_timeline import PcmTimeline

        timeline = PcmTimeline(origin, on_frames)
        try:
            while not self._abandon.is_set():
                try:
                    item = self._packets.get(timeout=0.1)
                except queue.Empty:
                    if self._ended.is_set():
                        if self._packets.empty():
                            break
                        continue
                    if self._scope == "app":
                        timeline.idle(min(time.monotonic(), self._stopped_at or float("inf")))
                    continue
                if isinstance(item, PcmFormat):
                    timeline.begin(item)
                else:
                    timeline.append(item)
            if self._scope == "app" and self._stopped_at is not None and not self._abandon.is_set():
                timeline.finish(self._stopped_at)
        except Exception as exc:
            # A failed frame callback cannot reliably accept more audio or padding.
            self._counts["conversion_failures"] += 1
            log.error("Windows process audio conversion stopped (%s)", type(exc).__name__)
            self._stop.set()
        finally:
            self._counts.update(
                discontinuities=timeline.discontinuities,
                reanchors=timeline.reanchors,
                invalid_timestamps=timeline.invalid_timestamps,
            )

    def confirmed_scope(self, timeout: float) -> str:
        self._ready.wait(timeout)
        return "failed" if self._counts["conversion_failures"] else self._scope

    def add_target(self, target: AppTarget) -> bool:
        root = self._root
        if root is None or self._stop.is_set():
            return False
        answer = []

        def check():
            try:
                answer.append(includes_process(root, resolve(target)))
            except Exception:
                answer.append(False)

        thread = threading.Thread(target=check, name="process-loopback-scope-check", daemon=True)
        thread.start()
        thread.join(1)
        return bool(answer and answer[0] and self._root == root)

    def diagnostics(self) -> dict[str, int]:
        return dict(self._counts)

    def stop(self) -> None:
        if self._stopped_at is None:
            self._stopped_at = time.monotonic()
        self._stop.set()
        if self._reader and self._reader.ident is not None:
            self._reader.join(3)
            if self._reader.is_alive():
                log.warning("Windows process-loopback worker is still stopping")
                self._abandon.set()
        if self._converter and self._converter.ident is not None:
            self._converter.join(2)
