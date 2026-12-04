"""Choose the CTranslate2 device before Windows begins serving speech regions."""

from __future__ import annotations

import logging
import multiprocessing
import sys
import threading
import time
from collections.abc import Callable
from contextlib import nullcontext
from multiprocessing.connection import Connection
from pathlib import Path

log = logging.getLogger("recandcc.transcribe")
_TIMEOUT = 30.0
_lock = threading.Lock()
_verified: dict[str, str] = {}


def _probe_child(path: str, compute: str, phase: Connection) -> None:
    """Exercise the same native loader as the parent, without receiving any session data."""
    if sys.platform == "win32":
        from .windows_setup import runtime_guard

        guard = runtime_guard()
    else:
        guard = nullcontext()
    with guard:
        _exercise_cuda(path, compute, phase)


def _exercise_cuda(path: str, compute: str, phase: Connection) -> None:
    import ctranslate2
    import numpy as np

    try:
        if not ctranslate2.get_cuda_device_count():
            phase.send_bytes(b"N")  # no CUDA device
            return
        try:
            model = ctranslate2.models.Whisper(
                path, device="cuda", device_index=0, compute_type=compute
            )
        except (RuntimeError, ValueError):
            # Let the real loader report a corrupt snapshot or unsupported model/compute type.
            phase.send_bytes(b"L")  # model load rejected
            return
        features = np.zeros((1, model.n_mels, 3000), dtype=np.float32)
        # A native crash during loading is inconclusive. Signal the start of real inference.
        phase.send_bytes(b"E")
        model.encode(ctranslate2.StorageView.from_array(features), to_cpu=True)
        phase.send_bytes(b"D")  # completed before native teardown
    except (RuntimeError, OSError, ValueError):
        return
    finally:
        phase.close()


def _run_probe(path: Path, compute: str) -> str:
    reader, writer = multiprocessing.Pipe(duplex=False)
    child = multiprocessing.get_context("spawn").Process(
        target=_probe_child,
        args=(str(path), compute, writer),
        name="recandcc-cuda-check",
        daemon=True,
    )
    try:
        child.start()
        writer.close()
        child.join(_TIMEOUT)
        if child.is_alive():
            child.kill()
            child.join(1)
            return "probe timeout"
        last = b""
        try:
            while reader.poll():
                last = reader.recv_bytes()
        except (EOFError, OSError):
            pass  # Windows can report a broken pipe after the child exits.
        return {
            b"N": "no CUDA device",
            b"L": "model load inconclusive",
            b"E": "probe failed",
            b"D": "available",
        }.get(last, "probe unavailable")
    finally:
        reader.close()
        writer.close()
        if not child.is_alive():
            child.close()


def resolve(device: str, compute: str, local_snapshot: Callable[[], Path]) -> tuple[str, str]:
    if sys.platform != "win32" or device not in ("auto", "cuda"):
        return device, compute
    with _lock:
        if compute not in _verified:
            path = local_snapshot()  # cache/tokenizer errors must remain model errors
            started = time.monotonic()
            try:
                status = _run_probe(path, compute)
            except OSError:
                status = "could not start probe"
            _verified[compute] = status
            if status != "available":
                log.log(
                    logging.INFO if status == "no CUDA device" else logging.WARNING,
                    "Windows CUDA check: %s after %.1fs (requested device: %s).",
                    status,
                    time.monotonic() - started,
                    device,
                )
        status = _verified[compute]
    if status == "available" or (
        device == "cuda"
        and status
        in (
            "probe timeout",
            "probe unavailable",
            "could not start probe",
            "model load inconclusive",
        )
    ):
        return "cuda", compute
    if device == "cuda":
        raise RuntimeError(
            f"Windows CUDA unavailable ({status}); check CUDA 12/cuDNN 9 and model files, "
            "or use CPU"
        )
    return "cpu", compute if compute in (
        "float32",
        "int8",
        "int8_float32",
        "auto",
        "default",
    ) else "int8"
