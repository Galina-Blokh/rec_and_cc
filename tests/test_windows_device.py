"""Windows CPU selection when optional native CUDA libraries are incomplete.

Stories: US-18.
"""

import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest
from test_offline_e2e import net as net

from recandcc import windows_device as win


def test_probe_child_holds_setup_guard_during_native_work(windows, monkeypatch):
    from recandcc import windows_setup

    events = []

    @contextmanager
    def guard():
        events.append("enter")
        try:
            yield
        finally:
            events.append("leave")

    def exercise(*_):
        assert events == ["enter"]
        events.append("inference")
        raise RuntimeError("native work stopped")

    monkeypatch.setattr(windows_setup, "runtime_guard", guard)
    monkeypatch.setattr(win, "_exercise_cuda", exercise)
    with pytest.raises(RuntimeError, match="native work stopped"):
        win._probe_child("model", "int8", None)
    assert events == ["enter", "inference", "leave"]


@pytest.fixture
def windows(monkeypatch):
    monkeypatch.setattr(win, "sys", SimpleNamespace(platform="win32"))
    monkeypatch.setattr(win, "_verified", {})
    return monkeypatch


def test_concurrent_auto_loads_share_one_probe(windows, caplog):
    calls = []
    barrier = threading.Barrier(2)

    def probe(name, compute):
        calls.append((name, compute))
        return "missing runtime"

    windows.setattr(win, "_run_probe", probe)

    def load():
        barrier.wait(timeout=5)
        return win.resolve("auto", "int8", lambda: Path("base"))

    with ThreadPoolExecutor(2) as pool:
        tasks = [pool.submit(load) for _ in range(2)]
        assert [f.result(timeout=5) for f in tasks] == [("cpu", "int8")] * 2
    assert calls == [(Path("base"), "int8")]
    assert caplog.text.count("Windows CUDA check: missing runtime after") == 1
    with pytest.raises(RuntimeError, match="CUDA unavailable"):
        win.resolve("cuda", "int8", lambda: Path("base"))


@pytest.mark.parametrize(
    ("status", "compute", "expected"),
    [
        ("available", "float16", ("cuda", "float16")),
        ("probe failed", "float16", ("cpu", "int8")),
        ("probe timeout", "float32", ("cpu", "float32")),
    ],
)
def test_resolution_preserves_usable_compute(windows, status, compute, expected):
    windows.setattr(win, "_run_probe", lambda *_: status)
    assert win.resolve("auto", compute, lambda: Path("base")) == expected


def test_explicit_cpu_and_other_platforms_do_not_probe(windows):
    windows.setattr(win, "_run_probe", lambda *_: pytest.fail("unexpected probe"))
    assert win.resolve("cpu", "int8", lambda: Path("base")) == ("cpu", "int8")
    windows.setattr(win, "sys", SimpleNamespace(platform="darwin"))
    assert win.resolve("auto", "float32", None) == ("auto", "float32")
    windows.setattr(win, "sys", SimpleNamespace(platform="linux"))
    assert win.resolve("auto", "int8", None) == ("auto", "int8")


@pytest.mark.parametrize(
    ("phases", "alive", "status"),
    [
        (b"ED", False, "available"),  # a successful encode, even if native shutdown crashes
        (b"N", False, "no CUDA device"),
        (b"L", False, "model load inconclusive"),
        (b"", False, "probe unavailable"),
        (b"E", False, "probe failed"),
        (b"", True, "probe timeout"),
    ],
)
def test_probe_worker_is_bounded_and_joined(windows, phases, alive, status):
    events = []

    class Process:
        def __init__(self, **kw):
            assert kw["daemon"]
            assert kw["args"][:2] == ("base", "int8")
            for phase in phases:
                kw["args"][2].send_bytes(bytes([phase]))

        def start(self):
            events.append("start")

        def join(self, timeout=None):
            events.append(("join", timeout))

        def is_alive(self):
            return alive

        def kill(self):
            events.append("kill")

        def close(self):
            events.append("close")

    def context(method):
        assert method == "spawn"
        return SimpleNamespace(Process=Process)

    windows.setattr(win.multiprocessing, "get_context", context)
    assert win._run_probe(Path("base"), "int8") == status
    if alive:
        assert events == ["start", ("join", win._TIMEOUT), "kill", ("join", 1)]
    else:
        assert events == ["start", ("join", win._TIMEOUT), "close"]


def test_inconclusive_model_load_uses_cpu_only_in_auto(windows):
    windows.setattr(win, "_run_probe", lambda *_: "model load inconclusive")
    assert win.resolve("auto", "int8", lambda: Path("model")) == ("cpu", "int8")
    assert win.resolve("cuda", "int8", lambda: Path("model")) == ("cuda", "int8")


@pytest.mark.parametrize("bins", [80, 128])
def test_native_target_uses_model_geometry_and_syncs_without_network(monkeypatch, net, bins):
    calls = []

    def make_model(path, device, device_index, compute_type):
        calls.append((path, device, device_index, compute_type))

        def encode(features, to_cpu):
            calls.append((features.shape, str(features.dtype), to_cpu))

        return SimpleNamespace(n_mels=bins, encode=encode)

    module = SimpleNamespace(
        get_cuda_device_count=lambda: 1,
        models=SimpleNamespace(Whisper=make_model),
        StorageView=SimpleNamespace(from_array=lambda array: array),
    )
    monkeypatch.setitem(sys.modules, "ctranslate2", module)
    phase = SimpleNamespace(send_bytes=lambda data: calls.append(data), close=lambda: None)
    win._probe_child("local-model", "int8", phase)
    assert calls == [
        ("local-model", "cuda", 0, "int8"),
        b"E",
        ((1, bins, 3000), "float32", True),
        b"D",
    ]
    assert net.attempts == []


def test_fresh_probe_import_does_not_load_transcription_or_network_clients():
    source = Path(win.__file__).resolve().parents[1]
    script = """
import sys
sys.path.insert(0, sys.argv[1])
import recandcc.windows_device
heavy = {"faster_whisper", "huggingface_hub", "requests", "soundfile", "onnxruntime"}
unexpected = [name for name in sys.modules if
              (name.startswith("recandcc.") and name != "recandcc.windows_device")
              or name in heavy]
assert not unexpected, unexpected
"""
    subprocess.run([sys.executable, "-I", "-c", script, str(source)], check=True, timeout=30)
