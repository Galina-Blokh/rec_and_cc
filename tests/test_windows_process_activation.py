"""Process-only activation contract and opt-in, idle-child Windows hardware check.

Stories: US-08.
"""

from __future__ import annotations

import ctypes
import os
import queue
import subprocess
import sys
import threading
from types import SimpleNamespace

import pytest

from recandcc.capture import _win_activation as activation


@pytest.mark.parametrize("pid", [0, -1, True, 2**32, "123"])
def test_reject_invalid_pid_before_windows_calls(pid):
    with pytest.raises(ValueError, match="process ID"):
        activation.with_process_client(pid, None)


@pytest.mark.parametrize("timeout", [None, 0, -1, True, 10**400, float("inf"), float("nan")])
def test_timeout_must_be_bounded(timeout):
    with pytest.raises(ValueError, match="timeout"):
        activation.with_process_client(42, None, timeout)


def test_older_build_skips_native_activation(monkeypatch):
    monkeypatch.setattr(activation.sys, "platform", "win32")
    monkeypatch.setattr(
        activation.sys, "getwindowsversion", lambda: SimpleNamespace(build=19045), raising=False
    )
    with pytest.raises(OSError, match="Windows 11"):
        activation.with_process_client(42, None)


def test_only_one_outstanding_native_request(monkeypatch):
    monkeypatch.setattr(activation, "_pending", None)
    first = activation._new_completion()
    with pytest.raises(activation.ProcessLoopbackError, match="pending"):
        activation._new_completion()
    first.set()  # a late native callback lets a future request try again
    second = activation._new_completion()
    first.set()
    assert not second.is_set()


def test_rejected_request_and_timeout_have_different_gate_lifetimes(monkeypatch):
    monkeypatch.setattr(activation, "_pending", None)

    def reject(*_):
        raise KeyboardInterrupt

    monkeypatch.setattr(activation, "_request", reject)
    with pytest.raises(KeyboardInterrupt):
        activation._use_client(42, None, 0.001)

    events, calls = [], []

    def accept(_, event):
        events.append(event)
        return object(), object()

    monkeypatch.setattr(activation, "_request", accept)
    with pytest.raises(activation.ProcessLoopbackError, match="timeout"):
        activation._use_client(42, calls.append, 0.001)
    with pytest.raises(activation.ProcessLoopbackError, match="pending"):
        activation._use_client(42, calls.append, 0.001)
    assert not calls and len(events) == 1
    events[0].set()
    assert not activation._new_completion().is_set()


@pytest.mark.parametrize(("code", "interface"), [(-5, object()), (0, None)])
def test_bad_activation_result_never_borrows_client(monkeypatch, code, interface):
    monkeypatch.setattr(activation, "_pending", None)

    def accepted(_, done):
        done.set()
        return SimpleNamespace(GetActivateResult=lambda: (code, interface)), object()

    monkeypatch.setattr(activation, "_request", accepted)
    calls = []
    with pytest.raises(activation.ProcessLoopbackError) as error:
        activation._use_client(42, calls.append, 0.1)
    assert error.value.stage == "result" and not calls
    assert error.value.hresult == (code or None)


def test_accepted_request_borrows_client_once(monkeypatch):
    monkeypatch.setattr(activation, "_pending", None)

    def accepted(_, done):
        done.set()
        return object(), object()

    monkeypatch.setattr(activation, "_request", accepted)
    monkeypatch.setattr(activation, "_result", lambda _: "borrowed")
    calls = []
    activation._use_client(42, calls.append, 0.1)
    assert calls == ["borrowed"]


@pytest.mark.parametrize("fail", [False, True])
def test_worker_balances_com_after_use(monkeypatch, fail):
    events = []

    def use(pid, callback, timeout):
        events.append(("use", pid, timeout))
        if fail:
            raise OSError(5, "fake denied")
        callback("borrowed")

    def get_apartment(apt, qualifier):
        ctypes.cast(apt, ctypes.POINTER(ctypes.c_int))[0] = 1

    monkeypatch.setattr(activation.sys, "platform", "win32")
    monkeypatch.setattr(
        activation.sys, "getwindowsversion", lambda: SimpleNamespace(build=22631), raising=False
    )
    monkeypatch.setattr(
        activation,
        "comtypes",
        SimpleNamespace(
            COINIT_MULTITHREADED=0,
            CoInitializeEx=lambda mode: events.append(("init", mode)),
            CoUninitialize=lambda: events.append("uninit"),
        ),
        raising=False,
    )
    monkeypatch.setattr(activation, "_get_apartment", get_apartment, raising=False)
    monkeypatch.setattr(activation, "_use_client", use)
    if fail:
        with pytest.raises(activation.ProcessLoopbackError) as error:
            activation.with_process_client(42, events.append)
        assert error.value.__context__ is None and error.value.stage == "activate"
        assert error.value.hresult == 5
    else:
        activation.with_process_client(42, events.append)
    assert events == [("init", 0), ("use", 42, 2.0), *([] if fail else ["borrowed"]), "uninit"]


@pytest.mark.slow
@pytest.mark.skipif(
    sys.platform != "win32" or os.environ.get("RECANDCC_TEST_PROCESS_AUDIO") != "1",
    reason="set RECANDCC_TEST_PROCESS_AUDIO=1 on Windows 11 to activate an idle child",
)
def test_real_activation_of_owned_idle_child(caplog):
    # Start and stop each client without reading a packet or opening a microphone.
    assert ctypes.sizeof(activation._Params) == 12
    assert ctypes.sizeof(activation._Variant) == (24 if ctypes.sizeof(ctypes.c_void_p) == 8 else 16)

    def worker(pid, result):
        try:
            from recandcc.capture import _win_packets as packets

            stop = threading.Event()
            output = queue.Queue()

            def ready(fmt):
                result.append(fmt in (packets.PRIMARY, packets.COMPATIBLE))
                stop.set()

            packets.read_packets(pid, stop, output, ready)
            assert output.empty()
        except Exception as exc:
            result.append(str(exc))

    with subprocess.Popen([sys._base_executable, "-c", "import time; time.sleep(30)"]) as child:
        try:
            for _ in range(2):
                result = []
                thread = threading.Thread(target=worker, args=(child.pid, result))
                thread.start()
                thread.join(5)
                assert not thread.is_alive()
                assert result == [True]
        finally:
            child.terminate()
    assert "Windows process loopback Stop failed" not in caplog.text
