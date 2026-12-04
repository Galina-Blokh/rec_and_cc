"""Windows CLI and setup interlock.

Stories: none.
"""

import argparse
import ctypes
import sys
from ctypes import wintypes
from uuid import uuid4

import pytest

from recandcc import cli, windows_setup
from recandcc.windows_identity import current_user_sid, security_attributes

pytestmark = pytest.mark.skipif(sys.platform != "win32", reason="uses real Windows mutexes")


@pytest.fixture
def mutexes(monkeypatch):
    # This private namespace cannot block a running app or installer.
    identity = "test-" + uuid4().hex
    prefix = "Global\\RecAndCC." + identity + "."
    monkeypatch.setattr(windows_setup, "mutex_prefix", lambda _: prefix)
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.OpenMutexW.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.LPCWSTR]
    kernel.OpenMutexW.restype = wintypes.HANDLE
    kernel.CreateMutexW.argtypes = [ctypes.c_void_p, wintypes.BOOL, wintypes.LPCWSTR]
    kernel.CreateMutexW.restype = wintypes.HANDLE
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    return kernel, prefix


def test_runtime_handle_lives_only_as_long_as_command(mutexes):
    kernel, prefix = mutexes
    with pytest.raises(RuntimeError, match="command failed"), windows_setup.runtime_guard():
        handle = kernel.OpenMutexW(0x00100000, False, prefix + "Runtime")
        assert handle
        kernel.CloseHandle(handle)
        raise RuntimeError("command failed")
    assert not kernel.OpenMutexW(0x00100000, False, prefix + "Runtime")
    assert ctypes.get_last_error() == 2


def test_cli_refuses_command_during_setup(mutexes, monkeypatch, capsys):
    kernel, prefix = mutexes
    setup = kernel.CreateMutexW(None, False, prefix + "Setup")
    assert setup
    parser = argparse.ArgumentParser()
    parser.set_defaults(func=lambda _: pytest.fail("command executed during setup"))
    monkeypatch.setattr(cli, "build_parser", lambda: parser)
    try:
        with pytest.raises(SystemExit) as result:
            cli.main([])
        assert result.value.code == 1
        assert "setup is active" in capsys.readouterr().err
        assert not kernel.OpenMutexW(0x00100000, False, prefix + "Runtime")
        assert ctypes.get_last_error() == 2
    finally:
        kernel.CloseHandle(setup)


def test_shares_running_mutex_with_only_synchronize_access(mutexes):
    kernel, prefix = mutexes
    with security_attributes(f"D:P(A;;0x00100000;;;{current_user_sid()})") as sa:
        handle = kernel.CreateMutexW(sa, False, prefix + "Runtime")
    assert handle
    try:
        with windows_setup.runtime_guard():
            pass
    finally:
        kernel.CloseHandle(handle)


def test_denied_setup_mutex_and_wrong_kind_fail_closed(mutexes):
    kernel, prefix = mutexes
    with security_attributes("D:P(A;;GA;;;SY)") as sa:
        restricted = kernel.CreateMutexW(sa, False, prefix + "Setup")
    assert restricted
    try:
        with pytest.raises(windows_setup.SetupInProgress), windows_setup.runtime_guard():
            pytest.fail("ran despite an inaccessible setup lock")
    finally:
        kernel.CloseHandle(restricted)
    kernel.CreateEventW.argtypes = [ctypes.c_void_p, wintypes.BOOL, wintypes.BOOL, wintypes.LPCWSTR]
    kernel.CreateEventW.restype = wintypes.HANDLE
    event = kernel.CreateEventW(None, False, False, prefix + "Setup")
    assert event
    try:
        with pytest.raises(OSError) as error, windows_setup.runtime_guard():
            pytest.fail("wrong kernel object must block execution")
        assert error.value.winerror == 6
        assert not kernel.OpenMutexW(0x00100000, False, prefix + "Runtime")
    finally:
        kernel.CloseHandle(event)
