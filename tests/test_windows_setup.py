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

pytestmark = pytest.mark.skipif(sys.platform != "win32", reason="uses real Windows mutexes")


@pytest.fixture
def mutexes(monkeypatch):
    # This private namespace cannot block a running app or installer.
    identity = "test-" + uuid4().hex
    monkeypatch.setattr(windows_setup, "current_user_sid", lambda: identity)
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.OpenMutexW.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.LPCWSTR]
    kernel.OpenMutexW.restype = wintypes.HANDLE
    kernel.CreateMutexW.argtypes = [ctypes.c_void_p, wintypes.BOOL, wintypes.LPCWSTR]
    kernel.CreateMutexW.restype = wintypes.HANDLE
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    return kernel, f"Global\\RecAndCC.{identity}."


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
