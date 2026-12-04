"""Windows launcher quoting, environment isolation, exit status and setup interlock.

Stories: none.
"""

import ctypes
import os
import subprocess
import sys
from ctypes import wintypes
from pathlib import Path
from uuid import uuid4

import pytest

pytestmark = pytest.mark.skipif(sys.platform != "win32", reason="Windows .NET Framework")
ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def layout(tmp_path_factory):
    root = tmp_path_factory.mktemp("launchers") / "Программа עם רווח"
    root.mkdir()
    version = "v-" + "a" * 40
    runtime = root / version
    runtime.mkdir()
    csc = Path(os.environ["SYSTEMROOT"]) / "Microsoft.NET/Framework64/v4.0.30319/csc.exe"
    launcher = root / "rcc.exe"
    # Use a private kernel namespace so these tests cannot interrupt the owner's real setup.
    prefix = "Global\\RecAndCC.Test." + uuid4().hex + "."
    original = (ROOT / "scripts/windows/Launcher.cs").read_text(encoding="utf-8")
    production = r'@"Global\RecAndCC." + sid + "."'
    assert original.count(production) == 1
    fixture_source = root / "Launcher.cs"
    fixture_source.write_text(original.replace(production, '@"' + prefix + '"'), encoding="utf-8")
    for target, flags in [
        (launcher, ["/target:exe"]),
        (root / "RecAndCC.exe", ["/target:winexe", "/define:GUI"]),
    ]:
        subprocess.run([csc, "/nologo", *flags, f"/out:{target}", fixture_source], check=True)
    # A fake interpreter reports exactly what the production launcher passed to the child.
    source = root / "Echo.cs"
    source.write_text(
        "using System; using System.Text; class Echo { static int Main(string[] args) {"
        "Console.OutputEncoding = new UTF8Encoding(false);"
        "System.Threading.Mutex handle;"
        f'if (!System.Threading.Mutex.TryOpenExisting(@"{prefix}Runtime", out handle)) return 98;'
        "handle.Dispose();"
        'foreach (string arg in args) Console.WriteLine("arg:" + arg);'
        'foreach (string key in new[]{"TCL_LIBRARY","TK_LIBRARY","TCLLIBPATH"})'
        "if (Environment.GetEnvironmentVariable(key)!=null) return 99; return 37; } }"
    )
    subprocess.run([csc, "/nologo", f"/out:{runtime / 'python.exe'}", source], check=True)
    return root, launcher, version, prefix


def test_arguments_and_exit_code(layout, tmp_path):
    root, launcher, version, _ = layout
    (root / "current.txt").write_text(version, encoding="ascii")
    args = ["search", 'quoted "title"', "", "שם встречи", "path with spaces\\"]
    env = dict(os.environ, TCL_LIBRARY="wrong", TK_LIBRARY="wrong", TCLLIBPATH="wrong")
    result = subprocess.run(
        [launcher, *args], cwd=tmp_path, env=env, capture_output=True, timeout=15
    )
    assert result.returncode == 37
    expected = ["-I", "-B", "-X", "utf8", "-m", "recandcc", *args]
    assert result.stdout.decode("utf-8-sig").splitlines() == [f"arg:{value}" for value in expected]


@pytest.mark.parametrize("pointer", ["..", r"..\another", "v-incomplete", ""])
def test_invalid_version_does_not_launch(layout, pointer):
    root, launcher, _, _ = layout
    (root / "current.txt").write_text(pointer, encoding="ascii")
    result = subprocess.run([launcher, "--help"], capture_output=True, timeout=15)
    assert result.returncode == 1
    assert b"version record is invalid" in result.stderr


def test_setup_blocks_child(layout):
    root, launcher, version, prefix = layout
    (root / "current.txt").write_text(version, encoding="ascii")
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateMutexW.argtypes = [ctypes.c_void_p, wintypes.BOOL, wintypes.LPCWSTR]
    kernel.CreateMutexW.restype = wintypes.HANDLE
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    handle = kernel.CreateMutexW(None, False, prefix + "Setup")
    assert handle
    try:
        result = subprocess.run([launcher], capture_output=True, timeout=15)
    finally:
        kernel.CloseHandle(handle)
    assert result.returncode == 1 and not result.stdout
    assert b"setup is active" in result.stderr


def test_version_junction_is_rejected(layout, tmp_path):
    root, launcher, _, _ = layout
    version = "v-" + "b" * 40
    junction = root / version
    subprocess.run(
        ["cmd.exe", "/d", "/c", "mklink", "/J", junction, tmp_path], capture_output=True, check=True
    )
    (root / "current.txt").write_text(version, encoding="ascii")
    result = subprocess.run([launcher], capture_output=True, timeout=15)
    assert result.returncode == 1 and b"is a link" in result.stderr


def test_build_rejects_wrong_archive_before_staging(tmp_path):
    package = tmp_path / "wrong.nupkg"
    package.write_bytes(b"wrong")
    shell = Path(os.environ["SYSTEMROOT"]) / "System32/WindowsPowerShell/v1.0/powershell.exe"
    result = subprocess.run(
        [
            shell,
            "-NoProfile",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            ROOT / "scripts/windows/build_launchers.ps1",
            "-CompilerPackage",
            package,
            "-Output",
            tmp_path / "out",
        ],
        env=dict(os.environ, PSModulePath=str(shell.parent / "Modules")),
        capture_output=True,
        timeout=30,
    )
    assert result.returncode != 0
    assert b"Expected the Microsoft.Net.Compilers.Toolset" in result.stderr
    assert list(tmp_path.iterdir()) == [package]
