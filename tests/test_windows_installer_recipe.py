"""Compile the Windows installer against controlled staging layouts.

Stories: none.
"""

import hashlib
import os
import shutil
import subprocess
from pathlib import Path

import pytest

ISCC = os.environ.get("RCC_TEST_ISCC")
RECIPE = Path(__file__).parents[1] / "scripts/windows/recandcc.iss"


def test_runtime_and_setup_use_the_launchers_mutex_names():
    launcher = RECIPE.with_name("Launcher.cs").read_text(encoding="utf-8")
    setup = RECIPE.read_text(encoding="utf-8")
    assert 'prefix = @"Global\\RecAndCC." + sid + "."' in launcher
    for role in ("Setup", "Runtime"):
        assert f'prefix + "{role}"' in launcher
        assert f"'Global\\RecAndCC.' + UserSid('') + '.{role}'" in setup


def test_setup_requires_fresh_opt_in_to_register_login():
    assert "UsePreviousTasks=no" in RECIPE.read_text(encoding="utf-8").splitlines()


@pytest.mark.skipif(not ISCC, reason="set RCC_TEST_ISCC to the verified Inno 7 compiler")
@pytest.mark.parametrize(
    "case",
    [
        "valid",
        "bad-character",
        "uppercase",
        "wrong-pointer",
        "python.exe",
        "pythonw.exe",
        "build-inputs.json",
    ],
)
def test_recipe_requires_consistent_stage(tmp_path, case):
    revision, stage = make_stage(tmp_path, case)
    proc, outputs = compile_setup(stage, revision, tmp_path / "out", RECIPE)
    assert (proc.returncode == 0) == (case == "valid"), proc.stdout + proc.stderr
    assert len(outputs) == int(case == "valid")


def make_stage(tmp_path, case):
    revision = {"bad-character": "z", "uppercase": "A"}.get(case, "a") * 40
    version = "v-" + revision
    stage = tmp_path / "stage"
    runtime = stage / version
    runtime.mkdir(parents=True)
    for name in ["rcc.exe", "RecAndCC.exe"]:
        (stage / name).write_bytes(b"fixture")
    for name in ("python.exe", "pythonw.exe", "build-inputs.json"):
        if case != name:
            (runtime / name).write_bytes(b"fixture")
    (stage / "current.txt").write_text("different" if case == "wrong-pointer" else version)
    return revision, stage


def compile_setup(stage, revision, output, recipe):
    output.mkdir()
    proc = subprocess.run(
        [
            ISCC,
            "/Q",
            f"/DStage={stage}",
            f"/DRevision={revision}",
            "/DProductVersion=0.0.1",
            f"/O{output}",
            recipe,
        ],
        capture_output=True,
        timeout=60,
    )
    return proc, list(output.glob("*.exe"))


def test_all_installer_inputs_omit_source_timestamps():
    files = RECIPE.read_text(encoding="utf-8").split("[Files]")[1].split("[Icons]")[0]
    entries = [
        s.strip() for s in files.splitlines() if s.strip() and not s.lstrip().startswith(";")
    ]
    assert len(entries) == 5
    for entry in entries:
        assert entry.startswith('Source: "')
        source = entry.split('"')[1]
        flags = set(entry.split("Flags:")[1].split())
        expected = {
            "notimestamp",
            "dontcopy" if source.endswith("check_install.py") else "ignoreversion",
        }
        if source.endswith("*"):
            expected.add("recursesubdirs")
        assert flags == expected, source


@pytest.mark.skipif(not ISCC, reason="set RCC_TEST_ISCC to the verified Inno 7 compiler")
def test_setup_digest_ignores_last_write_times(tmp_path):
    revision, stage = make_stage(tmp_path, "valid")
    nested = stage / f"v-{revision}" / "Lib" / "fixture.py"
    nested.parent.mkdir()
    nested.write_bytes(b"pass")
    recipe = Path(shutil.copy2(RECIPE, tmp_path))
    helper = Path(shutil.copy2(RECIPE.with_name("check_install.py"), tmp_path))
    inputs = [helper, recipe, *(f for f in stage.rglob("*") if f.is_file())]

    def compile_digest(name):
        proc, outputs = compile_setup(stage, revision, tmp_path / name, recipe)
        assert proc.returncode == 0, proc.stdout + proc.stderr
        (exe,) = outputs
        return hashlib.sha256(exe.read_bytes()).digest()

    before = {f: hashlib.sha256(f.read_bytes()).digest() for f in inputs}
    baseline = compile_digest("baseline")
    for path in inputs:
        if path == recipe:
            continue
        stat = path.stat()
        shifted = stat.st_mtime_ns - 2 * 86400 * 10**9
        os.utime(path, ns=(stat.st_atime_ns, shifted))
        assert path.stat().st_mtime_ns == shifted
    assert {f: hashlib.sha256(f.read_bytes()).digest() for f in inputs} == before
    assert compile_digest("shifted") == baseline
