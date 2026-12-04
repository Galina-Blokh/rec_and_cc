"""Compile the Windows installer against controlled staging layouts.

Stories: none.
"""

import os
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
    output = tmp_path / "out"
    output.mkdir()
    proc = subprocess.run(
        [
            ISCC,
            "/Q",
            f"/DStage={stage}",
            f"/DRevision={revision}",
            "/DProductVersion=0.0.1",
            f"/O{output}",
            RECIPE,
        ],
        capture_output=True,
        timeout=60,
    )
    assert (proc.returncode == 0) == (case == "valid"), proc.stdout + proc.stderr
    assert len(list(output.glob("*.exe"))) == int(case == "valid")
