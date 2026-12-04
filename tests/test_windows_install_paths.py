"""Installer data retention and non-default installation location checks.

Stories: none.
"""

import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "install_guard", Path(__file__).parents[1] / "scripts/windows/check_install.py"
)
guard = importlib.util.module_from_spec(spec)
spec.loader.exec_module(guard)


def test_empty_or_registered_layout_preserves_neighboring_data(tmp_path):
    programs = tmp_path / "Programs"
    fixed = programs / "RecAndCC" / "App"
    cuda = fixed.parent / "cuda"
    cuda.mkdir(parents=True)
    marker = cuda / "runtime"
    marker.write_bytes(b"keep")
    data = [tmp_path / "RecAndCC", tmp_path / "cache", tmp_path / "meeting notes"]
    guard.validate_layout(fixed, fixed, data, False)
    fixed.mkdir()
    (fixed / "current.txt").write_text("installed")
    with pytest.raises(ValueError, match="unknown installation"):
        guard.validate_layout(fixed, fixed, data, False)
    guard.validate_layout(fixed, fixed, data, True)
    assert marker.read_bytes() == b"keep"


@pytest.mark.parametrize("relation", ["same", "parent", "child"])
def test_refuses_data_overlap_even_for_registered_upgrade(tmp_path, relation):
    target = tmp_path / "Programs" / "RecAndCC" / "App"
    data = {"same": target, "parent": target.parent, "child": target / "notes"}
    with pytest.raises(ValueError, match="overlaps"):
        guard.validate_layout(target, target, [data[relation]], True)


def test_custom_install_location_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="default per-user"):
        guard.validate_layout(tmp_path / "notes", tmp_path / "Programs" / "App", [], False)


def test_reinstall_after_uninstall_left_empty_version_directory(tmp_path):
    version = tmp_path / ("v-" + "a" * 40)
    version.mkdir()
    guard.validate_layout(tmp_path, tmp_path, [], False)
    (version / "foreign").touch()
    with pytest.raises(guard.LayoutError, match="unknown installation"):
        guard.validate_layout(tmp_path, tmp_path, [], False)


@pytest.mark.parametrize(
    "error,code", [(None, 0), (guard.LayoutError("known"), 3), (ValueError("private"), 1)]
)
def test_setup_diagnostics_keep_unexpected_errors_private(
    tmp_path, monkeypatch, capsys, error, code
):
    def simulate(*_):
        if error is not None:
            raise error

    monkeypatch.setattr(guard, "preflight", simulate)
    assert guard.main([str(tmp_path), str(tmp_path)]) == code
    captured = capsys.readouterr()
    assert captured.out == ("known\n" if code == 3 else "")
    assert not captured.err


@pytest.mark.skipif(sys.platform != "win32", reason="NTFS junction and file locking")
def test_preflight_refuses_nested_junction(tmp_path):
    target = tmp_path / "App"
    target.mkdir()
    data = tmp_path / "data"
    data.mkdir()
    subprocess.run(
        ["cmd.exe", "/d", "/c", "mklink", "/J", target / "child", data],
        capture_output=True,
        check=True,
    )
    with pytest.raises(guard.LayoutError, match="link"):
        guard.validate_layout(target, target, [], True)
    linked_parent = target / "child" / "App"
    with pytest.raises(guard.LayoutError, match="link"):
        guard.validate_layout(linked_parent, linked_parent, [], False)


@pytest.mark.skipif(sys.platform != "win32", reason="Windows source tray lock")
def test_preflight_uses_config_and_probes_existing_lock(tmp_path, monkeypatch):
    import msvcrt

    from recandcc import config

    target = tmp_path / "programs" / "App"
    private = tmp_path / "profile"
    private.mkdir()
    toml = private / "config.toml"
    monkeypatch.setattr(config, "CONFIG_PATH", toml)
    monkeypatch.setattr(config, "CONFIG_DIR", private)
    monkeypatch.setattr(config, "DEFAULT_OUTPUT_DIR", tmp_path / "meetings")
    monkeypatch.setenv("USERPROFILE", os.fspath(tmp_path))
    guard.preflight(target, target, False)
    assert not list(private.iterdir())
    toml.write_text('output_dir = "relative"')
    with pytest.raises(guard.LayoutError, match="absolute"):
        guard.preflight(target, target, False)
    toml.write_text('output_dir = "~/programs"')
    with pytest.raises(guard.LayoutError, match="overlaps"):
        guard.preflight(target, target, False)
    toml.write_text("output_dir = false")
    with pytest.raises(guard.LayoutError, match="absolute"):
        guard.preflight(target, target, False)
    toml.unlink()
    with (private / "run.lock").open("w+b") as held:
        msvcrt.locking(held.fileno(), msvcrt.LK_NBLCK, 1)
        with pytest.raises(guard.LayoutError, match="Quit"):
            guard.preflight(target, target, False)
