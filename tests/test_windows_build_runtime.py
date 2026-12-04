"""Build inputs and exclusions for the standalone Windows runtime.

Stories: none.
"""

import hashlib
import importlib.util
import io
import os
import shutil
import subprocess
import tarfile
from pathlib import Path

import pytest

_spec = importlib.util.spec_from_file_location(
    "windows_build_runtime", Path(__file__).parents[1] / "scripts/windows/build_runtime.py"
)
runtime = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(runtime)


def test_cached_archive_is_verified_without_network(tmp_path, monkeypatch):
    data = b"pinned fixture"
    monkeypatch.setattr(runtime, "INPUTS", {"x": ("unused", hashlib.sha256(data).hexdigest())})
    cached = tmp_path / "x"
    cached.write_bytes(data)
    assert runtime.fetch("x", tmp_path) == cached
    cached.write_bytes(b"changed")
    with pytest.raises(ValueError, match="SHA-256"):
        runtime.fetch("x", tmp_path)


def test_archive_excludes_tools_and_rejects_links(tmp_path):
    archive = tmp_path / "test.tar"
    with tarfile.open(archive, "w") as bundle:
        for name in ("python/Lib/os.py", "python/Scripts/pip.exe", "python/Lib/test/ignore.py"):
            bundle.addfile(tarfile.TarInfo(name), io.BytesIO())
    root = runtime.unpack_python(archive, tmp_path / "stage")
    assert (root / "Lib/os.py").is_file()
    assert not (root / "Scripts").exists()
    assert not (root / "Lib/test").exists()
    with tarfile.open(archive, "a") as bundle:
        link = tarfile.TarInfo("python/link")
        link.type, link.linkname = tarfile.SYMTYPE, "Lib/os.py"
        bundle.addfile(link)
    with pytest.raises(ValueError, match="archive layout"):
        runtime.unpack_python(archive, tmp_path / "invalid")


def test_only_expected_voice_activity_asset_and_runtime_files_survive(tmp_path, monkeypatch):
    site = tmp_path / "wheels"
    output = tmp_path / "runtime"
    vad = b"fixture"
    monkeypatch.setattr(runtime, "VAD_SHA256", hashlib.sha256(vad).hexdigest())
    paths = {
        runtime.VAD: vad,
        "fpdf/fpdf.py": b"replaceable",
        "bin/rcc.exe": b"private build path",
        "onnxruntime/datasets/example.onnx": b"unused",
        "test.dist-info/direct_url.json": b"private build path",
    }
    for name, data in paths.items():
        path = site / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    runtime.copy_packages(site, output)
    assert {p.relative_to(output).as_posix() for p in output.rglob("*") if p.is_file()} == {
        runtime.VAD,
        "fpdf/fpdf.py",
    }
    (site / runtime.VAD).write_bytes(b"replaced")
    with pytest.raises(ValueError, match="Unexpected"):
        runtime.copy_packages(site, output)


@pytest.mark.parametrize("asset", ["whisper.bin", "speech.wav", "extra.onnx", "model.gguf"])
def test_reject_unexpected_audio_or_models(tmp_path, asset):
    site = tmp_path / "wheels"
    site.mkdir()
    (site / asset).write_bytes(b"dummy")
    with pytest.raises(ValueError, match="Unexpected model or audio"):
        runtime.copy_packages(site, tmp_path / "result")


def test_project_archive_uses_committed_bytes_under_both_autocrlf_settings(tmp_path, monkeypatch):
    for name in list(os.environ):
        if name.upper().startswith("GIT_"):
            monkeypatch.delenv(name)
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_ATTR_NOSYSTEM", "1")
    repo = tmp_path / "repo"
    repo.mkdir()
    git = shutil.which("git")
    assert git

    def run(*args):
        return subprocess.check_output([git, *args], cwd=repo)

    run("init", "--quiet", "--template=")
    attrs = tmp_path / "attributes"
    attrs.write_bytes(b"")
    run("config", "core.attributesFile", str(attrs))
    run("config", "core.autocrlf", "false")
    inputs = {
        "app.py": b"x = 1\n",
        "uv.lock": b"version = 1\n",
        "NOTICE": b"license\n",
        "asset.bin": b"\x00\r\n\xff",
    }
    for name, contents in inputs.items():
        (repo / name).write_bytes(contents)
    (repo / "unrelated").write_bytes(b"outside the archive")
    run("add", "--", *inputs, "unrelated")
    run(
        "-c",
        "user.name=QA",
        "-c",
        "user.email=qa@example.invalid",
        "-c",
        "commit.gpgSign=false",
        "commit",
        "--quiet",
        "-m",
        "fixture",
    )
    monkeypatch.setattr(runtime, "PROJECT_INPUTS", tuple(inputs))
    blobs = {name: run("cat-file", "blob", f"HEAD:{name}") for name in inputs}

    archive = tmp_path / "project.tar"
    run("-c", "core.autocrlf=true", "archive", "-o", str(archive), "HEAD", "--", *inputs)
    with tarfile.open(archive) as bundle:
        assert bundle.extractfile("app.py").read() == b"x = 1\r\n"

    for setting in ("true", "false"):
        run("config", "core.autocrlf", setting)
        runtime.archive_project(git, repo, "HEAD", archive)
        with tarfile.open(archive) as bundle:
            assert {name: bundle.extractfile(name).read() for name in bundle.getnames()} == blobs
        assert run("config", "core.autocrlf").strip().decode() == setting
