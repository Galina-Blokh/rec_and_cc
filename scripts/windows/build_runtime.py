"""Build the Windows x64 runtime from a Git commit, verified CPython and locked wheels."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
import zipfile
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PROJECT_INPUTS = (
    "src/recandcc",
    "pyproject.toml",
    "uv.lock",
    "README.md",
    "LICENSE",
    "NOTICE",
    "LICENSES",
)
INPUTS = {
    "python.tar.gz": (
        "https://github.com/astral-sh/python-build-standalone/releases/download/20261201/"
        "cpython-3.12.16%2B20261201-x86_64-pc-windows-msvc-install_only_stripped.tar.gz",
        "952f83b16f7e8023bac5e1c48dba9e4c1b9a14d63341eb5433c05869093acb97",
    ),
    "vc143.vsix": (
        "https://download.visualstudio.microsoft.com/download/pr/"
        "45d3b8dd-bced-4b37-9974-142f748d710c/"
        "4aaf54db0bfc9435f7c3660e1a00237a4b556042bfeea64bde44c2e0194e6ee5/"
        "Microsoft.VC.14.44.17.14.CRT.Redist.X64.base.vsix",
        "4aaf54db0bfc9435f7c3660e1a00237a4b556042bfeea64bde44c2e0194e6ee5",
    ),
    "uv.whl": (
        "https://files.pythonhosted.org/packages/59/e9/"
        "646732e4df8bf1bae092fc6ec6ba7342e761765e21be7abc9407d55d7212/"
        "uv-0.13.13-py3-none-win_amd64.whl",
        "1ea07f3b99c765389a9373b132d221da89fe592571a10c561a7f0571c5a2292f",
    ),
}
VAD = "faster_whisper/assets/silero_vad_v6.onnx"
VAD_SHA256 = "4cbf549b8326f60f80f2536d9eefeb450a9abe83365a098031c89719f1be17d2"
PYTHON_PATH = "DLLs\nLib\nLib/site-packages\nimport site\n"
CRT = {
    "concrt140.dll",
    "msvcp140.dll",
    "msvcp140_1.dll",
    "msvcp140_2.dll",
    "msvcp140_atomic_wait.dll",
    "msvcp140_codecvt_ids.dll",
    "vccorlib140.dll",
    "vcruntime140.dll",
    "vcruntime140_1.dll",
    "vcruntime140_threads.dll",
}


def digest(path: Path) -> str:
    with path.open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


def fetch(name: str, cache: Path) -> Path:
    url, expected = INPUTS[name]
    target = cache / name
    if target.exists():
        if digest(target) != expected:
            raise ValueError(f"Wrong SHA-256 for cached {name}")
        return target
    with tempfile.NamedTemporaryFile(dir=cache, delete=False) as out:
        pending = Path(out.name)
    try:
        # Build-time only, fixed HTTPS URLs and SHA-256 pins above.
        with urllib.request.urlopen(url, timeout=90) as response, pending.open("wb") as out:  # noqa: S310
            shutil.copyfileobj(response, out)
        if digest(pending) != expected:
            raise ValueError(f"Wrong SHA-256 for {name}")
        pending.replace(target)
        return target
    finally:
        pending.unlink(missing_ok=True)


def unpack_python(archive: Path, work: Path) -> Path:
    with tarfile.open(archive) as bundle:
        for item in bundle:
            parts = Path(item.name).parts
            if not parts or parts[0] != "python" or not (item.isfile() or item.isdir()):
                raise ValueError("Unexpected CPython archive layout")
            if parts[1:2] in (("Scripts",), ("libs",), ("include",)):
                continue
            if parts[1:3] in (("Lib", "site-packages"), ("Lib", "ensurepip")):
                continue
            if any(p in {"test", "tests", "__pycache__"} for p in parts[1:]):
                continue
            bundle.extract(item, work, filter="data")
    return work / "python"


def copy_packages(site: Path, target: Path) -> None:
    for source in site.rglob("*"):
        rel = source.relative_to(site)
        if not source.is_file() or "__pycache__" in rel.parts or rel.parts[0] in {"Scripts", "bin"}:
            continue
        if source.name in {"direct_url.json", "uv_cache.json"} or source.suffix == ".pyc":
            continue
        if rel.parts[:2] == ("onnxruntime", "datasets") and source.suffix == ".onnx":
            continue  # upstream examples, unused by RecAndCC
        if source.suffix.lower() in {
            ".onnx",
            ".gguf",
            ".safetensors",
            ".bin",
            ".wav",
            ".flac",
        } and (rel.as_posix() != VAD or digest(source) != VAD_SHA256):
            raise ValueError(f"Unexpected model or audio asset: {rel}")
        dest = target / rel
        dest.parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(source, dest)
    if not (target / VAD).is_file():
        raise ValueError("Missing packaged Silero voice-activity detector")


def archive_project(git: str, root: Path, revision: str, archive: Path) -> None:
    # Archive the committed inputs independently of the builder's core.autocrlf setting.
    command = [git, "-c", "core.autocrlf=false", "archive", "--format=tar"]
    subprocess.run(  # noqa: S603
        [*command, "-o", archive, revision, "--", *PROJECT_INPUTS],
        cwd=root,
        check=True,
    )


def build(output: Path, cache: Path) -> None:
    if sys.platform != "win32" or os.environ.get("PROCESSOR_ARCHITECTURE", "").upper() != "AMD64":
        raise SystemExit("Run this build on x64 Windows.")
    output = output.resolve()
    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    cache.mkdir(exist_ok=True, parents=True)
    output.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        work = Path(temp)
        runtime = unpack_python(fetch("python.tar.gz", cache), work)
        uv = work / "uv.exe"
        with zipfile.ZipFile(fetch("uv.whl", cache)) as wheel:
            uv.write_bytes(wheel.read("uv-0.13.13.data/scripts/uv.exe"))
        with zipfile.ZipFile(fetch("vc143.vsix", cache)) as redist:
            base = "Contents/VC/Redist/MSVC/14.44.35112/x64/Microsoft.VC143.CRT/"
            files = {
                name.removeprefix(base)
                for name in redist.namelist()
                if name.startswith(base) and name.endswith(".dll")
            }
            if files != CRT:
                raise ValueError("The Microsoft CRT archive has an unexpected file set")
            for name in sorted(files):
                (runtime / name).write_bytes(redist.read(base + name))
        src = work / "source"
        src.mkdir()
        archive = work / "project.tar"
        # Only files committed in the application's directories can enter the build.
        git = shutil.which("git")
        if not git:
            raise RuntimeError("Git is required on the build machine")
        rev = subprocess.check_output([git, "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()  # noqa: S603
        if subprocess.check_output(  # noqa: S603
            [git, "status", "--porcelain", "--", *PROJECT_INPUTS], cwd=ROOT
        ):
            raise ValueError("Commit the application and its packaging inputs before building")
        archive_project(git, ROOT, rev, archive)
        with tarfile.open(archive) as project:
            project.extractall(src, filter="data")
        env = {
            k: v
            for k, v in os.environ.items()
            if not k.upper().startswith(("UV_", "PIP_", "PYTHON", "TCL_", "TK_"))
        }
        env.update(UV_CACHE_DIR=str(cache / "uv"), UV_PYTHON_DOWNLOADS="never")
        python = runtime / "python.exe"

        def run(*args: str | Path) -> None:
            subprocess.run([uv, "--no-config", *args], cwd=src, env=env, check=True)  # noqa: S603

        requirements = work / "requirements.txt"
        run("export", "--locked", "--no-dev", "--no-emit-project", "--quiet", "-o", requirements)
        wheels = work / "wheels"
        run("build", "--offline", "--wheel", "--python", python, "--out-dir", wheels)
        site = work / "site"
        opts = ("--python", python, "--target", site, "--no-deps", "--link-mode", "copy")
        run(
            "pip",
            "install",
            *opts,
            "--only-binary",
            ":all:",
            "--require-hashes",
            "-r",
            requirements,
        )
        (own_wheel,) = wheels.glob("recandcc-*.whl")
        run("pip", "install", *opts, "--offline", own_wheel)
        target = runtime / "Lib/site-packages"
        copy_packages(site, target)
        (runtime / "python312._pth").write_text(PYTHON_PATH, encoding="ascii")
        smoke = (
            "import _tkinter, av, ctranslate2, fpdf, onnxruntime, pyaudiowpatch, "
            "pycaw.utils, recandcc.detect.win, sounddevice, soundfile"
        )
        subprocess.run(  # noqa: S603
            [python, "-I", "-B", "-X", "utf8", "-c", smoke], cwd=work, env=env, check=True
        )
        subprocess.run(  # noqa: S603
            [
                python,
                "-I",
                "-B",
                "-m",
                "compileall",
                "-q",
                "--invalidation-mode",
                "checked-hash",
                "-s",
                runtime,
                "-p",
                "RecAndCC",
                runtime / "Lib",
            ],
            cwd=work,
            env=env,
            check=True,
        )
        shutil.copytree(src / "LICENSES", runtime / "licenses")
        for name in ("LICENSE", "NOTICE"):
            shutil.copy2(src / name, runtime / "licenses" / name)
        packages = {d.metadata["Name"]: d.version for d in metadata.distributions(path=[str(site)])}
        inventory = {
            "git_commit": rev,
            "application_wheel_sha256": digest(own_wheel),
            "python": "3.12.16+20261201",
            "archives": {k: v[1] for k, v in INPUTS.items()},
            "uv_lock_sha256": digest(src / "uv.lock"),
            "packages": packages,
        }
        (runtime / "build-inputs.json").write_text(
            json.dumps(inventory, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        runtime.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--cache", required=True, type=Path)
    args = parser.parse_args()
    build(args.output, args.cache.resolve())
