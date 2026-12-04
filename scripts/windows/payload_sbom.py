"""Inventory an unsigned, staged Windows build without importing any of its packages."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import sys
from email.parser import BytesHeaderParser
from pathlib import Path, PurePosixPath
from urllib.parse import quote


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check_link(path: Path) -> None:
    if path.is_symlink() or path.is_junction():
        raise ValueError("Build inventory cannot follow links or junctions.")


def walk_error(error: OSError) -> None:
    raise error


def inventory(stage: Path) -> dict:
    check_link(stage)
    pointer = stage / "current.txt"
    check_link(pointer)
    version_dir = pointer.read_text(encoding="utf-8-sig").strip()
    if not re.fullmatch("v-[a-f0-9]{40}", version_dir):
        raise ValueError("Invalid version directory in current.txt.")
    runtime = stage / version_dir
    launchers = [stage / "RecAndCC.exe", stage / "rcc.exe"]
    if set(stage.iterdir()) != {pointer, runtime, *launchers}:
        raise ValueError("Use a clean stage containing only the launchers, pointer and runtime.")
    for path in [runtime, *launchers]:
        check_link(path)
    # Check the whole stage before reading manifests, including their parent directories.
    files = set(launchers)
    for directory, subdirs, names in os.walk(runtime, onerror=walk_error):
        for name in [*subdirs, *names]:
            check_link(Path(directory, name))
        files.update(Path(directory, name) for name in names)

    inputs = json.loads((runtime / "build-inputs.json").read_text(encoding="utf-8"))
    if inputs["git_commit"] != version_dir[2:]:
        raise ValueError("The source revision differs from the active version.")
    site = runtime / "Lib" / "site-packages"
    components = []
    expected = {}
    owners: dict[Path, set[str]] = {}
    for dist in sorted(site.glob("*.dist-info")):
        with (dist / "METADATA").open("rb") as stream:
            metadata = BytesHeaderParser().parse(stream)
        name, version = metadata["Name"], metadata["Version"]
        if not name or not version or name in expected:
            raise ValueError("Missing or duplicate package identity.")
        expected[name] = version
        normalized = re.sub(r"[-_.]+", "-", name.lower())
        purl = f"pkg:pypi/{quote(normalized, safe='-')}@{quote(version, safe='.')}"
        component = {"type": "library", "name": name, "version": version, "purl": purl}
        expression = metadata["License-Expression"]
        if expression:
            component["licenses"] = [{"expression": expression}]
        license_files = []
        with (dist / "RECORD").open(encoding="utf-8", newline="") as stream:
            for record, *_ in csv.reader(stream):
                path = site.joinpath(*PurePosixPath(record).parts)
                if path not in files:
                    continue  # Removed generated launchers and other excluded wheel files.
                owners.setdefault(path, set()).add(purl)
                if is_notice(path.relative_to(site)):
                    license_files.append(path.relative_to(stage).as_posix())
        component["properties"] = [
            {"name": "recandcc:notice", "value": file} for file in sorted(set(license_files))
        ] or [{"name": "recandcc:notice-review", "value": "no notice file in wheel RECORD"}]
        components.append(component)
    if expected != inputs["packages"] or "recandcc" not in {n.lower() for n in expected}:
        raise ValueError("Wheel metadata differs from the build inventory.")
    components.append({"type": "platform", "name": "CPython", "version": inputs["python"]})
    for path in sorted(files, key=lambda file: file.relative_to(stage).as_posix()):
        relative = path.relative_to(stage)
        native = path.suffix.lower() in {".exe", ".dll", ".pyd"}
        if native or is_notice(relative) or path.name == "build-inputs.json":
            component = {
                "type": "file",
                "name": relative.as_posix(),
                "hashes": [{"alg": "SHA-256", "content": sha256(path)}],
            }
            if path in owners:
                component["properties"] = [
                    {"name": "recandcc:wheel", "value": owner} for owner in sorted(owners[path])
                ]
            components.append(component)
    return {
        "bomFormat": "CycloneDX",
        "specVersion": "1.6",
        "version": 1,
        "metadata": {
            "component": {
                "type": "application",
                "name": "RecAndCC Windows",
                "version": inputs["git_commit"],
            },
            "lifecycles": [{"phase": "post-build"}],
        },
        "components": components,
    }


def is_notice(path: Path) -> bool:
    names = ("license", "licence", "copying", "copyright", "notice")
    if path.suffix.lower() in {".py", ".pyc", ".pyd", ".dll", ".exe"}:
        return False
    parts = [part.lower() for part in path.parts]
    stem = re.sub(r"[^a-z0-9]", "", path.stem.lower())
    if stem.startswith(names) or (
        stem.startswith(("thirdparty", "3rdparty")) and any(word in stem for word in names)
    ):
        return True
    return (len(parts) > 2 and parts[0].startswith("v-") and parts[1] == "licenses") or any(
        previous.endswith(".dist-info") and current == "licenses"
        for previous, current in zip(parts, parts[1:], strict=False)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", type=Path)
    args = parser.parse_args()
    sys.stdout.write(json.dumps(inventory(args.stage), indent=2, sort_keys=True) + "\n")
