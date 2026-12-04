"""Windows release inventory.

Stories: none.
"""

import hashlib
import importlib.util
import json
import os
import subprocess
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "payload_sbom", Path(__file__).parents[1] / "scripts/windows/payload_sbom.py"
)
sbom = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sbom)


@pytest.fixture
def stage(tmp_path):
    rev = "a" * 40
    runtime = tmp_path / ("v-" + rev)
    site = runtime / "Lib/site-packages"
    dist = site / "recandcc-1.dist-info"
    dist.mkdir(parents=True)
    (dist / "METADATA").write_bytes(b"Name: recandcc\nVersion: 1\nLicense-Expression: MIT\n\n")
    (dist / "RECORD").write_text("recandcc-1.dist-info/LICENSE,,\nrecandcc/core.dll,,\n")
    (dist / "LICENSE").write_bytes(b"fixture notice")
    (site / "recandcc").mkdir()
    (site / "recandcc/core.dll").write_bytes(b"synthetic native component")
    (runtime / "build-inputs.json").write_text(
        json.dumps({"git_commit": rev, "python": "3.12", "packages": {"recandcc": "1"}})
    )
    (tmp_path / "current.txt").write_text(runtime.name)
    for exe in ("RecAndCC.exe", "rcc.exe"):
        (tmp_path / exe).touch()
    return tmp_path, runtime, dist


def test_inventory_records_payload_paths_digests_and_wheel_ownership(stage):
    folder, runtime, dist = stage
    bom = sbom.inventory(folder)
    components = {c["name"]: c for c in bom["components"]}
    package = components["recandcc"]
    assert package["licenses"] == [{"expression": "MIT"}]
    notice = (dist / "LICENSE").relative_to(folder).as_posix()
    assert package["properties"] == [{"name": "recandcc:notice", "value": notice}]
    binary = components[f"{runtime.name}/Lib/site-packages/recandcc/core.dll"]
    assert binary["properties"] == [{"name": "recandcc:wheel", "value": "pkg:pypi/recandcc@1"}]
    assert (
        binary["hashes"][0]["content"] == hashlib.sha256(b"synthetic native component").hexdigest()
    )
    assert folder.name not in json.dumps(bom)
    assert "rcc.exe" in components and "RecAndCC.exe" in components
    assert bom == sbom.inventory(folder)


def test_missing_notice_is_visible_and_wrong_revision_refuses_output(stage):
    folder, _, dist = stage
    (dist / "LICENSE").unlink()
    package = next(c for c in sbom.inventory(folder)["components"] if c["name"] == "recandcc")
    assert package["properties"][0]["name"] == "recandcc:notice-review"
    (folder / "current.txt").write_text("../private")
    with pytest.raises(ValueError, match="version"):
        sbom.inventory(folder)


def test_includes_third_party_notice_and_excludes_license_parser_code(stage):
    folder, runtime, dist = stage
    site = dist.parent
    extra = site / "recandcc" / "ThirdPartyNotices.txt"
    extra.write_text("fixture third-party notice")
    parser = site / "recandcc" / "licenses" / "parser.py"
    parser.parent.mkdir()
    parser.touch()
    with (dist / "RECORD").open("a") as record:
        record.write("recandcc/ThirdPartyNotices.txt,,\nrecandcc/licenses/parser.py,,\n")
    entries = {c["name"]: c for c in sbom.inventory(folder)["components"]}
    assert extra.relative_to(folder).as_posix() in entries
    assert extra.relative_to(folder).as_posix() in [
        p["value"] for p in entries["recandcc"]["properties"]
    ]
    assert parser.relative_to(folder).as_posix() not in entries
    inputs = runtime / "build-inputs.json"
    build = json.loads(inputs.read_text())
    build["git_commit"] = "b" * 40
    inputs.write_text(json.dumps(build))
    with pytest.raises(ValueError, match="revision"):
        sbom.inventory(folder)


def test_refuses_outside_tree_before_reading_metadata(stage, tmp_path_factory):
    folder, runtime, _ = stage
    outside = tmp_path_factory.mktemp("outside")
    link = runtime / "foreign"
    if os.name == "nt":
        subprocess.run(
            ["cmd.exe", "/d", "/c", "mklink", "/J", link, outside], check=True, capture_output=True
        )
    else:
        link.symlink_to(outside, target_is_directory=True)
    (runtime / "build-inputs.json").write_text("{", encoding="utf-8")
    with pytest.raises(ValueError, match="junction"):
        sbom.inventory(folder)


@pytest.mark.parametrize(
    "case,message", [("unexpected", "clean stage"), ("packages", "Wheel metadata")]
)
def test_refuses_unknown_file_or_package_set(stage, case, message):
    folder, runtime, _ = stage
    if case == "unexpected":
        (folder / "unexpected.txt").touch()
    else:
        path = runtime / "build-inputs.json"
        inputs = json.loads(path.read_text())
        inputs["packages"]["uninstalled"] = "1"
        path.write_text(json.dumps(inputs))
    with pytest.raises(ValueError, match=message):
        sbom.inventory(folder)


@pytest.mark.parametrize(
    "name,expected",
    [
        ("x.dist-info/licenses/AUTHORS.rst", True),
        ("v-" + "b" * 40 + "/licenses/tcl.txt", True),
        ("COPYING.LESSER", True),
        ("third_party_licenses.txt", True),
        ("pkg/licenses/parser.py", False),
        ("pkg/licenses/__init__.pyc", False),
        ("pkg/core.dll", False),
    ],
)
def test_notice_file_rules(name, expected):
    assert sbom.is_notice(Path(name)) is expected
