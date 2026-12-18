"""Unicode configuration output through a Windows pipe or file.

Stories: US-18.
"""

import contextlib
import json
import os
import subprocess
import sys

import pytest

from recandcc.cloudsync import warning_text


@pytest.mark.parametrize(
    ("encoding", "existing", "regular"),
    [
        ("cp1252", False, False),
        ("cp1252", True, False),
        ("cp1252", True, True),
        ("utf-8", True, False),
    ],
)
def test_redirected_config_is_losslessly_utf8(tmp_path, encoding, existing, regular):
    if sys.platform != "win32" and encoding == "cp1252":
        pytest.skip("Windows legacy code page regression")
    with pytest.raises(UnicodeEncodeError):
        "Документы".encode("cp1252")
    folder = tmp_path / "настройки"
    config = folder / "config.toml"
    output = tmp_path / "Документы" / "Transcribes"
    log = tmp_path / "логи" / "recandcc.log"
    if existing:
        folder.mkdir()
        data = f"output_dir = {json.dumps(str(output), ensure_ascii=False)}\r\n".encode()
        config.write_bytes(data)
        modified = config.stat().st_mtime_ns
    child = """
import sys
from pathlib import Path
import platformdirs
root = Path(sys.argv[1])
platformdirs.user_config_dir = lambda *a, **k: str(root / "настройки")
platformdirs.user_log_dir = lambda *a, **k: str(root / "логи")
platformdirs.user_documents_dir = lambda *a, **k: str(root / "Документы")
platformdirs.user_data_dir = lambda *a, **k: str(root / "data")
from recandcc import cli, cloudsync, config
paths = (cli.CONFIG_PATH, cli.LOG_FILE, config.DEFAULT_OUTPUT_DIR)
assert all(p.is_relative_to(root) for p in paths)
if sys.platform == "win32":
    assert config.DEFAULT_OUTPUT_DIR == root / "Transcribes"
cloudsync.cloud_sync_provider = lambda _: "OneDrive" if sys.argv[3] == "True" else None
cloudsync.network_volume = lambda _: None
assert not sys.stdout.isatty() and sys.stdout.encoding == sys.argv[2]
sys.exit(cli.main(["config"]))
"""
    destination = tmp_path / "rendered.txt"
    sink = destination.open("wb") if regular else contextlib.nullcontext(subprocess.PIPE)
    with sink as stream:
        result = subprocess.run(
            [sys.executable, "-c", child, str(tmp_path), encoding, str(existing)],
            env={
                **os.environ,
                "USERPROFILE": str(tmp_path),
                "PYTHONIOENCODING": encoding,
                "PYTHONUTF8": "0",
            },
            stdout=stream,
            stderr=subprocess.PIPE,
            timeout=45,
            check=False,
        )
    raw = destination.read_bytes() if regular else result.stdout
    assert result.returncode == 0 and not result.stderr
    if existing:
        assert config.read_bytes() == data and config.stat().st_mtime_ns == modified
    body = config.read_text(encoding="utf-8")
    expected = f"# {config}\n\n{body}\n# logs: {log}\n"
    if existing:
        expected += f"# WARNING: {warning_text(output, 'OneDrive')}\n"
    assert raw == expected.replace("\n", os.linesep).encode("utf-8")


@pytest.mark.skipif(sys.platform != "win32", reason="Windows console and NUL handling")
def test_config_has_no_console_requirement(tmp_path, monkeypatch):
    from recandcc import cli

    with open(os.devnull, "w", encoding="cp1252") as sink:
        monkeypatch.setattr(sys, "stdout", sink)
        assert cli._redirected_config_buffer() is sink.buffer
    monkeypatch.setattr(sys, "stdout", None)
    assert cli._redirected_config_buffer() is None
    assert cli.main(["config"]) == 0


def test_config_prints_header_and_warnings_as_each_probe_finishes(capsys, monkeypatch):
    from recandcc import cli, cloudsync

    def cloud(_path):
        assert "# logs: " in capsys.readouterr().out
        return "OneDrive"

    def network(_path):
        assert "# WARNING: " in capsys.readouterr().out
        return None

    monkeypatch.setattr(cloudsync, "cloud_sync_provider", cloud)
    monkeypatch.setattr(cloudsync, "network_volume", network)
    assert cli.main(["config"]) == 0
