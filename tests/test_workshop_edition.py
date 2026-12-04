"""The dated edition combines current data with the immutable historical report.

Stories: none.
"""

import json
import re
import sys
from pathlib import Path

import pytest
from test_report import _report_data

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts/report"
sys.path.insert(0, str(SCRIPTS))
import edition  # noqa: E402
from edition_plots import whisper_timing  # noqa: E402


def test_checked_in_page_matches_the_dated_narrative_and_whisper_plot():
    page = (edition.ROOT / "docs/reports/workshop.html").read_text(encoding="utf-8")
    ledger = re.search(r'Commit ledger <a href="[^"]+/commit/([a-f0-9]{40})"', page)
    assert ledger is not None and edition.retrospective(ledger[1]) in page
    chart = whisper_timing()
    assert chart in page and "16.27" not in chart and "16.3×" not in chart
    assert 'width="451.0"' in chart and ">10</text>" in chart


def inputs():
    data = _report_data()
    data["repo"] = edition.REPO
    data["sources"]["github_calls"] = 8
    data["prs"][0]["opened"] = "2026-07-15T11:00:00+01:00"
    for field, path in (("prs", "pull"), ("issues", "issues")):
        for item in data[field]:
            item["url"] = f"{edition.GITHUB}/{path}/{item['number']}"
    for run in data["ci"]["list"]:
        run["url"] = f"{edition.GITHUB}/actions/runs/{run['id']}"
    raw = json.dumps(data).encode()
    release = {
        "record_sha256": edition.digest(raw),
        "captured_at": data["generated_at"],
        "github_calls": 8,
        "ledger_sha": "1" * 40,
        "remote_before": "1" * 40,
        "remote_after": "1" * 40,
    }
    return raw, json.dumps(release).encode()


def test_edition_cli_keeps_history_and_renders_current_utc_data(tmp_path):
    data, release = inputs()
    record_file, release_file = tmp_path / "raw.json", tmp_path / "release.json"
    record_file.write_bytes(data)
    release_file.write_bytes(release)
    args = ["--data", str(record_file), "--release", str(release_file), "--out-dir", str(tmp_path)]
    edition.main(args)
    page = (tmp_path / "report.html").read_bytes()
    fragment = (tmp_path / "artifact.html").read_bytes()
    manifest = json.loads((tmp_path / "manifest.json").read_bytes())
    assert manifest["report.html"] == edition.digest(page)
    assert manifest["release"] == edition.digest(release)
    assert manifest["artifact.html"] == edition.digest(fragment)
    assert b"\r" not in page and fragment == edition.render.fragment(page.decode()).encode()
    edition.main(args)
    assert (tmp_path / "report.html").read_bytes() == page
    historical = edition.ARCHIVE.read_bytes()
    figure = rb'<figure class="chart".*?</figure>'
    assert re.findall(figure, page, re.S) == re.findall(figure, historical, re.S)
    past, current = edition.sections(historical.decode()), edition.sections(page.decode())
    assert past["ai"].split("</h2>", 1)[1] in current["ai"]
    for target in re.findall(rb'href="#([^"]+)"', page):
        assert page.count(b'id="' + target + b'"') == 1
    order = (
        "edition-cover",
        'id="tldr"',
        'id="retrospective"',
        'id="project-plots"',
        'id="plot-findings"',
        "Previous report",
        "$1,524",
    )
    positions = [page.index(x.encode(), page.index(b"<body>")) for x in order]
    assert positions == sorted(positions)
    assert "2026-07-15 10:00" in current["allprs"]
    assert "all 3 pull requests" in current["allprs"]
    assert "all 2 issues" in current["allissues"]
    assert "CI and review runs (2)" in current["allci"]
    assert all("26 October 2026, 14:00:00 UTC" in current[key] for key in edition.APPENDICES)
    assert "issues/5#issuecomment-7409521836" in current["tldr"]
    title = "RecAndCC Project Retrospective"
    assert f"<title>{title}</title>" in page.decode()
    assert f'<div class="brand">{title}</div>' in page.decode()
    assert f"<h1>{title}</h1>" in page.decode()
    for phrase in ("152", "29 min", "328 lines"):
        assert phrase in past["tldr"] and phrase in current["tldr"].split("Project evidence")[0]
    assert "0003-two-tracks-me-others-echo-dedupe.md" in current["tldr"]
    overview = current["tldr"].split("<h2>Project evidence</h2>")[0]
    for phrase in (
        "0.4 and 0.5 s",
        "+0.303 s",
        "0.25 s QA criterion",
        "two streams before file writing",
    ):
        assert phrase in overview
    assert "signing out" in overview and "real remote caller" in overview
    assert "#windows-11-hardware" in overview and "#plot-markers" in overview
    assert "no matching saved sessions" in current["dq"] and "$0" not in current["dq"]
    with pytest.raises(ValueError, match="section order"):
        edition.sections(page.decode().replace('id="allprs"', 'id="wrong"'))


def test_edition_rejects_modified_inputs():
    raw, metadata = inputs()
    with pytest.raises(ValueError, match="archive"):
        edition.build(b"modified", raw, metadata)
    for field, invalid in (("remote_after", "2" * 40), ("record_sha256", ""), ("github_calls", 0)):
        release = json.loads(metadata)
        release[field] = invalid
        with pytest.raises(ValueError, match="capture"):
            edition.verified_record(raw, release)


@pytest.mark.parametrize(
    "unsafe",
    [
        '<a href="https://elsewhere.invalid/">link</a>',
        "<script>alert(1)</script>",
        '<img src="x">',
        "C:/Users/example/cache",
        "private@example.invalid",
        "github_pat_" + "a" * 40,
        "https://claude.ai/artifacts/example",
    ],
)
def test_edition_rejects_private_or_remote_content(unsafe):
    with pytest.raises(ValueError):
        edition.safe_page(unsafe, "")
