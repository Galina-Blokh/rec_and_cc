"""Verify the downloadable report linked by the project README.

Stories: none.
"""

import re
from hashlib import sha256
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_readme_points_to_the_reviewed_offline_snapshot():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    link = re.search(r"\[RecAndCC Project Retrospective\]\(([^)]+)\)", readme)
    assert link is not None and link[1] == "docs/reports/workshop.html"
    assert "claude.ai/artifact" not in readme and "claude.site/" not in readme
    page = (ROOT / link[1]).read_bytes()
    assert sha256(page).hexdigest() == (
        "e792ea0349bad1048bd8818d2ba6b4cff1802f2c9faa5683460b90cfb1ecaabf"
    )
    assert page.count(b'<figure class="chart"') == 27
    css = (ROOT / "scripts/report/edition.css").read_text(encoding="utf-8")
    assert css.encode() in page
    assert page.count(b'<figure class="edition-plot"') == 7
    # Preserve the markup, measurements and tables of all 33 figures from the reviewed #233 page.
    figures = re.findall(rb"<figure\b.*?</figure>", page, re.DOTALL)
    original = [f for f in figures if b'id="plot-whisper-time"' not in f]
    assert len(figures) == 34 and len(original) == 33
    assert sha256(b"\n".join(original)).hexdigest() == (
        "b257b1f98ca4ce8061bbd1b3332d1e4a8ff926434bcb8b44c8d396cb057c3f2e"
    )
    assert b"2026" in page and b"UTC" in page and b"1,270" in page
    assert b"\r" not in page
