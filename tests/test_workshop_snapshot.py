"""Verify the downloadable report linked by the project README.

Stories: none.
"""

import re
from hashlib import sha256
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_readme_points_to_the_reviewed_offline_snapshot():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    link = re.search(r"\[RecAndCC Workshop Report\]\(([^)]+)\)", readme)
    assert link is not None and link[1] == "docs/reports/workshop.html"
    assert "claude.ai/artifact" not in readme and "claude.site/" not in readme
    page = (ROOT / link[1]).read_bytes()
    assert sha256(page).hexdigest() == (
        "f777b0d9ffb78491091b56532aec68c7fe50cc39a11faa1935d36bba16e51070"
    )
    assert page.count(b'<figure class="chart"') == 27
    css = (ROOT / "scripts/report/edition.css").read_text(encoding="utf-8")
    assert css.encode() in page
    assert page.count(b'<figure class="edition-plot"') == 6
    assert b"2026" in page and b"UTC" in page and b"1,270" in page
    assert b"\r" not in page
