"""The archived workshop edition is the exact public project report supplied by the owner.

Stories: none.
"""

from hashlib import sha256
from pathlib import Path


def test_historical_workshop_bytes():
    archive = Path(__file__).resolve().parents[1] / "docs/reports/archive/2026-11-17-workshop.html"
    original = archive.read_bytes()
    assert sha256(original).hexdigest() == (
        "db9fc131dae45ff8d8d3ceb7453c05d46b952e104453c6c08f7ac8dc6a619282"
    )
    assert b"\r" not in original
    assert original.count(b"<figure ") == 27
