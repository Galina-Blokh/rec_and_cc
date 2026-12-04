"""Subprocess runtime and crash recovery for recording-folder claims.

Stories: US-15, US-27, US-28.
"""

from __future__ import annotations

import os
import sys
import time
import weakref
from datetime import datetime
from pathlib import Path

import pytest

from recandcc import config
from recandcc import worker_claims as claims
from recandcc.models import SessionInfo, TriggerKind
from recandcc.retention import _labels_pending
from recandcc.transcribe.topic_folder import after_summary


def test_two_local_workers_and_undeletable_marker(tmp_path, monkeypatch):
    first = claims.Claim(tmp_path, claims.WRITING)
    second = claims.Claim(tmp_path, claims.LABELS)
    assert first.published and second.published and not claims.idle(tmp_path)
    first.close()
    assert not first.marker.exists() and not claims.idle(tmp_path)
    unlink = Path.unlink

    def locked(self, *args, **kwargs):
        if self == second.marker:
            raise PermissionError
        return unlink(self, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", locked)
    second.close()
    second.close()
    assert second.marker.exists() and claims.idle(tmp_path)


def test_uncertain_local_or_foreign_work_remains_busy(tmp_path, monkeypatch):
    cache = tmp_path / "broken-cache"
    cache.touch()
    monkeypatch.setattr(config, "WORKER_CACHE_DIR", cache)
    fallback = claims.Claim(tmp_path, claims.WRITING)
    assert fallback.published and fallback.receipt is None
    fallback.close()
    monkeypatch.setattr(config, "WORKER_CACHE_DIR", tmp_path / "healthy-cache")
    for name in (*claims.KINDS, ".writing-HOST", ".Writing.abc", ".labels-pending." + "a" * 32):
        marker = tmp_path / name
        marker.touch()
        assert not claims.idle(tmp_path)
        marker.unlink()


def test_a_forgotten_handle_cannot_release_a_live_workers_receipt(tmp_path):
    handle = claims.Claim(tmp_path, claims.WRITING)
    owner = weakref.ref(handle)
    del handle
    retained = owner()
    assert retained is not None and not claims.idle(tmp_path)
    retained.close()


def test_copied_claim_and_linked_receipt_are_uncertain(tmp_path):
    original, copied = tmp_path / "original", tmp_path / "copy"
    original.mkdir()
    copied.mkdir()
    token = "b" * 32
    (copied / (claims.WRITING + "." + token)).touch()
    config.WORKER_CACHE_DIR.mkdir(parents=True)
    receipt = config.WORKER_CACHE_DIR / token
    identity = original.stat()
    receipt.write_bytes(f"{identity.st_dev} {identity.st_ino}".encode("ascii"))
    assert not claims.idle(copied)
    marker = copied / (claims.WRITING + "." + token)
    marker.rename(original / marker.name)
    os.link(receipt, tmp_path / "duplicate")
    assert not claims.idle(original)


def test_transition_excludes_a_second_independent_handle():
    with claims.transition(), pytest.raises(BlockingIOError), claims.transition():
        pytest.fail("a second owner acquired the transition")
    with claims.transition():
        pass


def test_retention_recognizes_individual_label_claims_at_the_existing_age(tmp_path):
    marker = tmp_path / (claims.LABELS + "." + "a" * 32)
    marker.touch()
    assert _labels_pending(tmp_path)
    os.utime(marker, (1, 1))
    assert not _labels_pending(tmp_path)


@pytest.mark.skipif(sys.platform not in ("win32", "darwin"), reason="native folder move")
def test_crashed_local_worker_releases_real_folder_without_age_or_pid_guess(
    tmp_path, python_worker
):
    day = tmp_path / "library" / "2026-11-08"
    source = day / "140503_manual"
    source.mkdir(parents=True)
    now = datetime(2026, 11, 8, 14, 5, 3)
    info = SessionInfo(
        f"{day.name}_{source.name}", source, now, TriggerKind.MANUAL, ended_at=now, transcribed=True
    )
    info.save()
    cfg = config.Config(output_dir=day.parent)
    cfg.summary.rename_folder = True
    ready = tmp_path / "ready"
    script = """
import sys,time
from pathlib import Path
from recandcc import config, worker_claims as claims
source, config.WORKER_CACHE_DIR, ready = map(Path, sys.argv[1:])
claim = claims.Claim(source, claims.WRITING)
assert claim.published and claim.receipt
ready.touch()
time.sleep(120)
"""
    child = python_worker(script, source, config.WORKER_CACHE_DIR, ready)
    try:
        until = time.monotonic() + 25
        while not ready.exists():
            assert child.poll() is None and time.monotonic() < until
            time.sleep(0.02)
        marker = next(source.glob(".writing.*"))
        os.utime(marker, (1, 1))
        assert after_summary(source, cfg, "project-review") == source
    finally:
        child.kill()
        child.wait(timeout=15)
    with claims.transition():
        assert after_summary(source, cfg, "project-review") == source
    moved = after_summary(source, cfg, "project-review")
    assert moved.name == "2026-11-08_1405_project-review" and SessionInfo.load(moved).id == info.id
