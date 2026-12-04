"""Portable checks for Windows live-test voice selection and publishable metrics.

Stories: US-11, US-18.
"""

import pytest
from test_windows_live_integration import pick_voices, record_metric


def test_fixture_prefers_english_us_and_uses_a_separate_russian_voice():
    assert pick_voices({0x809: 1, 0x409: 2, 0x419: 3}) == (2, 3)
    assert pick_voices({0x809: 1}) == (1, None)
    assert pick_voices({0x419: 3}) == (None, 3)


def test_only_allowlisted_scalars_are_recorded():
    safe = {}
    record_metric(safe.__setitem__, "failed_regions", 0)
    record_metric(safe.__setitem__, "cache_state", "warm")
    assert safe == {"failed_regions": 0, "cache_state": "warm"}
    for key, value in (("text", "x"), ("callback_s", "/path"), ("device", "personal")):
        with pytest.raises(ValueError):
            record_metric(safe.__setitem__, key, value)
