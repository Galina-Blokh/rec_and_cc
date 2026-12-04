"""Regression checks for the dated workshop plot gallery.

Stories: none.
"""

import importlib.util
from html.parser import HTMLParser
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "report" / "edition_plots.py"
spec = importlib.util.spec_from_file_location("edition_plots", SCRIPT)
plots = importlib.util.module_from_spec(spec)
spec.loader.exec_module(plots)


class Gallery(HTMLParser):
    def __init__(self, html):
        super().__init__()
        self.ids = []
        self.refs = []
        self.figures = []
        self.feed(html)

    def handle_starttag(self, tag, attrs):
        props = dict(attrs)
        if "id" in props:
            self.ids.append(props["id"])
        if tag == "figure":
            self.figures.append(props["id"])
        for key in ("aria-labelledby", "aria-describedby", "aria-controls"):
            self.refs.extend(props.get(key, "").split())


def test_window_utc_terminal_runs_and_open_age_boundaries():
    cutoff = "2026-11-02T23:30:00Z"
    days = ["2026-11-02", "2026-11-01", "2026-10-26", "2026-10-03"]
    data = {
        "generated_at": cutoff,
        "sources": {"github_calls": 1},
        "prs": [
            {
                "number": 1,
                "state": "merged",
                "opened": "2026-10-21T00:30:00+01:00",
                "merged": cutoff,
                "lines": 0,
                "cycle_min": 0,
                "bot": True,
            },
            {"number": 2, "state": "open", "opened": "2026-11-02T23:30:01Z"},
            {
                "number": 3,
                "state": "merged",
                "opened": None,
                "merged": cutoff,
                "lines": 2.1,
                "cycle_min": float("nan"),
            },
        ],
        "issues": [{"state": "open", "opened": d + "T23:30:00Z"} for d in days]
        + [{"state": "open", "opened": "2026-11-02T23:30:01Z"}, {"state": "open"}],
        "ci": {
            "list": [
                {"workflow": "CI", "at": cutoff, "conclusion": "success"},
                {"workflow": "Cursor review", "at": cutoff, "conclusion": "cancelled"},
                {"workflow": "CI", "at": cutoff, "conclusion": "in_progress"},
                {"workflow": "CI", "at": "2026-11-02T23:30:01Z", "conclusion": "failure"},
            ]
        },
    }
    html = plots.render_gallery(data)
    dom = Gallery(html)
    assert len(dom.figures) == 7
    assert len(set(dom.ids)) == len(dom.ids)
    assert set(dom.refs) <= set(dom.ids)
    assert html.count("<summary ") == 7
    assert plots.CUDA_BENCHMARK in html and dom.figures.count("plot-whisper-time") == 1
    assert "<td>int8_float32</td><td>8.844</td><td>1.4926</td>" in html
    assert "<td>int8_float16</td><td>0.5435</td><td>0.0708</td>" in html
    assert "median paired speedup was 15.91×" in html
    assert "16:50 UTC, after the GitHub snapshot" in html
    assert "<td>2026-10-20</td><td>1</td><td>0</td>" in html
    assert "1 opens and 2 merges" in html
    assert "1 merged pull requests" in html
    assert "<td>0</td><td>0.0</td><td>Yes</td>" in html
    assert "2 terminal CI" in html
    assert "2 nonterminal, missing or future" in html
    assert "4 issues were open" in html
    for band in ("Under 1 day", "1 to &lt;7 days", "7 to &lt;30 days", "30 days or more"):
        assert f"<td>{band}</td><td>1</td>" in html
    assert "2 missing or future creation dates" in html
    assert plots.WAV_MARKERS == [(523, 1.3, 1.7), (784, 5.5, 6.0)]
    assert plots.STREAM_ENDPOINTS == [("First", 523, 0.609), ("Final", 784, 0.912)]
    assert "final WAV timeline" in html and "Source streams after WinLoopbackSource" in html
    assert "100 ms bins" in html and "20 ms blocks" in html
    assert plots.QA_TARGET == 0.25 and "separate QA criterion" in html
    assert plots.TIMING in html
    assert "in the two capture streams before writing" in html
    assert "The measured endpoint difference was +0.303 s" in html
    assert "The observed difference exceeds it" in html
    assert "1 CI and 1 Cursor review runs" in html
    offset_svg = html.split('id="plot-offset"', 1)[1].split("</svg>", 1)[0]
    assert "<line " not in offset_svg
    assert all(f'href="#{a}"' in html for a in ("allprs", "allci", "allissues"))


def test_empty_and_invalid_snapshot():
    d = {
        "generated_at": "2026-11-02T00:00:00Z",
        "sources": {"github_calls": 3},
        "prs": [],
        "issues": [],
        "ci": {"list": []},
    }
    html = plots.render_gallery(d)
    assert "0 issues were open" in html
    assert "0 opens and 0 merges" in html
    d["sources"]["github_calls"] = 0
    with pytest.raises(ValueError, match="online GitHub"):
        plots.render_gallery(d)
