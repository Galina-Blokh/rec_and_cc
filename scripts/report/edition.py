"""Build the dated workshop edition from a pinned public archive and a private GitHub snapshot."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from datetime import UTC
from html import unescape
from pathlib import Path

import render
from edition_plots import render_gallery

ROOT = Path(__file__).resolve().parents[2]
ARCHIVE = ROOT / "docs/reports/archive/2026-11-17-workshop.html"
ORIGINAL = "db9fc131dae45ff8d8d3ceb7453c05d46b952e104453c6c08f7ac8dc6a619282"
SECTION = re.compile(r'<section id="([a-z]+)">(.*?)</section>', re.S)
SECTIONS = [
    "tldr",
    "how",
    "delivery",
    "prd",
    "size",
    "cycle",
    "quality",
    "team",
    "work",
    "ai",
    "lessons",
    "deferrals",
    "dq",
    "recos",
    "allprs",
    "allissues",
    "allci",
    "sources",
    "glossary",
]
APPENDICES = {"allprs", "allissues", "allci"}
REPO = "Galina-Blokh/rec_and_cc"
GITHUB = f"https://github.com/{REPO}"
HISTORICAL = '<p class="edition-history">Historical analysis · 17 November 2026</p>'
PRIVATE = re.compile(
    r"claude\.ai/[^\s<]*artifact|claude\.site/|(?:[a-z]:[/\\](?:users|windows)|/(?:users|home)/)"
    r"|[\w.+-]+@[\w.-]+\.[a-z]{2,}|-----BEGIN [A-Z ]*PRIVATE KEY-----"
    r"|\b(?:gh[pousr]_|github_pat_|sk-ant-|sk-proj-)[\w-]{12,}|\.claude[/\\]projects"
    r"|(?:data|file):(?:audio|video|//)|@import\b|\burl\s*\(",
    re.I,
)


def digest(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def verified_record(raw: bytes, release: dict) -> dict:
    data = json.loads(raw)
    ledger = release["ledger_sha"]
    if not (
        digest(raw) == release["record_sha256"]
        and data["repo"] == REPO
        and data["generated_at"] == release["captured_at"]
        and data["sources"]["github_calls"] == release["github_calls"] > 0
        and data["sources"]["ref"] == "origin/main"
        and re.fullmatch(r"[a-f0-9]{40}", ledger)
        and ledger == release["remote_before"] == release["remote_after"]
    ):
        raise ValueError("GitHub capture and release metadata disagree")
    return data


def safe_page(page: str, original: str) -> None:
    urls = re.findall(r'\bhref=["\x27]([^"\x27]*)["\x27]', page, flags=re.I)
    if any(not (u.startswith("#") or u.startswith(GITHUB + "/") or u == GITHUB) for u in urls):
        raise ValueError("Unexpected link destination")
    scripts = r"<script\b[^>]*>.*?</script>"
    if re.findall(scripts, page, re.S | re.I) != re.findall(scripts, original, re.S | re.I):
        raise ValueError("Unexpected script in edition")
    if (
        "\r" in page
        or PRIVATE.search(unescape(page))
        or re.search(
            r"<(?:iframe|object|embed|link|base|form|img|audio|video)\b|\s(?:src|on[a-z]+)\s*=",
            page,
            re.I,
        )
    ):
        raise ValueError("Unexpected private data or resource in edition")


def sections(page: str) -> dict:
    parts = SECTION.findall(page)
    if [name for name, _ in parts] != SECTIONS:
        raise ValueError("Unexpected workshop section order")
    return dict(parts)


def current_appendices(data, when):
    def utc(value):
        date = render.ts(value)
        return date.astimezone(UTC).strftime("%Y-%m-%d %H:%M") if date else "–"

    return sections(render.render(data, now=when, appendix_time=utc))


def build(archive: bytes, raw: bytes, metadata: bytes) -> str:
    if digest(archive) != ORIGINAL or b"\r" in archive:
        raise ValueError("Original archive hash or line endings changed")
    release = json.loads(metadata)
    data = verified_record(raw, release)
    when = render.ts(data["generated_at"])
    if when is None or when.tzinfo is None:
        raise ValueError("Capture time needs a UTC offset")
    date = when.astimezone(UTC).strftime("%d %B %Y, %H:%M:%S UTC")
    original = archive.decode("utf-8")
    history = sections(original)
    fresh = current_appendices(data, when)
    ci, prs, issues = data["ci"], data["prs"], data["issues"]
    counts = (len(prs), len(issues), ci["runs_total"], len(ci["list"]))
    if counts[:2] != (data["summary"]["prs"], data["summary"]["issues"]):
        raise ValueError("Appendix and headline counts disagree")
    if data["claude"]["sessions"]:
        raise ValueError("Review the scope and pricing of new usage data before publication")
    cover = (
        '<header class="hero edition-cover"><h1>RecAndCC Workshop Report</h1>'
        '<p class="sub">How the project was built, and what the Windows hardware tests measured.</p>'
        f'<div class="meta"><span>{date}</span><a href="{GITHUB}">GitHub repository</a>'
        '<a href="#project-plots">Project plots</a><a href="#sources">Sources and method</a></div></header>'
    )
    cards = "".join(
        render.kpi(render.n(n), label, hero=True)
        for n, label in zip(
            counts,
            ("pull requests", "issues", "workflow runs", "CI and Cursor runs in the appendix"),
            strict=True,
        )
    )
    dashboard = (
        '<div class="edition-dashboard"><h2>GitHub and Windows hardware</h2>'
        f'<p class="lede">The GitHub collection began on {date}. The two acoustic experiments use '
        "synthetic tones played on one Windows 11 laptop.</p>"
        f'<div class="kpis">{cards}</div>{render_gallery(data)}'
        f'<p>In a separate <a href="{GITHUB}/issues/5#issuecomment-7409521836">Ctrl+Shift+R test</a> on commit d1d54c3, '
        "two synthetic Win32 shortcut events started and stopped one recording. "
        f'<a href="{GITHUB}/pull/221">Pull request #221</a> proposes this default. '
        f'The <a href="{GITHUB}/issues/5">Windows checklist</a> tracks remaining work.</p></div>'
    )
    history["tldr"] = (
        dashboard
        + '<h2 class="edition-history">Previous report · 17 November 2026</h2>'
        + history["tldr"]
        .removeprefix("<h2>Headline</h2>")
        .replace(
            "This page reads the repository's own record",
            "The November report examined the repository's record",
            1,
        )
    )
    history["dq"] = re.sub(
        r'<p class="lede">.*?</p>',
        (
            '<p class="lede">This one-off snapshot uses an incremental GitHub collection over a local cache. '
            "Records may change while the collector runs. December Claude cost is unavailable. "
            "The collector found no matching saved sessions for this clone’s registered worktrees. "
            "The November caveats below refer to the historical analysis.</p>"
        ),
        history["dq"],
        count=1,
    )
    history["sources"] = re.sub(
        r'<p class="lede">.*?</p>',
        (
            f'<p class="lede">December GitHub snapshot collected {date} with {release["github_calls"]} API calls. '
            f'Commit ledger <a href="{GITHUB}/commit/{release["ledger_sha"]}">{release["ledger_sha"][:10]}</a>. '
            "The appendix lists PRs, issues and the CI and Cursor workflows. All-workflow totals include other workflows. "
            "Appendix dates and gallery days use UTC. Public Windows test evidence is linked under each experiment.</p>"
            f"<p>Snapshot SHA-256 <code>{digest(raw)}</code>. November source SHA-256 <code>{ORIGINAL}</code>.</p>"
        ),
        history["sources"],
        count=1,
    )
    history["sources"] = re.sub(r"<li>Refresh:.*?</li>", "", history["sources"])
    history["lessons"] = history["lessons"].replace(
        " They are recomputed on every refresh and disappear when the evidence does.", ""
    )
    history["recos"] = history["recos"].replace(
        "how to tell it worked; the list is rebuilt from the data on every refresh.",
        "how to tell it worked.",
    )
    for name in SECTIONS:
        if name in APPENDICES:
            history[name] = fresh[name].replace(
                '<p class="lede">', f'<p class="lede">GitHub snapshot from {date}. ', 1
            )
        elif name in ("dq", "sources"):
            history[name] = history[name].replace("</p><div", f"</p>{HISTORICAL}<div", 1)
        elif name != "tldr":
            history[name] = history[name].replace("</h2>", "</h2>" + HISTORICAL, 1)
    page = SECTION.sub(lambda m: f'<section id="{m[1]}">{history[m[1]]}</section>', original)
    css = Path(__file__).with_name("edition.css").read_text(encoding="utf-8")
    page = page.replace("</head>", f"<style>{css}</style></head>", 1)
    page = re.sub(r'<header class="hero">.*?</header>', lambda _: cover, page, count=1, flags=re.S)
    page = re.sub(
        r'(<div class="brand">.*?</div><div class="muted small">).*?</div>',
        lambda m: f"{m[1]}GitHub and Windows hardware · {date}</div>",
        page,
        count=1,
    )
    page = page.replace(
        'href="#tldr">Headline</a>',
        'href="#tldr">Overview</a><a href="#project-plots">Project plots</a>',
    )
    page = page.replace("All 157 pull requests</a>", f"All {len(prs)} pull requests</a>").replace(
        "All 42 issues</a>", f"All {len(issues)} issues</a>"
    )
    safe_page(page, original)
    return page


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--release", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    page = build(ARCHIVE.read_bytes(), args.data.read_bytes(), args.release.read_bytes())
    outputs = {"report.html": page.encode(), "artifact.html": render.fragment(page).encode()}
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name, content in outputs.items():
        (args.out_dir / name).write_bytes(content)
    hashes = {name: digest(content) for name, content in outputs.items()}
    hashes.update(archive=ORIGINAL, release=digest(args.release.read_bytes()))
    (args.out_dir / "manifest.json").write_bytes((json.dumps(hashes, indent=2) + "\n").encode())


if __name__ == "__main__":
    main()
