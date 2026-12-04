"""Seven retrospective charts from the dated GitHub snapshot and Windows hardware evidence."""

from __future__ import annotations

from collections import Counter
from datetime import UTC, datetime, timedelta
from html import escape
from math import isfinite, log1p

REPO = "https://github.com/Galina-Blokh/rec_and_cc"
TIMING = f"{REPO}/issues/5#issuecomment-7408016392"
CUDA_BENCHMARK = f"{REPO}/issues/5#issuecomment-7418026859"
WINDOW_DAYS = 14
QA_TARGET = 0.25
WAV_MARKERS = [(523, 1.3, 1.7), (784, 5.5, 6.0)]
STREAM_ENDPOINTS = [("First", 523, 0.609), ("Final", 784, 0.912)]
WORKFLOWS = ("CI", "Cursor review")
OTHER_TERMINAL = {"cancelled", "timed_out", "startup_failure", "neutral", "skipped", "stale", "action_required"}
LEAF = "var(--edition-leaf, currentColor)"
ALT = "var(--edition-alt, var(--info))"


def timestamp(value):
    try:
        dt = datetime.fromisoformat(value)
    except (ValueError, TypeError):
        return None
    return dt.astimezone(UTC) if dt.tzinfo is not None else None


def label(x, y, value, anchor="middle"):
    return (f'<text x="{x:.1f}" y="{y:.1f}" text-anchor="{anchor}" '
            f'fill="currentColor" font-size="13">{escape(str(value))}</text>')


def line(x, y, end_x, end_y):
    return (f'<line x1="{x:.1f}" y1="{y:.1f}" x2="{end_x:.1f}" y2="{end_y:.1f}" '
            'stroke="currentColor" stroke-opacity=".45"/>')


def rect(x, y, width, height, color, tip):
    return (f'<rect x="{x:.1f}" y="{y:.1f}" width="{width:.1f}" height="{height:.1f}" '
            f'fill="{color}"><title>{escape(tip)}</title></rect>')


def dot(x, y, color, tip, square=False):
    if square:
        return rect(x - 3.7, y - 3.7, 7.4, 7.4, color, tip)
    return f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.8" fill="{color}"><title>{escape(tip)}</title></circle>'


def card(key, title, caption, drawing, headers, rows, source, *, height=225, pr_links=False):
    eid = f"plot-{key}"
    heading = "".join(f'<th scope="col">{escape(h)}</th>' for h in headers)
    body = []
    for row in rows:
        cells = [escape(str(value)) for value in row]
        if pr_links:
            number = int(row[0])
            cells[0] = f'<a href="{REPO}/pull/{number}">#{number}</a>'
        body.append("<tr>" + "".join(f"<td>{v}</td>" for v in cells) + "</tr>")
    return (
        f'<figure class="edition-plot" id="{eid}"><figcaption><b>{escape(title)}</b></figcaption>'
        f'<div class="plot"><svg viewBox="0 0 700 {height}" role="img" aria-labelledby="{eid}-t" aria-describedby="{eid}-d">'
        f'<title id="{eid}-t">{escape(title)}</title><desc id="{eid}-d">Use the chart data disclosure for exact values and units.</desc>'
        f'{drawing}</svg></div><p class="gallery-caption">{escape(caption)}</p>'
        f'<details><summary aria-controls="{eid}-table">View chart data</summary><div class="twrap">'
        f'<table id="{eid}-table"><caption>{escape(title)}</caption><thead><tr>{heading}</tr></thead>'
        f'<tbody>{"".join(body)}</tbody></table></div></details>'
        f'<a href="{source}">Source data</a></figure>'
    )


def flow(prs, dates, end):
    counts = Counter()
    excluded = 0
    for pr in prs:
        for field in ("opened", "merged"):
            if field == "merged" and pr["state"] != "merged":
                continue
            instant = timestamp(pr.get(field))
            if instant is None or instant > end:
                excluded += 1
            elif instant.date() in dates:
                counts[instant.date(), field, bool(pr.get("bot"))] += 1
    rows = []
    for day in dates:
        opened, merged = (sum(counts[day, event, bot] for bot in (False, True)) for event in ("opened", "merged"))
        rows.append((day.isoformat(), opened, merged, opened - merged, counts[day, "opened", True], counts[day, "merged", True]))
    peak = max(1, max(max(row[1:3]) for row in rows))
    drawing = line(45, 105, 683, 105) + label(47, 16, "Opened ↑", "start") + label(47, 197, "Merged ↓", "start")
    for i, (day, opened, merged, *_) in enumerate(rows):
        x = 67 + 45 * i
        for n, sign, color, name in ((opened, 1, LEAF, "opens"), (merged, -1, ALT, "merges")):
            h = 63 * n / peak
            drawing += rect(x - 10, 105 - h if sign == 1 else 105, 20, h, color, f"{day}: {n} {name}")
            drawing += label(x, 103 - h if sign == 1 else 119 + h, n)
        drawing += label(x, 222, day[5:])
    total_opens, total_merges = (sum(row[i] for row in rows) for i in (1, 2))
    caption = (f"{total_opens} opens and {total_merges} merges across 14 UTC dates. {dates[-1]} is partial through "
               f"{end:%H:%M:%S} UTC. Bot counts in the table are subsets. {excluded} missing or future events excluded. "
               "Unmerged closures are outside this event count.")
    return card("flow", "Daily pull request flow", caption, drawing,
                ["UTC date", "Opened", "Merged", "Opened − merged", "Bot opens", "Bot merges"], rows, "#allprs"), (total_opens, total_merges)


def scatter(prs, end):
    points = []
    rejected = 0
    for pr in prs:
        if pr["state"] != "merged":
            continue
        when = timestamp(pr.get("merged"))
        values = (pr.get("lines"), pr.get("cycle_min"))
        if when is None or when > end or not all(isinstance(v, (float, int)) and isfinite(v) and v >= 0 for v in values):
            rejected += 1
            continue
        points.append((int(pr["number"]), *values, bool(pr.get("bot"))))
    drawing = line(73, 174, 675, 174) + line(73, 174, 73, 23)
    scales = [max(1, max((p[i] for p in points), default=1)) for i in (1, 2)]
    def position(value, axis):
        ratio = log1p(value) / log1p(scales[axis])
        return 73 + 590 * ratio if axis == 0 else 174 - 146 * ratio
    for axis, bound in enumerate(scales):
        ticks = [0, 1]
        while ticks[-1] * 10 <= bound:
            ticks.append(ticks[-1] * 10)
        for tick in ticks:
            p = position(tick, axis)
            drawing += label(p, 192, tick) if axis == 0 else label(65, p + 4, tick, "end")
    drawing += label(365, 218, "Changed lines (added + deleted)") + label(74, 15, "Minutes to merge", "start")
    for number, size, minutes, bot in points:
        drawing += dot(position(size, 0), position(minutes, 1), ALT if bot else LEAF, f"PR #{number}: {size} lines, {minutes:g} minutes", bot)
    caption = (f"{len(points)} merged pull requests through the cutoff, including {sum(p[3] for p in points)} opened by bots. "
               f"Circles mark people; squares mark bots. Both axes use log(1 + value); labels show original units and include zero. "
               f"{rejected} incomplete or out-of-cutoff records excluded.")
    finding = ""
    if points:
        largest = max(points, key=lambda point: point[1])
        longest = max(points, key=lambda point: point[2])
        if largest[0] == longest[0]:
            finding = f"The largest change (#{largest[0]}, {largest[1]:,} lines) also took the longest to merge, at {largest[2] / 60:,.1f} hours."
        else:
            finding = (f"The largest change (#{largest[0]}, {largest[1]:,} lines) merged in {largest[2] / 60:,.1f} hours. "
                       f"The longest wait was #{longest[0]}: {longest[2] / 60:,.1f} hours for {longest[1]:,} lines.")
    return card("size", "Change size and time to merge", caption, drawing, ["PR", "Lines changed", "Minutes to merge (rounded)", "Bot"],
                [(n, lines, f"{mins:.1f}", "Yes" if bot else "No") for n, lines, mins, bot in points], "#allprs", pr_links=True), finding


def workflows(items, dates, end):
    counts = Counter()
    excluded = 0
    for row in items:
        when = timestamp(row.get("at"))
        if when is None or when > end:
            excluded += 1
            continue
        if when.date() not in dates:
            continue
        outcome = row.get("conclusion")
        if row.get("workflow") not in WORKFLOWS or outcome not in {"success", "failure"} | OTHER_TERMINAL:
            excluded += 1
            continue
        bucket = outcome if outcome in ("success", "failure") else "other"
        counts[row["workflow"], bucket, when.date()] += 1
    drawing = ""
    rows = []
    for i, day in enumerate(dates):
        x = 182 + 37 * i
        drawing += label(x, 20, day.strftime("%m-%d"))
        for j, wf in enumerate(WORKFLOWS):
            values = [counts[wf, status, day] for status in ("success", "failure", "other")]
            rows.append((day.isoformat(), wf, *values))
            for k, n in enumerate(values):
                y = 52 + 28 * (3 * j + k)
                if n:
                    drawing += line(x - 9, y + 4, x + 9, y + 4)
                drawing += label(x, y, n)
    for j, wf in enumerate(WORKFLOWS):
        for k, name in enumerate(("Success", "Failure", "Other")):
            drawing += label(151, 52 + 28 * (3 * j + k), f"{wf} · {name}", "end")
    included = sum(counts.values())
    caption = (f"{included} terminal CI or Cursor review runs by UTC creation day. Underlined cells have runs. "
               f"{excluded} nonterminal, missing or future {'record' if excluded == 1 else 'records'} excluded within the cutoff check. Other includes cancelled, skipped, timed out, "
               "neutral, stale, startup failure and action required. Drafts may skip review; cancellations may supersede earlier runs.")
    return card("workflows", "Workflow outcomes by creation day", caption, drawing, ["UTC date", "Workflow", "Success", "Failure", "Other terminal"],
                rows, "#allci"), counts


def hardware():
    plates = []
    drawing = label(78, 21, "Seconds from each file’s beginning", "start")
    for sec in range(8):
        x = 116 + 75 * sec
        drawing += line(x, 43, x, 146) + label(x, 167, sec)
    for i, (hz, me, others) in enumerate(WAV_MARKERS):
        y = 73 + 60 * i
        drawing += label(100, y + 4, f"{hz} Hz", "end") + line(116 + 75 * me, y, 116 + 75 * others, y)
        drawing += dot(116 + 75 * me, y, LEAF, f"Me {me} s") + dot(116 + 75 * others, y, ALT, f"Others {others} s", True)
    offsets = [system - mic for _, mic, system in WAV_MARKERS]
    cap = (f"The system marker appeared {offsets[0]:.1f} s and {offsets[1]:.1f} s later on its final WAV timeline. Circles are Me, squares are Others. "
           "One Windows 11 laptop at 3d8734a on 4 Dec 2026. Each 16 kHz file starts at its own zero; 100 ms bins include recorder startup and silence handling.")
    plates.append(card("markers", "Where the two tones landed", cap, drawing, ["Tone (Hz)", "Me onset (s)", "Others onset (s)", "Others − Me (s)"],
                       [(hz, m, o, f"{o - m:+.1f}") for hz, m, o in WAV_MARKERS], TIMING, height=180))
    drawing = label(137, 20, "Others minus Me, seconds", "start")
    for i, (which, hz, offset) in enumerate(STREAM_ENDPOINTS):
        y = 58 + 54 * i
        drawing += label(120, y + 4, f"{which} · {hz} Hz", "end") + rect(137, y - 9, 500 * offset, 17, LEAF, f"{offset:.3f} s")
        drawing += label(145 + 500 * offset, y + 4, f"+{offset:.3f}", "start")
    difference = STREAM_ENDPOINTS[1][2] - STREAM_ENDPOINTS[0][2]
    cap = (f"The measured endpoint difference was {difference:+.3f} s over 601.250 s. The #5 checklist sets a separate QA criterion of {QA_TARGET:.2f} s for the end-minus-start change. The observed difference exceeds it. Source streams after WinLoopbackSource and "
           "MicSource were measured from their own sample positions in 20 ms blocks, with zero observer drops. A one-off local harness measured two endpoints, "
           "using different tones. Frequency and the acoustic path can affect measured onsets. Long-session final WAV alignment needs its own test.")
    plates.append(card("offset", "How the stream offset changed", cap, drawing, ["Endpoint", "Tone (Hz)", "Others − Me (s)"],
                       [(s, hz, f"+{offset:.3f}") for s, hz, offset in STREAM_ENDPOINTS], TIMING, height=143))
    return "".join(plates)


def whisper_timing():
    rows = [("CPU", "int8_float32", "8.844", "1.4926"),
            ("CUDA", "int8_float16", "0.5435", "0.0708")]
    start, width = 100, 510
    drawing = line(start, 32, start, 108) + line(start, 108, start + width, 108)
    for seconds in range(0, 11, 2):
        x = start + width * seconds / 10
        drawing += line(x, 108, x, 113) + label(x, 130, seconds)
    drawing += label(start + width / 2, 152, "Median time per timed run (seconds)")
    for i, (device, _, seconds, _) in enumerate(rows):
        y = 47 + 36 * i
        length = width * float(seconds) / 10
        drawing += label(start - 10, y + 4, device, "end")
        drawing += rect(start, y - 9, length, 18, (LEAF, ALT)[i], f"{device}: {seconds} s")
        drawing += label(start + length + 7, y + 4, f"{seconds} s", "start")
    caption = (
        "Reported 4 December 2026 at 16:50 UTC, after the GitHub snapshot. On commit b98d606, "
        "six English, Russian and Hebrew clips each ran six times per device on one AC-powered "
        "RTX 5070 Ti laptop. Each pair used the same clip and repetition, alternating which device ran first. "
        "The bars show the median of 36 times per device. The median paired speedup was 15.91× "
        "(CPU time divided by CUDA time within each pair). Both used large-v3-turbo and four workers. "
        "Requested int8 resolved to the compute types in the table. Times exclude model loading, "
        "warmup and language detection. Real-time factor is processing time divided by clip duration."
    )
    return card("whisper-time", "Time to transcribe one clip on CPU and CUDA", caption, drawing,
                ["Device", "Compute type", "Median time (s)", "Median real-time factor"],
                rows, CUDA_BENCHMARK, height=164)


def ages(issues, end):
    buckets = [0, 0, 0, 0]
    excluded = 0
    for issue in issues:
        if issue["state"] == "open":
            when = timestamp(issue.get("opened"))
            if when is None or when > end:
                excluded += 1
                continue
            days = (end - when).days
            buckets[sum(days >= threshold for threshold in (1, 7, 30))] += 1
    bands = ("Under 1 day", "1 to <7 days", "7 to <30 days", "30 days or more")
    drawing = ""
    limit = max(1, *buckets)
    for i, (name, n) in enumerate(zip(bands, buckets, strict=True)):
        y = 33 + i * 41
        drawing += label(140, y + 4, name, "end") + rect(151, y - 9, 470*n/limit, 17, LEAF, f"{n} issues")
        drawing += label(162 + 470*n/limit, y + 4, n, "start")
    cap = (f"{sum(buckets)} issues were open when collected, of which {buckets[0]} were less than one day old. "
           f"Age is elapsed time through {end:%Y-%m-%d %H:%M:%S} UTC; {excluded} missing or future creation dates excluded.")
    return card("age", "Age of open issues", cap, drawing, ["Age at cutoff", "Open issues"], list(zip(bands, buckets, strict=True)), "#allissues", height=181)


def render_gallery(data: dict) -> str:
    if not data.get("sources", {}).get("github_calls", 0):
        raise ValueError("The dated edition requires an online GitHub snapshot")
    end = timestamp(data["generated_at"])
    if end is None:
        raise ValueError("The cutoff must include a time zone")
    dates = [end.date() - timedelta(days=i) for i in reversed(range(WINDOW_DAYS))]
    activity, (opened, merged) = flow(data["prs"], dates, end)
    outcomes, terminal = workflows(data["ci"]["list"], dates, end)
    size_plot, size_finding = scatter(data["prs"], end)
    green = sum(n for (_, state, _), n in terminal.items() if state == "success")
    red = sum(n for (_, state, _), n in terminal.items() if state == "failure")
    counts = {wf: sum(n for (name, _, _), n in terminal.items() if name == wf) for wf in WORKFLOWS}
    return (
        '<div class="edition-gallery" id="project-plots"><h3>Project plots</h3>'
        f'<p>GitHub through {end:%d %B %Y, %H:%M:%S} UTC. Hardware observations come from one Windows 11 laptop. '
        'The Whisper benchmark was reported separately at 16:50 UTC on 4 December.</p>'
        f'<div class="edition-plot-grid">{activity}{size_plot}{outcomes}{hardware()}{ages(data["issues"], end)}{whisper_timing()}</div>'
        '<div class="edition-findings" id="plot-findings"><h3>What the plots reveal</h3>'
        f'<p>The 14-day window recorded {opened} PR openings and {merged} merges. The terminal runs comprised {counts["CI"]} CI and {counts["Cursor review"]} Cursor review runs. Across those runs, {green} succeeded and {red} failed.</p>'
        f'<p>{escape(size_finding)}</p>'
        '<p>The short recording locates each tone in the final microphone and system WAV files. The ten-minute experiment measured sample positions '
        'in the two capture streams before writing. Long-session alignment of the final WAV files requires a separate measurement.</p></div></div>'
    )
