"""Local meeting summaries: ``summary.md`` next to a transcript, one section per template section.

Opt-in (``summary.enabled``). A small instruct model runs through mlx-lm on Apple silicon
(elsewhere on the CPU through ONNX Runtime, see summary_cpu.py and create_generator),
pinned in revisions.py and loaded offline-first like Whisper (gpu.local_model_path); with
``summary.language_models`` the transcript's main spoken language picks it. Summaries are always
written in English, regardless of the spoken language. Long transcripts
are reduced map-reduce first: notes per chunk, keeping the timestamps. Then each section of the
summary template (summary_template.py; by default the built-in six sections) gets one model call
on those notes, with ``summary.prompt`` in its system message. ``summary.provider`` = "openai" or
"anthropic" makes one call on the timestamped transcript instead (cloud_answer, summary_cloud.py).
A local answer that copies non-Latin passages gets one extra translation call; known speaker
names and empty-section markers are exempt. Cloud answers rely on the English instruction.
Everything runs on one background ``summary`` thread; logs never contain transcript or summary
text.
"""

from __future__ import annotations

import contextlib
import copy
import gc
import hashlib
import importlib.util
import json
import logging
import platform
import queue
import re
import sys
import threading
import time
import unicodedata
from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol

from ..config import (
    DEFAULT_SUMMARY_MODEL,
    DEFAULT_SUMMARY_PROMPT,
    PREVIOUS_DEFAULT_SUMMARY_MODEL,
    QWEN_RESEARCH_SUMMARY_MODEL,
    Config,
    resolve_cloud_model,
)
from ..models import Segment, SessionInfo, is_rtl
from .output import JSON_NAME, PDI, RLI, atomic_write, fmt_hms, paragraphs
from .summary_template import SummaryTemplate, load_template

log = logging.getLogger("recandcc.transcribe")

SUMMARY_NAME = "summary.md"
# In a session folder while its summary is owed (queued, or stale after a speaker rename);
# startup re-queues these, so a summary cut short by quitting is redone.
PENDING_MARKER = ".summary-pending"
# Fingerprint of the transcript text a summary was made from. Unlike an mtime it survives a
# speaker rename or call-app names (they rewrite transcript.json but not what was said).
SOURCE_NAME = ".summary-source"
# ~2-5k tokens (en..he): well inside the context of every offered model, and each chunk's
# prompt prefill (which holds gpu.MLX_LOCK) stays within ~1-2 s.
CHUNK_CHARS = 8_000
PREFILL_STEP = 512  # prompt tokens per prefill step (lower peak memory than mlx-lm's 2048)
# One-time download size of each offered (pinned) summary model, for the download notice.
MODEL_SIZES = {
    DEFAULT_SUMMARY_MODEL: "~3.0 GB",
    PREVIOUS_DEFAULT_SUMMARY_MODEL: "~0.9 GB",
    QWEN_RESEARCH_SUMMARY_MODEL: "~1.7 GB",
}
# Thought-block markers of thinking models (Qwen3/3.5; Gemma 4's channel). Summaries run
# with thinking off; a thought block that still shows up is cut from every answer.
THOUGHT_MARKERS = (("<think>", "</think>"), ("<|channel>thought", "<channel|>"))
CUT_OFF = "the summary model ran out of tokens while thinking"
MAX_ROUNDS = 3  # reduce rounds before the notes are cut to fit
OUTPUT_LANGUAGE = "en"  # independent of the spoken language used to route the model
LANGUAGE_NAMES = {"en": "English", "ru": "Russian", "he": "Hebrew"}
# (summary heading, action items heading, "none") per language; English otherwise.
HEADINGS = {
    "en": ("Summary", "Action items", "None."),
    "ru": ("Краткое содержание", "Задачи", "Нет."),
    "he": ("סיכום", "משימות", "אין."),
}
NONE_MARK = "NONE"
# A bullet made only of one of these (any case, no punctuation) says there is no task.
NONE_WORDS = frozenset({NONE_MARK.casefold(), "nothing", "нет", "ничего", "אין"})
# Cloud summaries: one call on the timestamped transcript; past CLOUD_SINGLE_CALL_CHARS (about
# 100k tokens) it goes in parts of CLOUD_PART_CHARS first.
CLOUD_LABELS = {  # as summary.md's note names them
    "openai": "OpenAI",
    "anthropic": "Anthropic",
    "claude-code": "Claude Code",
    "codex": "Codex",
    "grok": "Grok via Cursor",
}
CLOUD_ANSWER_TOKENS = 4_000  # a cloud answer, or a part's notes (the provider adds room to think)
CLOUD_SINGLE_CALL_CHARS = 400_000
CLOUD_PART_CHARS = 200_000
_MARK_HEADING_OR_LIST = re.compile(r"\s*(?:#{1,6}\s+|(?:[-*+]|\d{1,3}[.)])\s+)")

Messages = list[dict[str, str]]


class Generator(Protocol):
    def __call__(self, messages: Messages, max_tokens: int) -> str: ...


class ModelGenerator(Generator, Protocol):
    model_name: str

    def close(self) -> None: ...


def download_notice(model: str) -> str:
    """The one-time download notice, with the size when ``model`` is a pinned one (of the
    build this machine downloads: MLX, or the CPU one in summary_cpu)."""
    sizes = MODEL_SIZES
    if not mlx_lm_available():
        from . import summary_cpu

        if summary_cpu.cpu_available():
            sizes = summary_cpu.DOWNLOAD_SIZES
    size = sizes.get(model)
    return f"Downloading the summary model ({size + ', ' if size else ''}once)"


class SummaryUnavailable(RuntimeError):
    """No summary model can run here (platform, missing model offline); the message is a
    fixed reason without any transcript text."""


class NeedsKey(SummaryUnavailable):
    """A cloud provider has no API key stored: the summary waits for one (``provider``)."""

    def __init__(self, provider: str, message: str) -> None:
        super().__init__(message)
        self.provider = provider


class ModelUnavailable(SummaryUnavailable):
    """This summary model can't be downloaded or loaded (another one may still work)."""


def main_language(segments: list[Segment]) -> str:
    """The language with the most speech time ("en" if none is known). It picks the
    model (summary_model); summaries are always English. Overlapping
    segments (Me and Others at once) count their shared time once."""
    spans: dict[str, list[tuple[float, float]]] = {}
    for s in segments:
        if s.language and s.end > s.start:
            spans.setdefault(s.language, []).append((s.start, s.end))
    secs: dict[str, float] = {}
    for lang, intervals in spans.items():
        total, reach = 0.0, float("-inf")
        for start, end in sorted(intervals):
            if end > reach:
                total += end - max(start, reach)
                reach = end
        secs[lang] = total
    return max(secs, key=lambda k: secs[k]) if secs else "en"


def summary_model(cfg: Config, segments: list[Segment]) -> str:
    """``summary.language_models`` entry of the main language, else ``summary.model``. An
    entry that is neither pinned (revisions.py) nor a local path is ignored with a warning,
    unless ``transcription.allow_unpinned_models`` is on."""
    from .revisions import revision

    model = cfg.summary.language_models.get(main_language(segments))
    if model is None:
        return cfg.summary.model
    if revision(model) or Path(model).exists() or cfg.transcription.allow_unpinned_models:
        return model
    log.warning("ignoring unpinned summary.language_models model %s; using summary.model", model)
    return cfg.summary.model


def strip_thinking(text: str, markers=THOUGHT_MARKERS) -> str:
    """The answer after any thought block (``(start, end)`` in ``markers``). Raises
    SummaryUnavailable if a thought never ended: no answer, so no summary.md saying "none"."""
    for start, end in markers:
        if end in text:
            text = text.rsplit(end, 1)[1]
        elif start in text:
            raise SummaryUnavailable(CUT_OFF)
    return text.strip()


def transcript_lines(segments: list[Segment]) -> list[str]:
    return [f"{p.speaker}: {p.text}" for p in paragraphs(segments) if p.text]


def chunk_lines(lines: list[str], max_chars: int = 0) -> list[str]:
    """Join lines into chunks of at most ``max_chars`` (default CHUNK_CHARS; a longer line is
    split)."""
    max_chars = max_chars or CHUNK_CHARS
    chunks: list[str] = []
    cur: list[str] = []
    size = 0
    for line in lines:
        while len(line) > max_chars:
            if cur:
                chunks.append("\n".join(cur))
                cur, size = [], 0
            chunks.append(line[:max_chars])
            line = line[max_chars:]
        if cur and size + len(line) + 1 > max_chars:
            chunks.append("\n".join(cur))
            cur, size = [], 0
        cur.append(line)
        size += len(line) + 1
    if cur:
        chunks.append("\n".join(cur))
    return chunks


def _language_rule(language: str) -> str:
    lang = LANGUAGE_NAMES.get(language, f"the language with code '{language}'")
    return (
        f"Always answer in {lang}, even when the entire transcript is in another language. "
        f"Translate all content, including quotations, into {lang}; do not repeat passages in "
        "their original language. Preserve names, speaker labels and timestamps. "
        f"For unclear transcription, describe the issue in {lang} without quoting the source."
    )


def _needs_translation(answer: str, speakers: set[str]) -> bool:
    """Catch copied non-Latin passages in local answers; known speaker names may stay as-is.
    Latin-script languages rely on the English instruction, as do cloud answers."""
    for speaker in sorted(speakers, key=len, reverse=True):
        if speaker:
            answer = answer.replace(speaker, "")
    return not _says_none(answer) and any(
        char.isalpha() and "LATIN" not in unicodedata.name(char, "") for char in answer
    )


def translation_messages(answer: str) -> Messages:
    """Translate a local model's copied foreign passages without re-summarizing the answer."""
    return [
        {
            "role": "system",
            "content": (
                "You translate text into English. Return only the English translation. "
                "Translate all non-English passages, including text inside quotation marks. "
                "Keep existing English, Markdown structure, names, speaker labels, numbers and "
                "timestamps. Do not summarize, add facts, explain or comment."
            ),
        },
        {"role": "user", "content": f"Translate the following text into English:\n\n{answer}"},
    ]


def _system(language: str, room: bool) -> str:
    """The system prompt of every summary call: the answer's language, and who 'Me' is."""
    owner = "the owner is one of the numbered speakers in the room" if room else "'Me' is the owner"
    return (
        f"You summarise meeting transcripts. Lines are '[HH:MM:SS] Speaker: text'; {owner}. "
        f"{_language_rule(language)} "
        "A different language alone does not make the transcription unclear. "
        "A speaker label that is a name is that person's name: use it as written. "
        "'Speaker N' means the name is not known: keep that label and do not guess a name. "
        "Use only facts from the input; do not invent names, dates or tasks."
    )


def build_messages(
    task: str, text: str, language: str, part: str = "", room: bool = False
) -> Messages:
    """Chat messages for ``task`` ("notes", "summary" or "actions") in ``language``.
    ``room``: a room session whose mic speakers are numbered, so no line is 'Me'."""
    what = "meeting transcript" + (f" (part {part})" if part else "")
    if task == "notes":
        ask = (
            f"Write concise bullet-point notes of this {what}: key points, decisions, and every "
            "task with who will do it and when, if said. Keep the [HH:MM:SS] time of each "
            "decision and task."
        )
    elif task == "summary":
        ask = f"Summarise this {what} in 3-6 sentences: topic, key points and decisions."
    else:
        ask = (
            f"List every task that someone in this {what} was asked to do or promised to do. "
            "One line per task: '- <who>: <task>', where <who> is the name if said, else the "
            "speaker label, and add the deadline if one is said. "
            f"Write {NONE_MARK} only if there is no task at all."
        )
    return [
        {"role": "system", "content": _system(language, room)},
        {"role": "user", "content": f"{ask}\n\n{_language_rule(language)}\n\n---\n{text}\n---"},
    ]


def _reduce(
    lines: list[str], generate: Generator, language: str, max_tokens: int, room: bool = False
) -> str:
    """Map step: replace the text by chunk notes until it fits in one chunk."""
    chunks = chunk_lines(lines)
    for _ in range(MAX_ROUNDS):
        if len(chunks) <= 1:
            break
        n = len(chunks)
        notes = [
            generate(build_messages("notes", c, language, f"{i} of {n}", room), max_tokens)
            for i, c in enumerate(chunks, 1)
        ]
        chunks = chunk_lines(notes)
    if len(chunks) > 1 or (chunks and len(chunks[0]) > CHUNK_CHARS):
        log.debug("summary notes still %d chunks after %d rounds; cut", len(chunks), MAX_ROUNDS)
    return chunks[0][:CHUNK_CHARS] if chunks else ""


def action_items(answer: str) -> list[str]:
    items = []
    for line in answer.splitlines():
        line = line.strip()
        if line[:1] in "-*•" and line[1:].strip():
            items.append(line[1:].strip())
        elif line[:1].isdigit() and line.lstrip("0123456789")[:1] in ".)":
            items.append(line.lstrip("0123456789")[1:].strip())
    return [i for i in items if i and not _says_none(i)]


def _says_none(item: str) -> bool:
    """True if the bullet only says there is no task ("None.", "**NONE**", "Нет.", "אין.")."""
    return "".join(ch for ch in item if ch.isalnum()).casefold() in NONE_WORDS


def summarize(
    segments: list[Segment], generate: Generator, max_tokens: int = 400, room: bool = False
) -> tuple[str, str, list[str]]:
    """(language, summary, action items) of a transcript. ``room``: the session started as a
    room session; if its mic speakers were numbered (no 'Me' line), the prompts say so."""
    language = OUTPUT_LANGUAGE
    room = room and not any(s.speaker == "Me" for s in segments)
    text = _reduce(timed_transcript_lines(segments), generate, language, max_tokens, room)
    if not text:
        return language, "", []
    summary = generate(build_messages("summary", text, language, room=room), max_tokens).strip()
    items = action_items(generate(build_messages("actions", text, language, room=room), max_tokens))
    return language, summary, items


def transcript_fingerprint(segments: list[dict]) -> str:
    """Hash of each transcript.json segment's start, end and text (speaker labels excluded)."""
    h = hashlib.sha256()
    for seg in segments:
        h.update(f"{seg.get('start')}\x1f{seg.get('end')}\x1f{seg.get('text')}\x1e".encode())
    return h.hexdigest()


def format_summary(language: str, summary: str, items: list[str], model: str) -> str:
    title, actions, none = HEADINGS.get(language, HEADINGS["en"])

    def line(text: str) -> str:  # right-to-left text in an isolate, as in transcript.md
        return f"{RLI}{text}{PDI}" if is_rtl(language, text) else text

    out = [f"# {title}", "", line(summary or none), "", f"## {actions}", ""]
    out += [f"- {line(i)}" for i in items] or [line(none)]
    out += ["", f"_Generated on this computer by {Path(model).name}; it can be wrong._"]
    return "\n".join(out) + "\n"


def section_messages(
    heading: str,
    instruction: str,
    text: str,
    language: str,
    room: bool = False,
    prompt: str = DEFAULT_SUMMARY_PROMPT,
) -> Messages:
    """Chat messages for one section of a summary template: that section's content only, under
    the rules of ``prompt`` (summary.prompt, the same for every summary)."""
    ask = (
        f"Write only the '{heading}' part of a summary of this meeting transcript, without a "
        f"heading. {instruction or 'Summarise what the meeting says about it.'} "
        f"Write {NONE_MARK} if the transcript has nothing for it."
    )
    system = " ".join(part for part in (_system(language, room), prompt.strip()) if part)
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": f"{ask}\n\n{_language_rule(language)}\n\n---\n{text}\n---"},
    ]


def summarize_sections(
    segments: list[Segment],
    generate: Generator,
    sections: tuple[tuple[str, str], ...],
    max_tokens: int = 400,
    room: bool = False,
    prompt: str = DEFAULT_SUMMARY_PROMPT,
) -> tuple[str, list[tuple[str, str]]]:
    """(language, [(heading, answer)]) for a summary template: the notes pass of ``summarize`` on
    the timestamped lines, then one call per section on the reduced text, with ``prompt`` in each
    call's system message. An empty transcript needs no call."""
    language = OUTPUT_LANGUAGE
    room = room and not any(s.speaker == "Me" for s in segments)
    text = _reduce(timed_transcript_lines(segments), generate, language, max_tokens, room)
    answers = []
    for heading, instruction in sections:
        answer = ""
        if text:
            messages = section_messages(heading, instruction, text, language, room, prompt)
            answer = generate(messages, max_tokens)
        answers.append((heading, answer))
    return language, answers


_LIST_MARK = re.compile(r"(?:[-*+]|\d{1,3}[.)])\s+")


def _section_lines(language: str, answer: str, none: str) -> list[str]:
    """The lines of one answer: the model's own headings dropped, NONE (or nothing) as the
    language's "none", and a right-to-left line isolated as in transcript.md with its list mark
    kept outside the isolate, so Markdown still sees a list."""
    lines = [s for s in (raw.strip() for raw in answer.splitlines()) if s and not s.startswith("#")]
    if not lines or _says_none(" ".join(lines)):
        lines = [none]
    out = []
    for line in lines:
        mark = _LIST_MARK.match(line)
        head, text = (line[: mark.end()], line[mark.end() :]) if mark else ("", line)
        out.append(head + (f"{RLI}{text}{PDI}" if is_rtl(language, text) else text))
    return out


def format_sections(
    language: str, sections: list[tuple[str, str]], model: str, title: str = ""
) -> str:
    """summary.md for a template: its title, then each section as ``##`` with the model's answer
    under it, then the note that it was made on this computer."""
    default_title, _, none = HEADINGS.get(language, HEADINGS["en"])
    out = [f"# {title or default_title}", ""]
    for heading, answer in sections:
        out += [f"## {heading}", "", *_section_lines(language, answer, none), ""]
    out.append(f"_Generated on this computer by {Path(model).name}; it can be wrong._")
    return "\n".join(out) + "\n"


def timed_transcript_lines(segments: list[Segment]) -> list[str]:
    """``transcript_lines`` with each paragraph's start time first ("[00:01:23] Me: ..."), in the
    format of transcript.md, so an answer can say when a decision was made."""
    return [f"[{fmt_hms(p.start)}] {p.speaker}: {p.text}" for p in paragraphs(segments) if p.text]


def cloud_messages(
    prompt: str,
    text: str,
    language: str,
    room: bool = False,
    sections: tuple[tuple[str, str], ...] = (),
    part: str = "",
) -> Messages:
    """Messages of one cloud call: the system text (the answer's language, Markdown headings),
    then the prompt, the template's sections if any, and the text between --- lines."""
    ask = prompt
    if sections:
        listed = "\n".join(f"- {h}: {i or 'what the meeting says about it'}" for h, i in sections)
        ask += f"\n\nUse exactly these sections, in this order, each as a '## ' heading:\n{listed}"
    if part:
        ask += f"\n\n(This is {part} of the transcript.)"
    system = f"{_system(language, room)} Answer in Markdown with ## headings."
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": f"{ask}\n\n{_language_rule(language)}\n\n---\n{text}\n---"},
    ]


def cloud_answer(
    segments: list[Segment],
    call: Generator,
    prompt: str,
    budget: int,
    template: SummaryTemplate,
    room: bool = False,
) -> tuple[str, str]:
    """(language, Markdown answer) of a cloud summary: one call on the timestamped transcript, or
    past CLOUD_SINGLE_CALL_CHARS one call per part (with the same prompt) and one on the parts'
    answers. An empty transcript sends nothing: the answer is ""."""
    language = OUTPUT_LANGUAGE
    room = room and not any(s.speaker == "Me" for s in segments)
    sections = template.sections
    lines = timed_transcript_lines(segments)
    if not lines:
        return language, ""

    def ask(text: str, part: str = "") -> str:
        messages = cloud_messages(prompt, text, language, room, sections, part)
        return strip_thinking(call(messages, budget))

    text = "\n".join(lines)
    if len(text) <= CLOUD_SINGLE_CALL_CHARS:
        answer = ask(text)
    else:
        parts = chunk_lines(lines, CLOUD_PART_CHARS)
        notes = [ask(p, f"part {i} of {len(parts)}") for i, p in enumerate(parts, 1)]
        answer = ask(
            "The answers for consecutive parts of the transcript, in order:\n\n"
            + "\n\n".join(notes)
        )
    if not answer:
        raise SummaryUnavailable("the cloud model returned no answer")
    return language, answer


def format_cloud(language: str, answer: str, model: str, label: str, title: str = "") -> str:
    """summary.md of a cloud answer: the title, the model's Markdown as it came (its ## headings
    kept; a right-to-left line isolated, its heading or list mark outside, as in the sections),
    and a note that it was written in the cloud. Nothing said gives "None.", as elsewhere."""
    default_title, _, none = HEADINGS.get(language, HEADINGS["en"])
    out = [f"# {title or default_title}", ""]
    for raw in (answer or none).splitlines():
        line = raw.rstrip()
        mark = _MARK_HEADING_OR_LIST.match(line)
        head, text = (line[: mark.end()], line[mark.end() :]) if mark else ("", line)
        rtl = bool(text.strip()) and is_rtl(language, text)
        out.append(head + (f"{RLI}{text}{PDI}" if rtl else text))
    out += ["", f"_Generated in the cloud by {model} ({label}); it can be wrong._"]
    return "\n".join(out) + "\n"


def summarize_session(
    directory: Path,
    cfg: Config,
    generate: Generator | None = None,
    on_download: Callable[[str], None] | None = None,
    before_call: Callable[[], None] | None = None,
) -> Path:
    """Write ``summary.md`` for the final transcript in ``directory``; returns its path.
    Raises SummaryUnavailable if no model can run (nothing is written then). Without
    ``generate``, the routed model (summary_model) is loaded on first use and freed when done,
    so only one summary model is ever in memory; ``on_download(model)`` runs before its
    one-time download. A routed model that can't be downloaded or loaded falls back once to
    ``summary.model``. ``before_call`` runs before each model call. With a cloud provider the
    answer comes from summary_cloud (one request per summary, no local fallback)."""
    directory = Path(directory)
    data = json.loads((directory / JSON_NAME).read_text(encoding="utf-8"))
    segments = [Segment(**s) for s in data.get("segments", [])]
    settings = copy.copy(cfg.summary)  # one snapshot: the UI may reload the config meanwhile
    cloud = settings.provider in CLOUD_LABELS
    if cloud:
        model = resolve_cloud_model(settings.provider, settings.cloud_model)
    else:
        model = summary_model(cfg, segments)
    template = load_template(settings.template)  # empty or unusable: the built-in sections
    try:
        room = SessionInfo.load(directory).started_as_room
    except Exception as e:  # noqa: BLE001 - only a hint for the prompt
        log.debug("no session.json for the summary prompt (%s)", type(e).__name__)
        room = False
    t0 = time.monotonic()

    topic = ""

    def run(gen: Generator, name: str) -> tuple[str, str, str]:
        """(language, summary.md text, what the log says was written), made by model ``name``."""
        nonlocal segments, topic

        def invoke(messages: Messages, max_tokens: int) -> str:
            if before_call is not None:
                before_call()
            return gen(messages, max_tokens)

        if cfg.transcription.names_from_transcript:
            segments = _name_speakers(directory, segments, invoke, cfg, cloud)
        speakers = {s.speaker for s in segments}

        def call(messages: Messages, max_tokens: int) -> str:
            answer = invoke(messages, max_tokens)
            if not cloud and _needs_translation(answer, speakers):
                answer = invoke(translation_messages(answer), max_tokens)
                if not answer.strip() or _says_none(answer):
                    raise SummaryUnavailable("the local model returned no English translation")
            return answer

        if cloud:
            label = CLOUD_LABELS[settings.provider]
            log.info(
                "summary of %s: sending its transcript to %s (%s)", directory.name, label, name
            )
            budget = max(settings.max_tokens, CLOUD_ANSWER_TOKENS)
            language, answer = cloud_answer(segments, call, settings.prompt, budget, template, room)
            if settings.rename_folder:
                from .summary_topic import cloud_section, from_answer

                heading = template.sections[0][0]
                topic = from_answer(heading, cloud_section(answer, heading), speakers)
            title = template.title
            return language, format_cloud(language, answer, name, label, title), "a cloud answer"
        language, answers = summarize_sections(
            segments, call, template.sections, cfg.summary.max_tokens, room, settings.prompt
        )
        if settings.rename_folder and answers:
            from .summary_topic import from_answer

            heading, answer = answers[0]
            topic = from_answer(heading, answer, speakers)
        text = format_sections(language, answers, name, template.title)
        return language, text, f"{len(answers)} section(s)"

    def run_model(name: str) -> tuple[str, str, str]:
        notice = on_download
        hook = None if notice is None else lambda: notice(name)
        owned = create_generator(name, cfg.transcription.allow_unpinned_models, hook, before_call)
        try:  # the real model, freed again after this session
            return run(owned, name)
        finally:
            owned.close()

    def run_cloud() -> tuple[str, str, str]:
        gen: Any
        if settings.provider in ("claude-code", "codex", "grok"):
            from . import summary_cli  # a signed-in coding CLI instead of an API key

            gen = summary_cli.CliGenerator(
                settings.provider,
                settings.cloud_model,
                settings.reasoning_effort,
                private=[cfg.output_dir, directory],  # the transcripts: never readable
            )
        else:
            from . import summary_cloud  # only a cloud provider imports the network code

            gen = summary_cloud.CloudGenerator(
                settings.provider, settings.cloud_model, settings.reasoning_effort
            )
        try:  # no local fallback: a failure raises SummaryUnavailable (the queue shows it)
            return run(gen, gen.model_name)
        finally:
            gen.close()

    if generate is not None:
        language, text, written = run(generate, model)
    elif cloud:
        language, text, written = run_cloud()
    else:
        try:
            language, text, written = run_model(model)
        except ModelUnavailable:
            if model == cfg.summary.model:
                raise
            log.info("summary model %s unavailable; using %s", model, cfg.summary.model)
            model = cfg.summary.model
            language, text, written = run_model(model)
    with contextlib.suppress(OSError):  # an old fingerprint must not sit next to a new summary
        (directory / SOURCE_NAME).unlink(missing_ok=True)
    path = atomic_write(directory / SUMMARY_NAME, text)
    with contextlib.suppress(OSError):  # no fingerprint: export falls back to the mtime rule
        atomic_write(directory / SOURCE_NAME, transcript_fingerprint(data.get("segments", [])))
    log.info(
        "summary of %s written: %s, %s, in %.1fs",
        directory.name,
        written,
        language,
        time.monotonic() - t0,
    )
    if settings.rename_folder and cfg.summary.rename_folder:
        from .topic_folder import after_summary

        clear_pending(directory)  # completed before the move, including if the app exits now
        path = after_summary(directory, cfg, topic) / SUMMARY_NAME
    return path


def _name_speakers(
    directory: Path,
    segments: list[Segment],
    generate: Generator,
    cfg: Config,
    cloud: bool,
) -> list[Segment]:
    """Before a summary: the summary model reads who is who from the conversation, and the
    checked names (speaker_names) are written into every transcript format, so the summary and
    the transcript agree. Optional: any failure keeps the labels and the summary still runs."""
    from dataclasses import replace

    from . import names, speaker_names

    try:
        mapping = speaker_names.infer_names(
            segments,
            generate,
            max_chars=speaker_names.CLOUD_CHARS if cloud else speaker_names.LOCAL_CHARS,
            max_tokens=max(cfg.summary.max_tokens, CLOUD_ANSWER_TOKENS if cloud else 400),
        )
        if mapping:
            mapping = names.apply_names(
                directory,
                mapping,
                checked_on=segments,
                sync_voices=cfg.transcription.speaker_names,
            )
    except SummaryUnavailable:
        raise  # e.g. a rejected cloud key: the summary would fail the same way
    except Exception as e:  # noqa: BLE001 - optional: keep the labels
        log.warning("speaker names for %s unavailable (%s)", directory.name, type(e).__name__)
        return segments
    if not mapping:
        return segments
    log.info(
        "summary of %s: %d speaker name(s) from the conversation", directory.name, len(mapping)
    )
    return [replace(s, speaker=mapping.get(s.speaker, s.speaker)) for s in segments]


def mark_pending(directory: Path) -> None:
    """Note that ``directory`` still needs (a fresh) summary.md. Never recreates a deleted
    folder; never raises."""
    with contextlib.suppress(OSError):
        (Path(directory) / PENDING_MARKER).touch()


def clear_pending(directory: Path) -> None:
    try:
        (Path(directory) / PENDING_MARKER).unlink(missing_ok=True)
    except OSError:
        log.warning("could not clear the summary marker of %s", Path(directory).name)


def pending_summaries(output_dir: Path) -> list[Path]:
    """Transcribed session folders whose summary is still owed, oldest first (discarded and
    not yet transcribed ones are skipped: the latter get one after their transcription)."""
    out = []
    for marker in sorted(Path(output_dir).glob(f"*/*/{PENDING_MARKER}")):
        d = marker.parent
        if (d / SessionInfo.DISCARD_MARKER).exists() or not (d / JSON_NAME).exists():
            continue
        try:
            if SessionInfo.load(d).transcribed:
                out.append(d)
        except Exception:  # noqa: BLE001 - unreadable session.json: nothing to summarise
            log.warning("skipping unreadable session %s", d.name)
    return out


def mlx_lm_available() -> bool:
    return (
        sys.platform == "darwin"
        and platform.machine() == "arm64"
        and importlib.util.find_spec("mlx_lm") is not None
    )


def create_generator(
    model: str,
    allow_unpinned: bool = False,
    on_download: Callable[[], None] | None = None,
    pause: Callable[[], None] | None = None,
) -> ModelGenerator:
    """The summary model's generator on this machine: mlx-lm on Apple silicon, else the CPU
    one (ONNX Runtime, summary_cpu.py, imported only here). With neither, MlxGenerator,
    whose load() says why summaries can't run. ``pause`` goes to the CPU generator only, which
    runs it before each token (MLX waits between model calls instead)."""
    if not mlx_lm_available():
        from . import summary_cpu

        if summary_cpu.cpu_available():
            return summary_cpu.CpuGenerator(model, allow_unpinned, on_download, pause)
    return MlxGenerator(model, allow_unpinned, on_download)


def _template_reads_thinking_flag(tokenizer: Any) -> bool:
    """Whether the chat template reads ``enable_thinking`` (Qwen3.5's does, Qwen2.5's doesn't).
    Unlike ``has_thinking``, this doesn't depend on the mlx-lm version."""
    template = getattr(tokenizer, "chat_template", None)
    return isinstance(template, str) and "enable_thinking" in template


class MlxGenerator:
    """The summary LLM through mlx-lm. Loaded on first use and used from one thread (the
    summary thread). gpu.MLX_LOCK is held for each prompt's prefill (~1-2 s per chunk) and then
    for one generated token at a time, so Whisper can interleave."""

    def __init__(
        self,
        model: str,
        allow_unpinned: bool = False,
        on_download: Callable[[], None] | None = None,
    ) -> None:
        self.model_name = model
        self.allow_unpinned = allow_unpinned
        self.on_download = on_download
        self._model: Any = None
        self._tokenizer: Any = None

    def load(self) -> None:
        if not mlx_lm_available():
            raise SummaryUnavailable("local summaries need Apple silicon with mlx-lm")
        from .gpu import MLX_LOCK, local_model_path

        try:
            path = local_model_path(self.model_name, self.allow_unpinned, self.on_download)
        except Exception as e:  # noqa: BLE001 - offline, unpinned, broken cache
            log.info("summary model %s unavailable: %s", self.model_name, type(e).__name__)
            raise ModelUnavailable("the summary model is not on disk or can't be loaded") from e
        from mlx_lm import load  # pyright: ignore[reportMissingImports]

        try:
            with MLX_LOCK:
                self._model, self._tokenizer = load(path)[:2]
        except Exception as e:  # noqa: BLE001 - e.g. a model type this mlx-lm doesn't know
            log.info("summary model %s failed to load: %s", self.model_name, type(e).__name__)
            raise ModelUnavailable("this mlx-lm can't load the summary model") from e
        thinks = getattr(self._tokenizer, "has_thinking", None)  # see __call__
        if thinks is None:
            log.warning("this mlx-lm doesn't say whether %s is a thinking model", self.model_name)
        log.debug("summary model %s thinks: %s", self.model_name, thinks)

    def __call__(self, messages: Messages, max_tokens: int) -> str:
        if self._model is None:
            self.load()
        from mlx_lm import stream_generate  # pyright: ignore[reportMissingImports]
        from mlx_lm.sample_utils import (  # pyright: ignore[reportMissingImports]
            make_logits_processors,
        )

        from .gpu import MLX_LOCK

        model: Any = self._model
        tokenizer: Any = self._tokenizer

        def generate(think: bool | None, budget: int) -> str:
            kw = {} if think is None else {"enable_thinking": think}
            prompt = tokenizer.apply_chat_template(messages, add_generation_prompt=True, **kw)
            steps = stream_generate(
                model,
                tokenizer,
                prompt,
                max_tokens=budget,
                prefill_step_size=PREFILL_STEP,
                logits_processors=make_logits_processors(repetition_penalty=1.1),
            )
            out = []
            while True:
                with MLX_LOCK:  # the prefill, then one token at a time
                    step = next(steps, None)
                if step is None:
                    return "".join(out)
                out.append(step.text)

        # A thinking model answers with thinking off: mlx-lm's TokenizerWrapper.has_thinking
        # (Qwen3.5) or a chat template that reads enable_thinking (Qwen3.5's does). Without the
        # flag the template's default turns thinking on, so a missing has_thinking (another
        # mlx-lm) must not be enough to lose it. Qwen2.5's template reads no flag: its prompt is
        # unchanged. Thought markers are stripped either way.
        thinking = getattr(tokenizer, "has_thinking", False) is True
        think = False if thinking or _template_reads_thinking_flag(tokenizer) else None
        markers = THOUGHT_MARKERS
        start, end = getattr(tokenizer, "think_start", None), getattr(tokenizer, "think_end", None)
        if thinking and isinstance(start, str) and isinstance(end, str):
            markers = (*markers, (start, end))
        return strip_thinking(generate(think, max_tokens), markers)

    def close(self) -> None:
        """Free the model, so its 1-3 GB don't stay resident between sessions."""
        if self._model is None:
            return
        self._model = self._tokenizer = None
        gc.collect()
        import mlx.core as mx  # pyright: ignore[reportMissingImports]

        from .gpu import MLX_LOCK

        with MLX_LOCK:
            clear = getattr(mx, "clear_cache", None) or mx.metal.clear_cache
            clear()


class SummaryQueue:
    """Summarises finished sessions one at a time on a daemon ``summary`` thread.

    It never competes with a recording for the GPU: while ``busy()`` is true (the engine is
    recording or asking) it waits before a session and between model calls. ``notify(title,
    message)`` gets a one-time notice per skip reason and before the model's first download.
    ``on_done(directory, written, announce)`` runs on the summary thread after a completed or
    skipped job. A missing key calls ``needs_key`` after releasing the queued slot instead,
    preserving the announce flag for the retry after sign-in.
    ``written``: its summary.md was written. ``announce``: it was submitted with
    ``announce=True``, a summary the user asked for. That flag is read when the job ends, under
    the queue's lock, so a request made while the job is queued or running is never lost.
    """

    def __init__(
        self,
        cfg: Config,
        notify: Callable[[str, str], None] | None = None,
        busy: Callable[[], bool] | None = None,
        generate: Generator | None = None,
        poll_s: float = 1.0,
        needs_key: Callable[[str, Path], None] | None = None,
        on_done: Callable[[Path, bool, bool], None] | None = None,
        on_move: Callable[[Path, Path], None] | None = None,
    ) -> None:
        self.cfg = cfg
        self.needs_key = needs_key or (lambda provider, directory: None)
        self.notify = notify or (lambda title, message: None)
        self.busy = busy or (lambda: False)
        self.generate = generate
        self.poll_s = poll_s
        self.on_move = on_move
        self.on_done = on_done or (lambda directory, written, announce: None)
        self._q: queue.Queue[tuple[Path, Path]] = queue.Queue()
        self._skipped: set[str] = set()
        self._queued: set[Path] = set()  # queued or running (resolved): never twice at once
        self._announce: set[Path] = set()  # queued or running and asked for: under _queued_lock
        self._queued_lock = threading.Lock()
        threading.Thread(target=self._loop, name="summary", daemon=True).start()

    def submit(self, directory: Path, announce: bool = False) -> None:
        directory = Path(directory)
        if announce and not directory.is_dir():
            with contextlib.suppress(OSError, ValueError):
                directory = SessionInfo.locate(directory)
        mark_pending(directory)  # removed when done; startup re-queues it if we quit first
        key = directory.resolve()
        with self._queued_lock:
            if announce:  # read when the job ends (see _loop): a late request still counts
                self._announce.add(key)
            if key in self._queued:
                return
            self._queued.add(key)
        self._q.put((key, directory))

    def join(self) -> None:
        self._q.join()

    def _wait_idle(self) -> None:
        while self.busy():
            time.sleep(self.poll_s)

    def _job(self, directory: Path) -> Path:
        return summarize_session(  # reads cfg now: a config reload may have changed the model
            directory,
            self.cfg,
            self.generate,
            on_download=lambda model: self.notify("Summary model", download_notice(model)),
            before_call=self._wait_idle,  # a recording started: pause between model calls
        )

    def _loop(self) -> None:
        while True:
            key, directory = self._q.get()
            written = redirected = False
            waiting_for_key = None
            try:
                self._wait_idle()
                if not directory.exists():
                    with self._queued_lock:
                        requested = key in self._announce
                    if not requested:
                        continue
                    try:
                        self.submit(SessionInfo.locate(directory), announce=True)
                        redirected = True  # the current key owns its marker and notification
                    except (OSError, ValueError):
                        pass  # deleted or ambiguous
                    continue
                if (directory / SessionInfo.DISCARD_MARKER).exists():
                    clear_pending(directory)
                    continue  # discarded: purge_discarded_sessions deletes it
                source = directory
                directory = self._job(directory).parent
                clear_pending(directory)
                written = True
                if self.on_move and directory != source:
                    try:
                        self.on_move(source, directory)
                    except Exception as e:  # noqa: BLE001 - the summary is already written
                        log.warning("could not refresh a moved meeting (%s)", type(e).__name__)
            except NeedsKey as e:  # keep the summary owed until a key is saved
                log.info("summary of %s waits for a %s key", directory.name, e.provider)
                waiting_for_key = e.provider
            except SummaryUnavailable as e:
                clear_pending(directory)  # no model here: retrying at every start won't help
                log.info("summary of %s skipped: %s", directory.name, e)
                if str(e) not in self._skipped:
                    self._skipped.add(str(e))
                    self.notify("Summary skipped", str(e))
            except Exception as e:  # noqa: BLE001 - never kill the thread
                # the type only: a model error could quote the transcript
                log.error("summary of %s failed: %s", directory.name, type(e).__name__)
                clear_pending(directory)  # e.g. a broken transcript: don't retry every start
            finally:
                with self._queued_lock:
                    self._queued.discard(key)
                    announce = key in self._announce
                    if waiting_for_key is None:
                        self._announce.discard(key)
                try:  # before task_done: join() also waits for the callback
                    if waiting_for_key is not None:
                        self.needs_key(waiting_for_key, directory)
                    elif not redirected:
                        self.on_done(directory, written, announce)
                except Exception as e:  # noqa: BLE001 - a callback must never kill the thread
                    log.error("summary callback failed: %s", type(e).__name__)
                self._q.task_done()
