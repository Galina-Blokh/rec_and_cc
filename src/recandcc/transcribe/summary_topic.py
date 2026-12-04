"""Select a short filename topic from the first raw summary answer, before Markdown formatting."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Collection

_ALLOWED = {"topic", "summary", "updates by person"}
_WORD = re.compile(r"[^\W_]+")
_BULLET = re.compile(r"^(\s*)(?:[-*+]|\d+[.)])\s+(.+)$")
_LABEL = re.compile(r"^(?:\*{2}[^*]+\*{2}\s*[:–—-]|[^\W\d_]+(?: +[^\W\d_]+){0,2}:)\s*")
_NONE = {"none", "nothing", "нет", "ничего", "אין"}


def words(text: str) -> list[str]:
    clean = "".join(
        c for c in unicodedata.normalize("NFC", text) if not unicodedata.category(c).startswith("M")
    )
    return _WORD.findall(re.sub(r"(?<=\w)['’](?=\w)", "", clean))


def cloud_section(answer: str, first_heading: str) -> str:
    """Only the configured first section, bounded by the next top-level heading."""
    found = False
    lines = []
    for line in answer.splitlines():
        if heading := re.match(r"^#{1,2}\s+(.+)", line.strip()):
            if found:
                break
            title = re.sub(r"^\d+[.)]\s*", "", heading[1].replace("**", "")).rstrip(":").strip()
            found = line.lstrip().startswith("## ") and title.casefold() == first_heading.casefold()
        elif found and not line.lstrip().startswith("#"):
            lines.append(line)
    return "\n".join(lines)


def from_answer(heading: str, answer: str, speakers: Collection[str]) -> str:
    heading = heading.casefold()
    if heading not in _ALLOWED:
        return ""
    labels = sorted({*speakers, "Me", "Others"}, key=len, reverse=True)
    known = {w.casefold() for label in labels for w in words(label)}
    lines = [line for line in answer.splitlines() if line.strip()]
    for i, line in enumerate(lines):
        bullet = _BULLET.match(line)
        if heading == "updates by person":
            if not bullet:
                continue
            child = _BULLET.match(lines[i + 1]) if i + 1 < len(lines) else None
            if child and len(child[1]) > len(bullet[1]):
                continue
        text = (bullet[2] if bullet else line).strip()
        if text.startswith("#"):
            continue
        text = re.sub(r"\[?\b\d{1,2}:\d{2}(?::\d{2})?\b\]?", "", text).strip()
        text = _LABEL.sub("", text).strip(" *")
        for label in labels:
            if re.match(rf"^{re.escape(label)}(?:\W|$)", text, re.I):
                text = text[len(label) :].lstrip(" :*–—-")
                break
        tokens = words(re.split(r"[,;.—(]", text, maxsplit=1)[0])[:6]
        if tokens and (
            "".join(tokens).casefold() in _NONE
            or tokens[0].casefold() in {"no", "not", "none"}
            or text.casefold().startswith("n/a")
        ):
            continue
        if len(tokens) < 2 or all(w.casefold() in known for w in tokens):
            continue
        if heading == "updates by person" and (
            all(w.istitle() for w in tokens)
            or re.fullmatch(r"Speaker\s+\d+", " ".join(tokens), re.I)
        ):
            continue
        return "-".join(tokens)
    return ""
