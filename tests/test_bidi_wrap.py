"""Wrapping long right-to-left captions before reordering for Tk.

Stories: US-29.
"""

from __future__ import annotations

import unicodedata

from recandcc.ui.bidi import wrap_logical
from recandcc.ui.captions import CaptionLine, tk_parts

W = "שלום"  # shalom
SENT = f"{W} {W} hello {W} 3.5 {W} {W} 1,000 {W} {W} {W}"


def _line(text: str) -> CaptionLine:
    return CaptionLine(0.0, "Others", text, "he")


def test_wraps_at_words_and_keeps_order():
    lines = wrap_logical(SENT, 16)
    assert len(lines) > 2 and " ".join(lines) == SENT
    assert all(len(x) <= 16 for x in lines)


def test_numbers_and_english_never_split():
    lines = wrap_logical(SENT, 11)
    words = [w for x in lines for w in x.split()]
    assert words == SENT.split()


def test_each_visual_line_is_reordering_of_its_slice():
    parts = tk_parts(_line(SENT), 20)
    logical = wrap_logical(SENT, 20 - len("  Others"))
    visual = [p for p, lab in parts if not lab and p != "\n"]
    assert visual == [c if c.isascii() else f"\u202b{c}\u202c" for c in logical]
    assert parts[1] == ("  Others", True)  # label on the first line only
    assert sum(1 for _, lab in parts if lab) == 1
    assert [p for p, _ in parts].count("\n") == len(logical) - 1


def test_ltr_unchanged_and_no_wrap_without_width():
    assert tk_parts(CaptionLine(0.0, "Me", "Hello team", ""), 3) == [
        ("Me\t", True),
        ("Hello team", False),
    ]
    assert tk_parts(_line(SENT)) == [(f"\u202b{SENT}\u202c", False), ("  Others", True)]


def test_long_word_hard_split():
    lines = wrap_logical("x" * 25 + " ab", 10)
    assert lines == ["x" * 10, "x" * 10, "x" * 5 + " ab"]


def test_untrusted_direction_controls_removed_before_measurement_and_wrapping():
    measured = []

    def measure(value):
        measured.append(value)
        return len(value)

    parts = tk_parts(_line(f"{W}\u200f \u202c{W} \u2067{W}\u2069 \u202e{W}"), 17, measure)
    assert measured and not any(unicodedata.category(c) == "Cf" for s in measured for c in s)
    assert parts == [
        (f"\u202b{W} {W}\u202c", False),
        ("  Others", True),
        ("\n", False),
        (f"\u202b{W} {W}\u202c", False),
    ]


def test_hard_split_code_keeps_each_piece_in_logical_order():
    parts = tk_parts(_line(f"{W} ABC-1234"), len("  Others") + 4)
    shown = [p for p, label in parts if not label and p != "\n"]
    assert shown == [f"\u202b{W}\u202c", "ABC-", "1234"]


def test_ltr_continuations_do_not_inherit_the_previous_lines_embedding():
    prefix = " ".join([W, W, W])
    for suffix in ("café-", "it’s fine.", "Привет!", "—…", "\u200f\u061c123."):
        body = suffix.lstrip("\u200f\u061c")
        width = len("  Others") + len(prefix)
        parts = tk_parts(_line(f"{prefix} {suffix}"), width)
        assert parts == [
            (f"\u202b{prefix}\u202c", False),
            ("  Others", True),
            ("\n", False),
            (body, False),
        ]


def test_hard_split_accented_identifier_keeps_trailing_hyphen():
    parts = tk_parts(_line(f"{W} café-123"), len("  Others") + 5)
    assert [p for p, lab in parts if not lab and p != "\n"] == [f"\u202b{W}\u202c", "café-", "123"]


def test_direction_filter_preserves_joiners_and_soft_hyphens():
    body = f"{W} 👩\u200d💻 soft\u00adhyphen"
    assert tk_parts(_line(f"\u061c{body}\u2069"))[0] == (f"\u202b{body}\u202c", False)


def test_text_area_width_uses_real_padding_and_margins():
    from recandcc.ui.captions import text_area_width

    assert text_area_width(760, 10, 0, 0, 10) == 730
    assert text_area_width(760, 10, 2, 1, 10) == 724
    assert text_area_width(1, 10, 0, 0, 10) is None  # unmapped widget


def test_whitespace_collapses_and_marks_drop():
    assert wrap_logical(f"{W}‏   {W}\n{W}", 100) == [f"{W}\u200f {W} {W}"]


def test_geometry_width_fallback_for_a_withdrawn_window():
    from recandcc.ui.captions import geometry_width

    assert geometry_width("760x190+100+200") == 760
    assert geometry_width("640x480") == 640
    assert geometry_width("1x1+0+0") == 1
    assert geometry_width("") == 0


def test_hard_split_keeps_nikud_with_its_letter():
    word = "שָׁ" * 6  # three marks per letter-ish; marks must not start a line
    lines = wrap_logical(word, 4)
    assert "".join(lines) == word
    assert all(not unicodedata.combining(x[0]) for x in lines)


def test_brackets_preserved_for_native_layout_per_wrapped_line():
    parts = tk_parts(_line(f"({W} {W}) {W} {W}"), 14)
    shown = [p for p, lab in parts if not lab and p != "\n"]
    assert any(")" in x or "(" in x for x in shown)
    assert all(not any(ord(c) < 32 for c in x) for x in shown)


def test_label_measured_with_its_own_font():
    parts = tk_parts(_line(SENT), 40, len, lambda s: len(s) * 5)
    assert sum(1 for p, _ in parts if p == "\n") >= 1
    assert parts[1] == ("  Others", True)


def test_english_and_digit_only_chunk_keeps_order_and_stays_in_the_rtl_line():
    text = f"{W} {W} {W} hello 2024-05-01 3.5 {W}"
    parts = tk_parts(_line(text), 24)
    shown = [p for p, lab in parts if not lab and p != "\n"]
    logical = wrap_logical(text, 24 - len("  Others"))
    only_ltr = [c for c in logical if not any("֐" <= ch <= "׿" for ch in c)]
    assert only_ltr  # the sample really has a chunk without Hebrew
    for c in only_ltr:
        assert c in shown
    assert "hello 2024-05-01" in shown
    # every piece, including that chunk, is inserted as text of the rtl paragraph: the caller
    # tags all pieces of an RTL line with "rtl" (right-justified), so nothing here is a label
    assert [lab for _, lab in parts].count(True) == 1
