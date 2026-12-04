"""Windows Settings fields and a standard Win32 dialog template, in dialog units."""

from __future__ import annotations

import ntpath
import struct
from dataclasses import dataclass
from enum import IntEnum

from ..config import validate_settings


class Control(IntEnum):
    SAVE = 1  # IDOK
    CANCEL = 2  # IDCANCEL
    MODE = 100
    FOLDER = 101
    BROWSE = 102
    EN = 103
    RU = 104
    HE = 105
    KEEP = 106
    LIVE = 107
    CAPTIONS = 108
    NAMES = 109
    MODEL = 110
    HOTKEY = 111


class MissingSelection(ValueError):
    def __init__(self, control: Control, message: str):
        super().__init__(message)
        self.control = control


MODES = (("off", "Off"), ("ask", "Ask"), ("auto", "Record automatically"))
LANGUAGES = {Control.EN: "en", Control.RU: "ru", Control.HE: "he"}
TOGGLES = {
    Control.KEEP: "keep_audio",
    Control.LIVE: "live",
    Control.CAPTIONS: "live_captions",
    Control.NAMES: "speaker_names",
}

# Standard dialog classes (DLGITEMTEMPLATE class ordinals) and control styles.
BUTTON, EDIT, STATIC, COMBO = 0x80, 0x81, 0x82, 0x85
TABSTOP = 0x10000
GROUP = 0x20000  # WS_GROUP limits arrow-key navigation to related controls
CHECK = TABSTOP | 3  # BS_AUTOCHECKBOX
CHOICE = TABSTOP | 0x200003  # WS_VSCROLL | CBS_DROPDOWNLIST
FIELD = TABSTOP | 0x800080  # WS_BORDER | ES_AUTOHSCROLL
READONLY = 0x800


@dataclass(frozen=True)
class Item:
    kind: int
    id: int
    text: str
    x: int
    y: int
    width: int
    height: int
    style: int = 0


def model_choices(shown: dict) -> list[str]:
    """An existing custom model is visible and can be left alone."""
    choices = list(shown["models"])
    if shown["model"] and shown["model"] not in choices:
        choices.append(shown["model"])
    return choices


def form_items(shown: dict) -> list[Item]:
    """The label immediately before each edit/list supplies its native accessible name."""
    c = Control
    extras = [code for code in shown["languages"] if code not in LANGUAGES.values()]
    language_hint = (
        "Also selected: " + ", ".join(extras)
        if extras
        else "No languages selected means any language."
    )
    return [
        Item(STATIC, -1, "&When audio is detected", 9, 10, 103, 10),
        Item(COMBO, c.MODE, "", 115, 7, 144, 75, CHOICE),
        Item(STATIC, -1, "Transcripts &folder", 9, 32, 96, 10),
        Item(EDIT, c.FOLDER, shown["output_dir"], 9, 44, 200, 14, FIELD),
        Item(BUTTON, c.BROWSE, "&Browse…", 213, 43, 46, 16, TABSTOP),
        Item(BUTTON, -1, "Transcription languages (none = any)", 5, 62, 256, 49, GROUP | 7),
        Item(BUTTON, c.EN, "&English", 9, 78, 71, 13, CHECK),
        Item(BUTTON, c.RU, "&Russian", 86, 78, 71, 13, CHECK),
        Item(BUTTON, c.HE, "&Hebrew", 163, 78, 71, 13, CHECK),
        Item(STATIC, -1, language_hint, 9, 94, 250, 16),
        Item(BUTTON, c.KEEP, "&Keep audio after transcribing", 9, 115, 250, 13, CHECK),
        Item(BUTTON, c.LIVE, "Transcribe &live while recording", 9, 131, 250, 13, CHECK),
        Item(
            BUTTON,
            c.CAPTIONS,
            "Show live ca&ptions (needs live transcription)",
            9,
            147,
            250,
            13,
            CHECK,
        ),
        Item(
            BUTTON, c.NAMES, "Remember speakers’ &voices on this computer", 9, 163, 250, 13, CHECK
        ),
        Item(STATIC, -1, "Whisper &model (next app start)", 9, 184, 113, 10),
        Item(COMBO, c.MODEL, "", 125, 181, 134, 100, CHOICE),
        Item(STATIC, -1, "Global sh&ortcut (read-only)", 9, 205, 113, 10),
        Item(EDIT, c.HOTKEY, shown["hotkey"] or "Off", 125, 202, 134, 14, FIELD | READONLY),
        Item(BUTTON, c.SAVE, "&Save", 151, 227, 51, 16, TABSTOP | 1),  # BS_DEFPUSHBUTTON
        Item(BUTTON, c.CANCEL, "&Cancel", 207, 227, 52, 16, TABSTOP),
    ]


def _wide(text: str) -> bytes:
    # Win32 reserves NUL for the terminator and a leading U+FFFF for an ordinal.
    return (text.replace("\0", "�").replace("\uffff", "�") + "\0").encode("utf-16-le", "replace")


def fitting_points(points: int, client: tuple[int, int], available: tuple[int, int]) -> int:
    """Keep the chosen font when it fits, or reduce it against the tighter dimension."""
    width, height = client
    if width <= 0 or height <= 0:
        return points
    free_width, free_height = available
    return max(1, min(points, points * free_width // width, points * free_height // height))


def dialog_template(shown: dict, font: str, points: int) -> bytes:
    """Pack Microsoft's DLGTEMPLATE / DLGITEMTEMPLATE, including DWORD alignment."""
    items = form_items(shown)
    # WS_POPUP | WS_CAPTION | WS_SYSMENU | DS_CENTER | DS_SETFONT | DS_MODALFRAME
    buf = bytearray(struct.pack("<IIH4h", 0x80C808C0, 0, len(items), 0, 0, 268, 251))
    buf += b"\0" * 4 + _wide("RecAndCC Settings") + struct.pack("<H", points) + _wide(font)
    for item in items:
        buf += b"\0" * (-len(buf) % 4)
        style = 0x50000000 | item.style  # WS_CHILD | WS_VISIBLE
        if item.kind == STATIC or item.id in {
            Control.BROWSE,
            Control.EN,
            Control.KEEP,
            Control.SAVE,
        }:
            style |= GROUP
        buf += struct.pack(
            "<II4hHHH",
            style,
            0,
            item.x,
            item.y,
            item.width,
            item.height,
            item.id & 0xFFFF,
            0xFFFF,
            item.kind,
        )
        buf += _wide(item.text) + b"\0\0"  # no creation data
    return bytes(buf)


def saved_values(shown: dict, mode: int, model: int, folder: str, checked: set[Control]) -> dict:
    """Return form values for shared change detection and validation; never touch disk."""
    cleaned = folder.strip()
    if len(cleaned) >= 2 and cleaned[0] == cleaned[-1] == '"':
        cleaned = cleaned[1:-1].strip()
    # A case-only edit, a trailing backslash or a home alias must not overwrite a hand edit.
    if _path_key(cleaned) == _path_key(shown["output_dir"]):
        cleaned = shown["output_dir"]
    else:
        try:
            validate_settings({"output_dir": cleaned})
        except RuntimeError as error:  # pathlib cannot resolve this ~user on the current machine
            raise ValueError("output_dir must be an absolute path") from error
    langs = [code for control, code in LANGUAGES.items() if control in checked]
    langs.extend(code for code in shown["languages"] if code not in LANGUAGES.values())
    if not 0 <= mode < len(MODES):
        raise MissingSelection(Control.MODE, "Choose a detection mode.")
    values: dict = {key: control in checked for control, key in TOGGLES.items()}
    values.update(mode=MODES[mode][0], output_dir=cleaned, languages=langs)
    choices = model_choices(shown)
    if choices:
        if not 0 <= model < len(choices):
            raise MissingSelection(Control.MODEL, "Choose a Whisper model.")
        values["model"] = choices[model]
    return values


def _path_key(path: str) -> str:
    return ntpath.normcase(ntpath.normpath(ntpath.expanduser(path)))
