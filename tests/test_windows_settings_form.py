"""Win32 Settings resource layout and field values on every CI OS.

Stories: US-30.
"""

import re
import struct
import sys

import pytest

from recandcc.config import Config
from recandcc.settings_window import _changed, snapshot
from recandcc.ui import settings_form as form
from recandcc.ui.settings_form import Control


@pytest.fixture
def shown(tmp_path):
    cfg = Config()
    cfg.output_dir = tmp_path / "Not created"
    return snapshot(cfg)


def test_native_fields_are_labelled_and_keyboard_reachable(shown):
    items = form.form_items(shown)
    assert any(
        item.kind == form.BUTTON and item.style & 7 == 7 and "none = any" in item.text
        for item in items
    )
    mnemonics = [m.casefold() for item in items for m in re.findall(r"&(.)", item.text)]
    assert len(mnemonics) == len(set(mnemonics))
    for index, item in enumerate(items):
        if item.id < 0:
            continue
        assert item.style & form.TABSTOP
        if item.kind in (form.EDIT, form.COMBO):
            assert items[index - 1].kind == form.STATIC and "&" in items[index - 1].text
        if item.id == Control.HOTKEY:
            assert item.style & form.READONLY
        if item.id == Control.SAVE:
            assert item.style & 0xF == 1  # default push button
    assert {i.id for i in items if i.id >= 0} == set(Control)


def test_template_has_aligned_native_controls_and_unicode_text(shown):
    shown["hotkey"] = "\uffffCtrl+é"
    blob = form.dialog_template(shown, "Segoe UI", 9)
    items = form.form_items(shown)
    assert struct.unpack_from("<IIH4h", blob) == (0x80C808C0, 0, len(items), 0, 0, 268, 251)
    header = b"\0" * 4 + "RecAndCC Settings\0".encode("utf-16-le")
    header += struct.pack("<H", 9) + "Segoe UI\0".encode("utf-16-le")
    pos = struct.calcsize("<IIH4h") + len(header)
    assert blob[18:pos] == header
    for item in items:
        pos += -pos % 4
        style, _, x, y, width, height, cid, prefix, cls = struct.unpack_from("<II4hHHH", blob, pos)
        assert style & 0x50000000 == 0x50000000
        if item.kind == form.STATIC or item.id in {
            Control.BROWSE,
            Control.EN,
            Control.KEEP,
            Control.SAVE,
        }:
            assert style & form.GROUP
        assert (x, y, width, height) == (item.x, item.y, item.width, item.height)
        assert (cid, prefix, cls) == (item.id & 0xFFFF, 0xFFFF, item.kind)
        pos += struct.calcsize("<II4hHHH")
        encoded = (item.text.replace("\uffff", "�") + "\0").encode("utf-16-le") + b"\0\0"
        assert blob[pos : pos + len(encoded)] == encoded
        pos += len(encoded)
    assert pos == len(blob)


def test_untouched_defaults_and_custom_options_emit_no_changes(shown):
    shown.update(languages=["de", "he", "en"], model="local custom model")
    checked = {Control.KEEP, Control.LIVE, Control.CAPTIONS, Control.HE, Control.EN}
    values = form.saved_values(
        shown, 1, form.model_choices(shown).index(shown["model"]), shown["output_dir"], checked
    )
    assert not {k for k, v in values.items() if _changed(k, shown[k], v)}
    assert any("de" in item.text for item in form.form_items(shown))
    assert not ({"hotkey", "models"} & values.keys())


def test_custom_languages_preserved_and_new_folder_is_only_validated(shown, tmp_path):
    shown["languages"] = ["de", "ru"]
    target = tmp_path / "Тест חדש"
    values = form.saved_values(shown, 2, 0, f'  "{target}"  ', {Control.NAMES})
    assert values["output_dir"] == str(target) and not target.exists()
    assert values["mode"] == "auto" and values["languages"] == ["de"]
    assert values["speaker_names"] and not values["keep_audio"]


@pytest.mark.parametrize("path", ["", '"  "', "relative", "C:relative"])
def test_invalid_folder_does_not_save(shown, path):
    with pytest.raises(ValueError, match="output_dir"):
        form.saved_values(shown, 1, 0, path, set())


@pytest.mark.parametrize(
    "client,available,expected",
    [
        ((800, 900), (1200, 1000), 18),
        ((800, 1200), (900, 800), 12),
        ((1200, 800), (900, 900), 13),
        ((100, 100), (2, 2), 1),
    ],
)
def test_large_text_fits_both_dimensions(client, available, expected):
    assert form.fitting_points(18, client, available) == expected


@pytest.mark.parametrize("mode,model", [(-1, 0), (3, 0), (1, -1), (1, 500)])
def test_missing_combobox_selection(shown, mode, model):
    with pytest.raises(ValueError, match="Choose"):
        form.saved_values(shown, mode, model, shown["output_dir"], set())


def test_unchanged_folder_preserves_spelling_and_legacy_relative_value(shown):
    for original in (shown["output_dir"], "old-relative-folder"):
        shown["output_dir"] = original
        for spelling in (original.upper(), original + "\\", f'"{original}"'):
            assert form.saved_values(shown, 1, 0, spelling, set())["output_dir"] == original


@pytest.mark.skipif(sys.platform != "win32", reason="Windows user profile expansion")
def test_home_alias_and_unknown_user(shown, tmp_path, monkeypatch):
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.setenv("USERNAME", "renamed-profile")
    shown["output_dir"] = str(tmp_path / "output")
    assert form.saved_values(shown, 1, 0, r"~\output", set())["output_dir"] == shown["output_dir"]
    with pytest.raises(ValueError, match="output_dir"):
        form.saved_values(shown, 1, 0, r"~nonexistent-user\output", set())
