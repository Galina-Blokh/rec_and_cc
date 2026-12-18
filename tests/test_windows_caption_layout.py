"""Measure synthetic speaker placement on a private, non-input Windows desktop.

Stories: US-11, US-19, US-29.
"""

import ctypes as ct
import gc
import json
import os
import re
import secrets
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest


@pytest.mark.slow
@pytest.mark.skipif(
    sys.platform != "win32" or os.environ.get("RECANDCC_TEST_CAPTION_LAYOUT") != "1",
    reason="set RECANDCC_TEST_CAPTION_LAYOUT=1 on a Windows desktop with Tk",
)
def test_windows_caption_layout(tmp_path, record_property):
    env = os.environ.copy()
    for name in ("LOCAL_APPDATA", "APPDATA", "PERSONAL"):
        env[f"WIN_PD_OVERRIDE_{name}"] = str(tmp_path)
    try:
        result = subprocess.run(
            [sys.executable, "-I", "-B", Path(__file__).resolve()],
            cwd=tmp_path,
            env=env,
            capture_output=True,
            timeout=30,
        )
    except subprocess.TimeoutExpired:
        pytest.fail("Caption worker timed out", pytrace=False)
    if result.returncode:
        # Keep machine paths and raw Tk errors out of the diagnostic.
        lines = re.findall(rb'test_windows_caption_layout.py", line (\d+)', result.stderr)
        pytest.fail(f"Caption worker exited {result.returncode} at lines {list(map(int, lines))}")
    metrics = json.loads(result.stdout)
    assert len(metrics["cases"]) == 8
    for key, value in metrics.items():
        record_property(key, value)


def _api(lib, name, result, *args):
    fn = getattr(lib, name)
    fn.restype, fn.argtypes = result, args
    return fn


def _run():
    from ctypes import wintypes as w

    from recandcc.models import Segment
    from recandcc.ui.tray import TkCaptions

    user = ct.WinDLL("user32")
    gdi = ct.WinDLL("gdi32")
    ptr, handle, dword, boolean = ct.c_void_p, w.HANDLE, w.DWORD, w.BOOL
    create = _api(user, "CreateDesktopW", handle, w.LPCWSTR, w.LPCWSTR, ptr, dword, dword, ptr)
    attach = _api(user, "SetThreadDesktop", boolean, handle)
    current = _api(user, "GetThreadDesktop", handle, dword)
    active = _api(user, "OpenInputDesktop", handle, dword, boolean, dword)
    info = _api(user, "GetUserObjectInformationW", boolean, handle, ct.c_int, ptr, dword, ptr)
    close = _api(user, "CloseDesktop", boolean, handle)
    owner = _api(user, "GetWindowThreadProcessId", dword, w.HWND, ct.POINTER(dword))
    draw = _api(user, "PrintWindow", boolean, w.HWND, w.HDC, w.UINT)
    dc_new = _api(gdi, "CreateCompatibleDC", w.HDC, w.HDC)
    bitmap_new = _api(
        gdi, "CreateDIBSection", ptr, w.HDC, ptr, w.UINT, ct.POINTER(ptr), handle, dword
    )
    select = _api(gdi, "SelectObject", ptr, w.HDC, ptr)
    free = _api(gdi, "DeleteObject", boolean, ptr)
    dc_free = _api(gdi, "DeleteDC", boolean, w.HDC)
    flush = _api(gdi, "GdiFlush", boolean)
    private = "CaptionTest" + secrets.token_hex(16)

    def name(desk):
        buf = ct.create_unicode_buffer(256)
        assert desk and info(desk, 2, buf, ct.sizeof(buf), ct.byref(dword()))
        return buf.value

    def verify():
        assert name(current(threading.get_native_id())) == private
        live = active(0, False, 1)
        assert live
        try:
            assert name(live) != private
        finally:
            assert close(live)

    class TestPanel(TkCaptions):
        def _run(self):
            assert attach(desktop)
            verify()
            try:
                super()._run()
            finally:
                # Collect Tk callback cycles on the interpreter's owner thread.
                gc.collect()

    def pixels(widget, width):
        widget.update_idletasks()
        assert widget.winfo_class() == "Text" and widget.winfo_viewable()
        assert (widget.winfo_width(), widget.winfo_height()) == (width, 190)
        hwnd = widget.winfo_id()
        pid = dword()
        header = struct.pack("<IiiHHIIiiII", 40, width, -190, 1, 32, 0, 0, 0, 0, 0, 0)
        bits = ptr()
        dc = dc_new(None)
        assert dc
        bitmap = old = None
        try:
            bitmap = bitmap_new(dc, header, 0, ct.byref(bits), None, 0)
            assert bitmap and bits.value
            old = select(dc, bitmap)
            assert old and old != ptr(-1).value
            verify()
            assert hwnd and owner(hwnd, ct.byref(pid)) == threading.get_native_id()
            assert pid.value == os.getpid()
            assert draw(hwnd, dc, 3) and flush()  # Client only, including full content.
            raw = ct.string_at(bits, width * 190 * 4)
            return np.frombuffer(raw, np.uint8).reshape(190, width, 4)[:, :, 2::-1]
        finally:
            if old and old != ptr(-1).value:
                select(dc, old)
            if bitmap:
                free(bitmap)
            dc_free(dc)

    panel = TestPanel()
    cases = []
    metrics = {"cases": cases}
    samples = [("he", "שלום ABC-123 Test 09:30!"), ("en", "ABC-123 שלום Test 09:30!")]
    pending = iter((lang, phrase, repeat) for lang, phrase in samples for repeat in (1, 8))

    def play():
        lang, phrase, repeat = next(pending)
        segment = Segment(0, 1, " ".join([phrase] * repeat), "Others", lang)
        panel.post("show", "QA", True)
        panel.post("append", [segment])
        panel.post("prompt", measure, "", lang, repeat)

    def measure(root, _, lang, repeat):
        def failed(*error):
            sys.excepthook(*error)
            root.destroy()

        root.report_callback_exception = failed
        (window,) = root.winfo_children()
        (widget,) = window.winfo_children()
        metrics["tk"] = str(root.tk.call("info", "patchlevel"))

        def resize(width):
            window.geometry(f"{width}x190")
            root.after(200, inspect, width)

        def inspect(width):
            widget.yview_moveto(0)
            cases.append(_measure(widget, lambda: pixels(widget, width), lang, repeat, width))
            if width == 760:
                resize(380)
            elif len(cases) < 8:
                play()
            else:
                root.destroy()

        resize(760)

    # READOBJECTS, CREATEWINDOW, CREATEMENU and WRITEOBJECTS. Never switch input desktops.
    desktop = create(private, None, None, 0, 1 | 2 | 4 | 128, None)
    assert desktop
    try:
        play()
        panel._thread.join(20)
        assert not panel._thread.is_alive() and not panel._failed and len(cases) == 8
        return metrics
    finally:
        for _ in range(20):
            if close(desktop):
                break
            time.sleep(0.025)
        else:
            raise RuntimeError("Private desktop still in use")


def _measure(widget, pixels, lang, repeat, width):
    # Remove one colour at a time. Font, text and geometry stay fixed even at glyph edges.
    full = pixels()
    top, height = widget.dlineinfo("1.0")[1:4:2]
    (lines,) = widget.count("1.0", "end", "displaylines")
    rows = slice(top, top + height)
    fg, bg = widget.cget("fg"), widget.cget("bg")
    tag = widget.tag_cget("Others", "foreground")
    widget.tag_configure("Others", foreground=bg)
    label = (pixels() != full).any(2)
    widget.tag_configure("Others", foreground=tag)
    widget.configure(fg=bg)
    body = (pixels() != full).any(2)
    widget.configure(fg=fg)
    assert np.array_equal(pixels(), full)
    assert not (label & body).any() and label[rows].sum() == label.sum()
    assert label.sum() >= 20 and body[rows].sum() >= 50
    if repeat == 1 and width == 760:
        assert lines == 1
    if repeat > 1:
        assert lines > 1 and body[top + height :].any()
    left, right = (body, label) if lang == "he" else (label, body)
    gap = int(np.where(right[rows])[1].min() - np.where(left[rows])[1].max() - 1)
    assert gap > 0
    # Report how many body pixels the earlier blue threshold would call a speaker.
    blue = np.max(abs(full.astype(np.int16) - [133, 189, 255]), axis=2) < 22
    return [width, int(lang == "he"), repeat, lines, gap, int((blue & body)[rows].sum())]


if __name__ == "__main__":
    if (
        not __debug__
        or sys.platform != "win32"
        or os.environ.get("RECANDCC_TEST_CAPTION_LAYOUT") != "1"
    ):
        sys.exit(2)
    sys.stdout.write(json.dumps(_run()))
