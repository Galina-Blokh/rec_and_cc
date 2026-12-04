"""Private NVDA scratchpad plugin. Compare trusted test controls without logging utterances."""

import ctypes
import json
import os
from pathlib import Path

import api
import core
import globalPluginHandler
import winUser
from speech.extensions import pre_speech

# Each group is one required flag. Every alternative is fixed by this acceptance check.
CASES = {
    "mode": (("when audio is detected",), ("combo box", "combobox"), ("ask",)),
    "folder": (("transcripts folder",), ("edit",), ("recandcc",)),
    "russian": (("russian",), ("check box", "checkbox"), (" checked ",)),
    "shortcut": (("global shortcut",), ("edit",), ("f11",)),
    "error": (("absolute",), ("folder",), ("dialog", "recandcc settings")),
}


class GlobalPlugin(globalPluginHandler.GlobalPlugin):
    def __init__(self):
        super().__init__()
        self.root = Path(os.environ["RCC_READER_QA"])
        self.spec = None
        self.flags = self.sent = 0
        pre_speech.register(self.observe)
        (self.root / "ready").touch()
        self.timer = core.callLater(60, self.poll)

    def poll(self):
        try:
            path = self.root / "request.json"
            if path.exists():
                spec = json.loads(path.read_bytes())
                if spec != self.spec:
                    self.spec, self.flags, self.sent = spec, 0, -1
                if self.flags != self.sent:
                    tmp = self.root / "reply.tmp"
                    tmp.write_text(json.dumps([spec["seq"], self.flags]), encoding="ascii")
                    tmp.replace(self.root / "reply.json")
                    self.sent = self.flags
        finally:
            self.timer = core.callLater(60, self.poll)

    def observe(self, speechSequence=None, **kwargs):
        spec = self.spec
        if not spec or not speechSequence:
            return
        focus = api.getFocusObject()
        if not focus or getattr(focus, "processID", None) != spec["pid"]:
            return
        hwnd = getattr(focus, "windowHandle", 0)
        if not hwnd or winUser.getAncestor(hwnd, winUser.GA_ROOT) != spec["root"]:
            return
        info = winUser.getGUIThreadInfo(winUser.getWindowThreadProcessID(hwnd)[1])
        if (
            not info.hwndFocus
            or ctypes.windll.user32.GetDlgCtrlID(info.hwndFocus) != spec["control"]
        ):
            return
        words = " ".join(" ".join(x for x in speechSequence if isinstance(x, str)).lower().split())
        words = " " + words.replace("-", " ").replace("not checked", "unchecked") + " "
        for i, alternatives in enumerate(CASES[spec["case"]]):
            if any(word in words for word in alternatives):
                self.flags |= 1 << i

    def terminate(self):
        self.timer.Stop()
        pre_speech.unregister(self.observe)
        super().terminate()
