"""Run the Windows Ask dialog through its real Tk loop in an isolated process.

Run with uv run python scripts/check_windows_ask.py. No audio devices are opened.
"""

import gc
import sys
import threading
import time
from types import SimpleNamespace


def main() -> None:
    from recandcc.config import Config
    from recandcc.models import TriggerKind
    from recandcc.ui.tray import PROMPT_BUTTONS, TkCaptions, TrayApp

    ui = TkCaptions()
    app = TrayApp.__new__(TrayApp)
    app.cfg = Config()
    app.cfg.detection.ask_timeout_s = 5
    state = SimpleNamespace(prompt_id=None)
    answers = []
    app.ctrl = SimpleNamespace(
        engine=SimpleNamespace(
            state=state, respond=lambda choice, pid: answers.append((pid, choice))
        )
    )
    buttons = dict(PROMPT_BUTTONS)
    outcomes = [*buttons, "close", "superseded", "timeout"] * 5
    done = threading.Event()
    errors = []

    def guard(callback):
        def run():
            try:
                callback()
            except Exception as exc:
                errors.append(exc)
                done.set()

        return run

    def exercise(root, _app, _kind, _id):
        def step(i):
            if i == len(outcomes):
                done.set()
                return
            outcome = outcomes[i]
            state.prompt_id = i
            prior = set(root.winfo_children())
            app._prompt_window(root, "test", TriggerKind.MEDIA, i)
            (window,) = set(root.winfo_children()) - prior
            window.withdraw()
            if outcome in buttons:
                widgets = [w for row in window.winfo_children() for w in row.winfo_children()]
                button = next(w for w in widgets if w.cget("text") == outcome)
                button.invoke()
            elif outcome == "close":
                window.tk.call(window.protocol("WM_DELETE_WINDOW"))
            elif outcome == "superseded":
                state.prompt_id = i + 1

            def verify():
                if window.winfo_exists():
                    raise AssertionError(f"{outcome}: window stayed open")
                replies = [answer for pid, answer in answers if pid == i]
                if replies != ([buttons[outcome]] if outcome in buttons else []):
                    raise AssertionError(f"{outcome}: unexpected response")
                if outcome == "timeout":
                    ui.post("show", "", i % 2 == 0)
                root.after(10, guard(lambda: step(i + 1)))

            delay = {"superseded": 800, "timeout": 5800}.get(outcome, 30)
            root.after(delay, guard(verify))

        guard(lambda: step(0))()

    ui.post("prompt", exercise, "", TriggerKind.MEDIA, 0)
    deadline = time.monotonic() + 70
    while not done.wait(0.12):
        gc.collect()
        if time.monotonic() > deadline:
            raise TimeoutError("Windows Tk stress run timed out")
    if errors:
        raise errors[0]
    if len(answers) != 15:
        raise AssertionError("unexpected number of answers")
    sys.stdout.write("Windows Ask: 30 prompt outcomes passed\n")


if __name__ == "__main__":
    if sys.platform != "win32":
        raise SystemExit("Requires Windows and Tk")
    main()
