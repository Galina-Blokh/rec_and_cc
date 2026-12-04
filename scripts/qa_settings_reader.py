"""Disposable hosted Windows acceptance. Only fixed stages, hashes and counts leave the VM."""

import configparser
import ctypes as ct
import json
import os
import shutil
import struct
import subprocess
import sys
import threading
import time
from ctypes import wintypes as wt
from pathlib import Path

U = ct.windll.user32
K = ct.windll.kernel32
K.CreateJobObjectW.restype = K.OpenJobObjectW.restype = wt.HANDLE


def check(ok, stage):
    if not ok:
        raise SystemExit(f"NVDA_CHECK failed={stage}")


def until(fn, stage, seconds=8):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if result := fn():
            return result
        time.sleep(0.04)
    raise SystemExit(f"NVDA_CHECK failed={stage}")


def owned_job(base):
    # Enrol this supervisor before launching anything. All descendants inherit the job.
    name = f"Local\\RecAndCCReader{os.getpid()}"
    job = wt.HANDLE(K.CreateJobObjectW(None, name))
    limits = ct.create_string_buffer(144)  # x64 JOBOBJECT_EXTENDED_LIMIT_INFORMATION
    ct.c_uint32.from_buffer(limits, 16).value = 0x2000  # BasicLimitInformation.LimitFlags
    check(ct.sizeof(wt.HANDLE) == 8 and K.SetInformationJobObject(job, 9, limits, 144), "job")
    check(K.AssignProcessToJobObject(job, wt.HANDLE(-1)), "job-assignment")
    keys = (
        "SystemRoot WINDIR SystemDrive PATH ProgramFiles ProgramData COMSPEC PROCESSOR_ARCHITECTURE"
    )
    env = {k: os.environ[k] for k in keys.split()}
    env.update(dict.fromkeys(("TEMP", "TMP", "APPDATA", "LOCALAPPDATA", "USERPROFILE"), str(base)))
    env.update(RCC_READER_QA=str(base), RCC_READER_JOB=name)
    cmd = [sys.executable, "-I", str(Path(__file__).resolve()), "journey"]
    # The OS closes the job handle when this supervisor exits, killing surviving descendants.
    return subprocess.run(cmd, env=env, timeout=240, check=False).returncode  # noqa: S603


PROFILE = {
    "general": dict(
        language="en",
        showWelcomeDialogAtStartup=False,
        saveConfigurationOnExit=False,
        playStartAndExitSounds=False,
    ),
    "speech": dict(synth="silence", symbolLevel=100),
    "update": dict(
        autoCheck=False, startupNotification=False, allowUsageStats=False, askedAllowUsageStats=True
    ),
    "addonStore": dict(automaticUpdates="disabled"),
    "braille": dict(display="noBraille"),
    "development": dict(enableScratchpadDir=True),
    "mouse": dict(enableMouseTracking=False),
    "presentation": dict(reportKeyboardShortcuts=False, reportObjectPositionInformation=False),
    "keyboard": dict(keyboardLayout="desktop", handleInjectedKeys=True, NVDAModifierKeys=4),
}


def focus(root, *, handle=False):
    # GUITHREADINFO begins with size, flags, active HWND and focused HWND.
    buf = ct.create_string_buffer(72)
    ct.c_uint32.from_buffer(buf).value = len(buf)
    thread = U.GetWindowThreadProcessId(wt.HWND(root), None)
    check(U.GetGUIThreadInfo(thread, buf), "thread-focus")
    window = wt.HWND(ct.c_void_p.from_buffer(buf, 16).value)
    return window if handle else U.GetDlgCtrlID(window)


def is_ours(root):
    pid = wt.DWORD()
    U.GetWindowThreadProcessId(wt.HWND(root), ct.byref(pid))
    return U.GetForegroundWindow() == root and pid.value == os.getpid()


def keys(root, *vks, action=None):
    check(is_ours(root), "foreground-lost")
    if 32 in vks or 13 in vks:
        check(action is not None and focus(root) == action, "action-focus")
    # x64 INPUT is 40 bytes; its KEYBDINPUT union starts at offset 8.
    events = [(vk, False) for vk in vks] + [(vk, True) for vk in reversed(vks)]
    buf = ct.create_string_buffer(len(events) * 40)
    for i, (vk, up) in enumerate(events):
        struct.pack_into("<I4xHHI", buf, i * 40, 1, vk, 0, int(vk in (45, 40)) | (int(up) << 1))
    check(U.SendInput(len(events), buf, 40) == len(events), "keyboard-send")


def report(base, root, cid, case):
    check(is_ours(root) and focus(root) == cid, "reader-target")
    seq = time.monotonic_ns()
    spec = {"pid": os.getpid(), "root": root, "control": cid, "case": case, "seq": seq}
    tmp = base / "request.tmp"
    tmp.write_text(json.dumps(spec), encoding="ascii")
    tmp.replace(base / f"request-{seq}.json")

    def flags():
        return [int(p.name.rsplit("-", 1)[1]) for p in base.glob(f"reply-{seq}-*")]

    until(flags, "reader-arm")
    for _ in range(3):
        time.sleep(1.1)  # Avoid NVDA's double-tap/spelling variant.
        keys(root, 45, 66 if case == "error" else 9)
        time.sleep(0.8)
        if 7 in flags():
            print(f"NVDA_CHECK {case} matched=3", flush=True)
            return
    raise SystemExit(f"NVDA_CHECK failed=missing-{case}-mask-{max(flags(), default=0)}")


def journey(base):
    from recandcc import settings_window
    from recandcc.config import CONFIG_PATH, LOG_DIR, Config
    from recandcc.ui.settings_form import Control as C

    check(Path(settings_window.__file__).resolve().is_relative_to(Path.cwd() / "src"), "import")
    job = wt.HANDLE(K.OpenJobObjectW(4, False, os.environ["RCC_READER_JOB"]))
    member = wt.BOOL()
    result = K.IsProcessInJob(wt.HANDLE(-1), job, ct.byref(member))
    check(job and result and member.value, "job-child")
    check(not CONFIG_PATH.exists() and not LOG_DIR.exists(), "fresh-profile")
    profile = base / "config"
    plugins = profile / "scratchpad" / "globalPlugins"
    plugins.mkdir(parents=True)
    shutil.copyfile(Path(__file__).with_name("qa_settings_observer.py"), plugins / "probe.py")
    ini = configparser.ConfigParser()
    ini.optionxform = str
    ini.read_dict(PROFILE)
    (base / "expected.json").write_text(json.dumps(PROFILE), encoding="ascii")
    with (profile / "nvda.ini").open("w", encoding="utf-8") as target:
        ini.write(target)
    exe = base / "$PLUGINSDIR" / "app" / "nvda.exe"
    subprocess.Popen(  # noqa: S603 - signed private reader, fixed switches, Job-owned
        [str(exe), "-c", str(profile), "--minimal", "--no-sr-flag", "--no-logging"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    flags = (base / "ready", base / "setup-failed")
    until(lambda: any(path.exists() for path in flags), "reader-startup", 45)
    check((base / "ready").exists(), "effective-reader-config")
    cfg = Config()
    cfg.output_dir = base / "RecAndCC-reader"
    cfg.hotkey = "Ctrl+Alt+F11"
    cfg.transcription.languages = ["en"]
    cfg.live_captions = cfg.transcription.live = True
    U.GetParent.restype = U.GetForegroundWindow.restype = U.GetWindow.restype = wt.HWND

    def exercise(save):
        result = []

        def edit():
            try:
                result.append(settings_window.run_settings(cfg, 120))
            except Exception:
                result.append(False)

        worker = threading.Thread(target=edit, daemon=True)
        worker.start()

        def hwnd():
            dialog = settings_window._dialog
            return dialog._hwnd if dialog and dialog._presented else 0

        root = until(hwnd, "dialog")
        if not U.SetForegroundWindow(wt.HWND(root)) and not is_ours(root):
            rect = wt.RECT()
            check(U.GetWindowRect(wt.HWND(root), ct.byref(rect)), "dialog-rect")
            pt = wt.POINT((rect.left + rect.right) // 2, rect.top + 12)
            U.WindowFromPoint.restype = wt.HWND
            check(U.WindowFromPoint(pt) == root and U.SetCursorPos(pt.x, pt.y), "safe-titlebar")
            U.mouse_event(2, 0, 0, 0, 0)
            U.mouse_event(4, 0, 0, 0, 0)
        until(lambda: is_ours(root), "dialog-foreground")

        def checked(cid):
            return bool(U.IsDlgButtonChecked(wt.HWND(root), cid))

        def tab_to(cid):
            for _ in range(18):
                before = focus(root)
                if before == cid:
                    return
                keys(root, 9)
                until(lambda old=before: focus(root) != old, "tab-motion", 2)
            raise SystemExit("NVDA_CHECK failed=tab-traversal")

        if not save:
            tab_to(C.KEEP)
            keys(root, 32, action=C.KEEP)
            until(lambda: checked(C.KEEP) != cfg.transcription.keep_audio, "edit-before-escape")
            start = time.monotonic()
            keys(root, 27)
            worker.join(3)
            check(time.monotonic() - start < 3.1, "escape-delay")
            check(result == [None] and not U.IsWindow(wt.HWND(root)), "escape")
            return
        tab_to(C.MODE)
        report(base, root, C.MODE, "mode")
        tab_to(C.FOLDER)
        report(base, root, C.FOLDER, "folder")
        U.SetDlgItemTextW(wt.HWND(root), C.FOLDER, "relative")
        keys(root, 18, 83)  # Alt+S
        box = until(
            lambda: h if (h := U.GetWindow(wt.HWND(root), 6)) and h != root else 0, "notice"
        )
        cls = ct.create_unicode_buffer(32)
        U.GetClassNameW(wt.HWND(box), cls, len(cls))
        check(cls.value == "#32770" and U.GetWindow(wt.HWND(box), 4) == root, "owned-notice")
        button = focus(box, handle=True)
        U.GetClassNameW(button, cls, len(cls))
        check(cls.value == "Button" and U.GetParent(button) == box, "notice-button")
        button_id = U.GetDlgCtrlID(button)
        report(base, box, button_id, "error")
        keys(box, 13, action=button_id)
        until(lambda: not U.IsWindow(wt.HWND(box)) and focus(root) == C.FOLDER, "notice-return")
        new_folder = str(base / "RecAndCC-saved")
        U.SetDlgItemTextW(wt.HWND(root), C.FOLDER, new_folder)
        tab_to(C.EN)
        keys(root, 40)
        until(lambda: focus(root) == C.RU, "language-navigation")
        keys(root, 32, action=C.RU)
        until(lambda: checked(C.RU), "language-toggle")
        report(base, root, C.RU, "russian")
        keys(root, 18, 77)
        until(lambda: focus(root) == C.MODEL, "model-mnemonic")
        tab_to(C.HOTKEY)
        report(base, root, C.HOTKEY, "shortcut")
        keys(root, 18, 83)
        worker.join(3)
        check(result == [{"languages": ["en", "ru"], "output_dir": new_folder}], "save")

    exercise(True)
    exercise(False)
    check(not CONFIG_PATH.exists() and not LOG_DIR.exists(), "profile-unchanged")
    print("NVDA_CHECK save=1 escape=1 interactive=1", flush=True)
    return 0


if __name__ == "__main__":
    try:
        if len(sys.argv) == 2 and sys.argv[1] == "journey":
            status = journey(Path(os.environ["RCC_READER_QA"]))
        else:
            hosted = os.getenv("RUNNER_ENVIRONMENT") == "github-hosted"
            check(hosted and os.getenv("GITHUB_ACTIONS") == "true", "hosted-only")
            check(U.OpenInputDesktop(0, False, 1), "interactive-input-desktop")
            status = owned_job(Path(os.environ["RUNNER_TEMP"]) / "settings-reader")
    except Exception as exc:
        print(f"NVDA_CHECK failed={type(exc).__name__}", flush=True)
        status = 1
    sys.exit(status)
