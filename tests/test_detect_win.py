"""Windows activity detection with fake pycaw / comtypes / winreg / psutil (runs anywhere).

Stories: US-01, US-04, US-17, US-18.
"""

from __future__ import annotations

import collections
import ntpath
import os
import sys
import threading
import types

import pytest

from recandcc.config import Config, DetectionConfig
from recandcc.detect import win
from recandcc.detect.win import WinActivityMonitor
from recandcc.engine import AppActivity, Engine, effective_mode, group_activity
from recandcc.models import AppTarget, AudioProcess, Mode, TriggerKind

OWN_EXE = r"C:\Python312\python.exe"


def proc(name: str, pid: int):
    return types.SimpleNamespace(pid=pid, name=lambda: name)


class FakeSession:
    def __init__(self, proc, state: int = 1):
        self._proc, self.State = proc, state

    @property
    def Process(self):
        if isinstance(self._proc, Exception):
            raise self._proc  # process vanished between enumeration and access
        return self._proc


class Key(dict):
    """An open registry key: the node itself, usable as a context manager."""

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class FakeWinreg(types.ModuleType):
    """Registry as nested dicts: dict values are subkeys, everything else is a value."""

    HKEY_CURRENT_USER = object()

    def __init__(self, tree: dict):
        super().__init__("winreg")
        self.tree = tree

    def OpenKey(self, parent, sub):
        node = self.tree if parent is self.HKEY_CURRENT_USER else parent
        for part in sub.split("\\"):
            if not isinstance(node.get(part), dict):
                raise FileNotFoundError(sub)
            node = node[part]
        return Key(node)

    def EnumKey(self, key, i):
        subs = [k for k, v in key.items() if isinstance(v, dict)]
        if i >= len(subs):
            raise OSError("no more items")
        return subs[i]

    def QueryValueEx(self, key, name):
        if name not in key or isinstance(key[name], dict):
            raise FileNotFoundError(name)
        return key[name], 11  # REG_QWORD


def mic_tree(packaged: dict, nonpackaged: dict) -> dict:
    node: dict = {"NonPackaged": nonpackaged, **packaged}
    for part in reversed(win._MIC_KEY.split("\\")):
        node = {part: node}
    return node


class FakeComtypes(types.ModuleType):
    """COM apartments are per thread: every CoInitialize needs a CoUninitialize there."""

    def __init__(self):
        super().__init__("comtypes")
        self.depth: collections.Counter = collections.Counter()
        self.inits, self.unbalanced, self.fail_uninit = 0, [], False

    def CoInitialize(self):
        self.inits += 1
        self.depth[threading.get_ident()] += 1

    def CoUninitialize(self):
        if self.fail_uninit:
            raise OSError("RPC_E_CHANGED_MODE")
        tid = threading.get_ident()
        if self.depth[tid] == 0:
            self.unbalanced.append(tid)
        self.depth[tid] -= 1

    def balanced(self) -> bool:
        return not self.unbalanced and not any(self.depth.values())


IN_USE = {"LastUsedTimeStart": 133_000_000, "LastUsedTimeStop": 0}
STOPPED = {"LastUsedTimeStart": 133_000_000, "LastUsedTimeStop": 133_000_500}


@pytest.fixture
def fakes(monkeypatch):
    """Install fake Windows modules; tests fill in sessions, registry and processes."""
    state = types.SimpleNamespace(sessions=[], procs=[], comtypes=FakeComtypes())
    pycaw = types.ModuleType("pycaw")
    pycaw_pycaw = types.ModuleType("pycaw.pycaw")
    pycaw_pycaw.AudioUtilities = types.SimpleNamespace(GetAllSessions=lambda: state.sessions)
    pycaw.pycaw = pycaw_pycaw
    psutil = types.ModuleType("psutil")

    def process_iter(attrs, ad_value="unset"):
        assert ad_value is None  # else protected processes yield AccessDenied in .info
        return iter(list(state.procs))

    psutil.process_iter = process_iter
    state.winreg = FakeWinreg(mic_tree({}, {}))

    monkeypatch.setitem(sys.modules, "comtypes", state.comtypes)
    monkeypatch.setitem(sys.modules, "pycaw", pycaw)
    monkeypatch.setitem(sys.modules, "pycaw.pycaw", pycaw_pycaw)
    monkeypatch.setitem(sys.modules, "psutil", psutil)
    monkeypatch.setitem(sys.modules, "winreg", state.winreg)
    return state


@pytest.fixture
def mon():
    m = WinActivityMonitor()
    m._own_exes = {ntpath.normcase(OWN_EXE)}  # sys.executable is a POSIX path on macOS CI
    return m


def by_name(procs):
    return {p.bundle_id: p for p in procs}


# ------------------------------------------------------------------ output sessions
def test_active_output_sessions_become_processes(fakes, mon):
    fakes.sessions = [
        FakeSession(proc("Zoom.exe", 101)),
        FakeSession(proc("Spotify.exe", 102), state=0),  # inactive: not playing
        FakeSession(None),  # system sounds session has no process
        FakeSession(proc("python.exe", os.getpid())),  # ourselves
        FakeSession(ProcessLookupError("gone")),  # vanished: skipped, rest still listed
        FakeSession(proc("chrome.exe", 103)),
    ]
    procs = by_name(mon.snapshot())
    assert set(procs) == {"zoom.exe", "chrome.exe"}
    assert procs["zoom.exe"] == AudioProcess(101, "zoom.exe", "Zoom.exe", False, True)


def test_observed_session_keeps_birth_when_input_joins(fakes, mon, monkeypatch):
    source = proc("Zoom.exe", 101)
    source.create_time = lambda: 12.5
    fakes.sessions = [FakeSession(source)]
    monkeypatch.setattr(mon, "_mic_users", lambda: [("zoom.exe", r"C:\App\Zoom.exe")])
    monkeypatch.setattr(mon, "_mic_owner", lambda *_: 101)
    observed = by_name(mon.snapshot())["zoom.exe"]
    assert observed.input_active and observed.output_active and observed.creation_time == 12.5


def test_consent_birth_needs_same_verified_executable(monkeypatch):
    app = types.SimpleNamespace(exe=lambda: r"C:\App\Zoom.exe", create_time=lambda: 7.0)
    monkeypatch.setitem(sys.modules, "psutil", types.SimpleNamespace(Process=lambda _: app))
    assert win._mic_birth(77, r"c:\app\ZOOM.EXE") == 7.0
    assert win._mic_birth(77, r"C:\Other\Zoom.exe") is None
    assert win._mic_birth(77, "MSTeams_8wekyb3d8bbwe") is None


def test_birth_evidence_survives_engine_grouping():
    p = AudioProcess(20, "browser.exe", "Browser", False, True, 11.0)
    observed = AppActivity("browser", "Browser", TriggerKind.MEDIA, [p, p]).target()
    assert observed == AppTarget(("browser",), (20,), ((20, 11.0),))


@pytest.mark.parametrize("excluded", ["off", "ignore"])
def test_teams_exclusion_covers_packaged_mic(fakes, mon, excluded):
    fakes.winreg.tree = mic_tree({"MSTeams_8wekyb3d8bbwe": IN_USE}, {})
    fakes.sessions = [FakeSession(proc("ms-teams.exe", 42)), FakeSession(proc("idle.exe", 43), 0)]
    det = DetectionConfig(mode=Mode.AUTO)
    if excluded == "off":
        det.app_modes["ms-teams"] = Mode.OFF
    else:
        det.ignore_apps = ["ms-teams"]
    apps = group_activity(mon.snapshot(), det)
    assert not [key for key, a in apps.items() if effective_mode(det, key, a.procs) != Mode.OFF]


@pytest.mark.parametrize("calls", [True, False])
def test_teams_groups_without_claiming_a_mic_pid(fakes, mon, calls):
    fakes.winreg.tree = mic_tree({"MsTeams_8WEKYB3D8BBWE": IN_USE}, {})
    render = proc("ms-teams.exe", 41)
    render.create_time = lambda: 7.5
    fakes.sessions = [FakeSession(render), FakeSession(proc("unrelated.exe", 42), 0)]
    fakes.procs = [types.SimpleNamespace(pid=43, info={"name": "msteams", "exe": None})]
    det = DetectionConfig()
    if not calls:
        det.call_apps = []
    key = "ms-teams" if calls else "ms-teams.exe"
    apps = group_activity(mon.snapshot(), det)
    assert list(apps) == [key]
    app = apps[key]
    assert app.kind == TriggerKind.CALL and app.name == "ms-teams.exe"
    assert app.target() == AppTarget((key,), (41,), ((41, 7.5),))
    assert sorted((p.pid, p.input_active, p.output_active) for p in app.procs) == [
        (0, True, False),
        (41, False, True),
    ]


def test_teams_alias_requires_exact_active_package(fakes, mon):
    fakes.winreg.tree = mic_tree({"MSTeams_other": IN_USE, "MSTeams_8wekyb3d8bbwe": STOPPED}, {})
    fakes.sessions = [FakeSession(proc("ms-teams.exe", 42))]
    observed = mon.snapshot()
    assert {p.bundle_id for p in observed} == {"msteams", "ms-teams.exe"}
    assert all(p.legacy_app_key is None for p in observed)


def test_teams_package_only_has_no_capture_identity(fakes, mon):
    fakes.winreg.tree = mic_tree({"MSTeams_8wekyb3d8bbwe": IN_USE}, {})
    fakes.procs = [types.SimpleNamespace(pid=55, info={"name": "msteams", "exe": None})]
    (mic,) = mon.snapshot()
    assert mic.legacy_app_key == "msteams"
    assert mic.pid == 0 and mic.creation_time is None
    app = group_activity([mic], DetectionConfig())["ms-teams"]
    assert app.target() == AppTarget(("ms-teams",))
    assert app.name == "ms-teams.exe"


@pytest.mark.parametrize("key", ["steam", "msteam", "msteams", "MSTEAMS"])
def test_teams_legacy_modes_are_exact_and_ignores_still_use_substrings(fakes, mon, key):
    fakes.winreg.tree = mic_tree({"MSTeams_8wekyb3d8bbwe": IN_USE}, {})
    fakes.sessions = [FakeSession(proc("ms-teams.exe", 42))]
    both = mon.snapshot()
    det = DetectionConfig(mode=Mode.AUTO, app_modes={key: Mode.OFF})
    app = group_activity(both, det)["ms-teams"]
    expected = Mode.OFF if key.lower() == "msteams" else Mode.AUTO
    assert effective_mode(det, app.key, app.procs) == expected
    det.ignore_apps = [key]
    render = group_activity(both, det)["ms-teams"]
    assert [p.pid for p in render.procs] == [42]
    assert effective_mode(det, render.key, render.procs) == Mode.AUTO


def test_pycaw_failure_still_reports_mic(fakes, mon, caplog):
    def boom():
        raise OSError("COM error")

    sys.modules["pycaw.pycaw"].AudioUtilities = types.SimpleNamespace(GetAllSessions=boom)
    fakes.winreg.tree = mic_tree({"MSTeams_8wekyb3d8bbwe": IN_USE}, {})
    procs = mon.snapshot()
    assert [(p.bundle_id, p.pid) for p in procs] == [("ms-teams.exe", 0)]
    assert "pycaw session enumeration failed" in caplog.text


# ------------------------------------------------------------------ microphone consent store
def test_mic_users_packaged_and_classic(fakes, mon):
    fakes.winreg.tree = mic_tree(
        {
            "MSTeams_8wekyb3d8bbwe": IN_USE,
            "Microsoft.WindowsCamera_8wekyb3d8bbwe": STOPPED,
            "Broken_123": {"LastUsedTimeStop": 0},  # missing value: treated as not in use
            "Never_123": {"LastUsedTimeStart": 0, "LastUsedTimeStop": 0},
        },
        {
            "C:#Program Files#Zoom#bin#Zoom.exe": IN_USE,
            "C:#Tools#old.exe": STOPPED,
        },
    )
    assert sorted(mon._mic_users()) == [
        ("msteams", "MSTeams_8wekyb3d8bbwe"),
        ("zoom.exe", r"C:\Program Files\Zoom\bin\Zoom.exe"),
    ]
    fakes.winreg.tree = {}  # consent store key absent
    assert mon._mic_users() == []


def test_mic_merges_with_output_and_skips_own_exe(fakes, mon):
    fakes.sessions = [FakeSession(proc("Zoom.exe", 101))]
    ns = types.SimpleNamespace
    fakes.procs = [
        ns(pid=555, info={"name": "Discord.exe", "exe": r"C:\Apps\Discord.exe"}),
        ns(pid=os.getpid(), info={"name": "python.exe", "exe": OWN_EXE}),
    ]
    fakes.winreg.tree = mic_tree(
        {},
        {
            "C:#Program Files#Zoom#bin#Zoom.exe": IN_USE,
            "C:#Apps#Discord.exe": IN_USE,
            OWN_EXE.replace("\\", "#"): IN_USE,  # our own recorder (our pid): filtered out
        },
    )
    assert by_name(mon.snapshot()) == {
        "zoom.exe": AudioProcess(101, "zoom.exe", "Zoom.exe", True, True),
        "discord.exe": AudioProcess(555, "discord.exe", "discord.exe", True, False),
    }


class AccessDenied(Exception):
    """What psutil puts into .info for protected processes when ad_value is not given."""


def test_mic_owner_lookup(fakes, mon, monkeypatch):
    ns = types.SimpleNamespace
    fakes.procs = [
        ns(pid=1, info={"name": None}),  # protected process (ad_value=None)
        ns(pid=3, info={"name": AccessDenied()}),  # not a str: skipped, walk continues
        ns(pid=2, info={"name": "ZOOM.EXE", "exe": None}),
    ]
    assert mon._mic_owner("zoom.exe", r"C:\Zoom\Zoom.exe") == 2
    assert mon._mic_owner("absent.exe", r"C:\absent.exe") == 0  # stale entry: not ours

    def boom(attrs, ad_value=None):
        raise RuntimeError("psutil broke")

    monkeypatch.setattr(sys.modules["psutil"], "process_iter", boom)
    assert mon._mic_owner("zoom.exe", r"C:\Zoom\Zoom.exe") == 0
    assert mon._mic_owner("python.exe", OWN_EXE) is None  # can't list: fall back to the path


def test_registry_unavailable_still_reports_output(fakes, mon, monkeypatch, caplog):
    monkeypatch.setitem(sys.modules, "winreg", None)  # import winreg -> ImportError
    fakes.sessions = [FakeSession(proc("Zoom.exe", 101))]
    assert [p.bundle_id for p in mon.snapshot()] == ["zoom.exe"]
    assert "reading microphone consent store failed" in caplog.text


# ------------------------------------------------------------------ COM lifetime
def run_in_thread(fn):
    t = threading.Thread(target=fn)
    t.start()
    t.join()


def test_com_is_per_thread_and_balanced(fakes, mon):
    mon.snapshot()
    mon.snapshot()
    assert fakes.comtypes.inits == 1
    run_in_thread(lambda: (mon.snapshot(), mon.close(), mon.close()))  # what the engine does
    assert fakes.comtypes.inits == 2
    mon.close()
    mon.close()  # idempotent
    assert fakes.comtypes.balanced()
    run_in_thread(mon.snapshot)
    mon.close()  # another thread cannot release that apartment
    assert not fakes.comtypes.balanced()


def test_engine_releases_com_on_its_own_thread(fakes, mon, monkeypatch):
    polled = threading.Event()
    snapshot = mon.snapshot
    monkeypatch.setattr(mon, "snapshot", lambda: (snapshot(), polled.set())[0])
    eng = Engine(Config(detection=DetectionConfig(poll_interval_s=0.01)), mon, None)
    eng.start()
    try:
        assert polled.wait(5)
    finally:
        eng.shutdown()
    assert fakes.comtypes.inits == 1 and fakes.comtypes.balanced()


def test_close_uninit_error_is_swallowed(fakes, mon):
    WinActivityMonitor().close()  # never initialised: nothing to undo
    assert fakes.comtypes.balanced()
    mon.snapshot()
    fakes.comtypes.fail_uninit = True
    mon.close()
    mon.snapshot()
    assert fakes.comtypes.inits == 2  # state was reset despite the error


# ------------------------------------------------------------------ our own interpreter
VENV, BASE = r"C:\proj\.venv\Scripts\python.exe", r"C:\Python312\python.exe"


@pytest.fixture
def venv(monkeypatch):
    # A uv venv's python.exe is a launcher that runs the base interpreter as a child: that
    # child (us) opens the mic, so the consent store records the base path.
    monkeypatch.setattr(sys, "executable", VENV)
    monkeypatch.setattr(sys, "_base_executable", BASE, raising=False)
    ns = types.SimpleNamespace
    return [
        ns(pid=os.getpid(), info={"name": "python.exe", "exe": BASE}),  # ourselves
        ns(pid=os.getppid(), info={"name": "python.exe", "exe": VENV}),  # our venv launcher
    ]


def test_venv_base_interpreter_counts_as_our_own_mic_use(fakes, venv):
    fakes.procs = venv
    fakes.winreg.tree = mic_tree(
        {}, {BASE.replace("\\", "#"): IN_USE, VENV.replace("\\", "#"): IN_USE}
    )
    assert WinActivityMonitor().snapshot() == []


def test_a_short_path_or_case_variant_of_our_exe_is_still_ours(fakes, venv):
    fakes.procs = venv  # no process has that exact path: decided by the name -> our pid
    fakes.winreg.tree = mic_tree({}, {r"C:#PYTHON~1#PYTHON.EXE": IN_USE})
    assert WinActivityMonitor().snapshot() == []


def test_another_script_on_our_base_interpreter_does_not_hide_our_own_mic_use(fakes, venv):
    # An IDE language server or pytest on the same interpreter shares the one consent-store
    # entry: counting it as someone else on the mic would keep closing our room mic.
    ns = types.SimpleNamespace
    fakes.procs = [*venv, ns(pid=4242, info={"name": "python.exe", "exe": BASE})]
    fakes.winreg.tree = mic_tree({}, {BASE.replace("\\", "#"): IN_USE})
    assert WinActivityMonitor().snapshot() == []


def test_a_parent_that_is_not_our_launcher_is_not_us(fakes, venv):
    # Started from another python (a terminal's REPL, a script runner): that parent's mic use
    # is its own.
    venv[1].info["exe"] = r"C:\Other\python.exe"
    fakes.procs = venv
    fakes.winreg.tree = mic_tree({}, {r"C:#Other#python.exe": IN_USE})
    assert [p.pid for p in WinActivityMonitor().snapshot()] == [os.getppid()]


def test_another_python_on_the_mic_never_gets_our_pid(fakes, venv):
    ns = types.SimpleNamespace
    fakes.procs = [*venv, ns(pid=4242, info={"name": "python.exe"})]
    fakes.winreg.tree = mic_tree({}, {r"C:#Tools#python.exe": IN_USE})
    assert [p.pid for p in WinActivityMonitor().snapshot()] == [4242]
