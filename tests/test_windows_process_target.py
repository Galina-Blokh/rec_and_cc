"""Select and validate an isolated Windows application.

Stories: US-08.
"""

import ctypes
import os
import sys
from types import SimpleNamespace

import pytest

from recandcc.capture import _win_processes as procs
from recandcc.capture import _win_target as win
from recandcc.models import AppTarget


@pytest.mark.skipif(sys.platform != "win32", reason="Windows native process snapshot")
def test_toolhelp_reports_the_own_process_parent():
    assert procs._names()[os.getpid()][0] == os.getppid()


def test_resolver_declines_incompatible_com_apartment(monkeypatch):
    def reject(_):
        raise OSError

    com = SimpleNamespace(COINIT_MULTITHREADED=0, CoInitializeEx=reject)
    monkeypatch.setitem(sys.modules, "comtypes", com)
    with pytest.raises(win.Unresolved, match="initialize"):
        win.resolve(target(20))


def proc(pid, parent=1, name="browser.exe", directory="app"):
    return win.Process(pid, parent, name, rf"c:\{directory}\{name}", float(pid))


def target(pid, name="browser"):
    return AppTarget((name,), (pid,), ((pid, float(pid)),))


def test_scope_matches_one_tree_and_rejects_independent_renderers():
    processes = {p.pid: p for p in [proc(20), proc(21, 20), proc(22), proc(23, name="other.exe")]}
    processes[24] = proc(24, 20, name="helper.exe")
    assert win.choose_tree(target(21), processes, {21: True, 23: True, 24: True}, 5).pid == 20
    for renders in ({21: True, 22: True}, {21: False}, {22: True}, {6000: True}):
        with pytest.raises(win.Unresolved):
            win.choose_tree(target(21), processes, renders, 5)


def test_silent_requires_unique_observed_tree_and_restart_requires_active_owner():
    root = proc(10)
    processes = {10: root, 11: proc(11, 10)}
    assert win.choose_tree(target(11), processes, {}, 5) == root
    processes[12] = proc(12)
    with pytest.raises(win.Unresolved):
        win.choose_tree(target(11), processes, {}, 5)
    del processes[10], processes[11]
    with pytest.raises(win.Unresolved):
        win.choose_tree(target(11), processes, {}, 5, root.path)
    assert win.choose_tree(target(11), processes, {12: True}, 5, root.path).pid == 12
    processes[12] = proc(12, directory="different")
    with pytest.raises(win.Unresolved):
        win.choose_tree(target(11), processes, {12: True}, 5, root.path)


def test_decline_recycled_pid_shared_webview_and_own_ancestors():
    with pytest.raises(win.Unresolved):
        win.choose_tree(AppTarget(("browser",), (10,), ((10, 1.0),)), {10: proc(10)}, {}, 5)
    with pytest.raises(win.Unresolved):
        win.choose_tree(AppTarget(("msteams",)), {}, {}, 5)
    teams = {10: proc(10, name="ms-teams.exe"), 25: proc(25, name="msedgewebview2.exe")}
    with pytest.raises(win.Unresolved, match="WebView"):
        win.choose_tree(target(10, "teams"), teams, {25: True}, 5)
    with pytest.raises(win.Unresolved):
        win.choose_tree(target(25, "webview"), teams, {25: True}, 5)
    with pytest.raises(win.Unresolved):
        win.choose_tree(target(10), {10: proc(10), 50: proc(50, 10, name="recorder.exe")}, {}, 50)


def test_same_name_parent_must_match_path_and_predate_the_observation():
    child = proc(21, 20)
    reused = win.Process(20, 1, child.name, child.path, 99.0)
    for parent in (reused, proc(20, directory="other")):
        assert win.choose_tree(target(21), {20: parent, 21: child}, {21: True}, 5) == child
    with pytest.raises(win.Unresolved, match="same-name parent"):
        win.choose_tree(
            target(21), {20: win.Process(20, 1, child.name, "", None), 21: child}, {}, 5
        )
    with pytest.raises(win.Unresolved, match="Unverified"):
        win.choose_tree(
            target(21), {21: win.Process(21, 1, child.name, r"c:\app\other.exe", 21.0)}, {}, 5
        )


def test_inventory_opens_only_matching_images_and_keeps_unknown_candidates(monkeypatch):
    opened = []

    def inspect(pid):
        opened.append(pid)
        if pid == 21:
            raise PermissionError
        return SimpleNamespace(create_time=lambda: float(pid), exe=lambda: r"C:\App\Browser.exe")

    psutil = SimpleNamespace(
        Process=inspect, AccessDenied=PermissionError, NoSuchProcess=ProcessLookupError
    )
    monkeypatch.setitem(sys.modules, "psutil", psutil)
    names = {20: (1, "browser.exe"), 21: (1, "browser.exe"), 50: (1, "other.exe")}
    monkeypatch.setattr(procs, "_names", lambda: names)
    values = procs.inventory(target(20), None)
    assert opened == [20, 21]
    assert values[20].path == r"c:\app\browser.exe"
    assert values[21].path == "" and values[50].birth is None
    with pytest.raises(win.Unresolved):
        win.choose_tree(target(20), values, {}, 5)


def test_all_render_endpoints_veto_shared_or_distinct_sessions(monkeypatch):
    def control(pid, state, result):
        def read_pid(address):
            ctypes.cast(address, ctypes.POINTER(ctypes.c_uint32))[0] = pid
            return result

        value = SimpleNamespace(
            GetState=lambda: state, _IAudioSessionControl2__com_GetProcessId=read_pid
        )
        return SimpleNamespace(QueryInterface=lambda _: value)

    def endpoint(*controls):
        sessions = SimpleNamespace(GetCount=lambda: len(controls), GetSession=controls.__getitem__)
        manager = SimpleNamespace(GetSessionEnumerator=lambda: sessions)
        return SimpleNamespace(
            Activate=lambda *_: SimpleNamespace(QueryInterface=lambda _: manager)
        )

    endpoints = [
        endpoint(control(20, 1, 0), control(80, 0, 0)),
        endpoint(control(21, 1, 0), control(20, 1, 1)),
    ]

    def enumerate_endpoints(flow, state):
        assert (flow, state) == (0, 1)
        return SimpleNamespace(GetCount=lambda: len(endpoints), Item=endpoints.__getitem__)

    utilities = SimpleNamespace(
        GetDeviceEnumerator=lambda: SimpleNamespace(EnumAudioEndpoints=enumerate_endpoints)
    )
    monkeypatch.setitem(sys.modules, "comtypes", SimpleNamespace(CLSCTX_ALL=42))
    monkeypatch.setitem(sys.modules, "pycaw.pycaw", SimpleNamespace(AudioUtilities=utilities))
    policy = SimpleNamespace(
        IAudioSessionControl2=object(), IAudioSessionManager2=SimpleNamespace(_iid_=object())
    )
    monkeypatch.setitem(sys.modules, "pycaw.api.audiopolicy", policy)
    assert win._render_owners() == {20: False, 21: True}
