"""Resolve one observed Windows application process tree. Never select a PID by name alone."""

from __future__ import annotations

import ctypes
import ntpath
import os

from ..models import AppTarget
from ._win_processes import Process, inventory

_HOSTS = frozenset(
    {
        "applicationframehost.exe",
        "audiodg.exe",
        "cmd.exe",
        "dllhost.exe",
        "explorer.exe",
        "msedgewebview2.exe",
        "powershell.exe",
        "pwsh.exe",
        "rundll32.exe",
        "runtimebroker.exe",
        "services.exe",
        "svchost.exe",
        "webviewhost.exe",
        "wininit.exe",
    }
)


class Unresolved(ValueError):
    """No trustworthy single application root. Contains no process path or private title."""


def _root(proc: Process, processes: dict[int, Process], forbidden: set[int]) -> Process:
    seen = set()
    while True:
        if (
            proc.pid in forbidden
            or proc.pid in seen
            or proc.name in _HOSTS
            or not proc.birth
            or not ntpath.isabs(proc.path)
            or ntpath.basename(proc.path) != proc.name
        ):
            raise Unresolved("Unverified or shared process host")
        seen.add(proc.pid)
        parent = processes.get(proc.parent or 0)
        if not parent or parent.name != proc.name:
            return proc
        if not parent.path or not parent.birth:
            raise Unresolved("Unverified same-name parent")
        if parent.birth > proc.birth or parent.path != proc.path:
            return proc
        proc = parent


def choose_tree(
    target: AppTarget,
    processes: dict[int, Process],
    renders: dict[int, bool],
    own_pid: int,
    restart_path: str | None = None,
) -> Process:
    """A render owner on any active endpoint can veto an ambiguous target.

    A silent initial target needs its observed PID/birth and a unique matching
    tree in the running process inventory. Restart additionally requires playback.
    """
    forbidden = {own_pid}
    own = processes.get(own_pid)
    while own and own.parent and own.parent not in forbidden:
        forbidden.add(own.parent)
        own = processes.get(own.parent)
    if not target.match:
        raise Unresolved("Missing application identity")
    if restart_path is None:
        births = dict(target.pid_births)
        if not births or set(births) != set(target.pids) or len(births) != len(target.pid_births):
            raise Unresolved("Missing or conflicting process observations")
        roots = set()
        for pid, birth in births.items():
            proc = processes.get(pid)
            if (
                not proc
                or proc.birth != birth
                or not any(m.lower() in proc.name for m in target.match if m)
            ):
                raise Unresolved("Observed process has changed")
            roots.add(_root(proc, processes, forbidden))
        if len(roots) != 1:
            raise Unresolved("Multiple observed application trees")
        expected = roots.pop()
        path = expected.path
    else:
        expected = None
        path = restart_path

    active = set()
    basename = ntpath.basename(path)
    for pid, single_process in renders.items():
        proc = processes.get(pid)
        if not proc or not proc.name:
            raise Unresolved("Unknown active render owner")
        if basename in {"teams.exe", "ms-teams.exe", "msteams.exe"} and proc.name in {
            "msedgewebview2.exe",
            "webviewhost.exe",
        }:
            raise Unresolved("Cannot attribute the active WebView render session to Teams")
        if proc.name == basename:
            if not single_process or proc.path != path:
                raise Unresolved("Ambiguous render session")
            active.add(_root(proc, processes, forbidden))
    if active:
        if len(active) != 1 or (expected is not None and expected not in active):
            raise Unresolved("Multiple or mismatched active application trees")
        return active.pop()
    if expected is None:
        raise Unresolved("Waiting for a matching live render session")
    for proc in processes.values():
        if proc.name == basename and _root(proc, processes, forbidden) != expected:
            raise Unresolved("Multiple possible silent application trees")
    return expected


def _render_owners() -> dict[int, bool]:
    import comtypes  # pyright: ignore[reportMissingImports]
    from pycaw.api.audiopolicy import IAudioSessionControl2, IAudioSessionManager2  # pyright: ignore[reportMissingImports]
    from pycaw.pycaw import AudioUtilities  # pyright: ignore[reportMissingImports]

    enumerator = AudioUtilities.GetDeviceEnumerator()
    endpoints = enumerator.EnumAudioEndpoints(0, 1)  # pyright: ignore[reportAttributeAccessIssue]  # eRender, DEVICE_STATE_ACTIVE
    owners = {}
    for index in range(endpoints.GetCount()):
        endpoint = endpoints.Item(index)
        manager = endpoint.Activate(IAudioSessionManager2._iid_, comtypes.CLSCTX_ALL, None)
        sessions = manager.QueryInterface(IAudioSessionManager2).GetSessionEnumerator()
        for index_session in range(sessions.GetCount()):
            control = sessions.GetSession(index_session).QueryInterface(IAudioSessionControl2)
            if control.GetState() != 1:  # AudioSessionStateActive
                continue
            pid = ctypes.c_uint32()
            # The high-level getter discards a positive AUDCLNT_S_NO_SINGLE_PROCESS.
            result = control._IAudioSessionControl2__com_GetProcessId(ctypes.byref(pid))
            if pid.value:  # the system sounds session has no application PID
                owners[pid.value] = owners.get(pid.value, True) and result == 0
    return owners


def resolve(target: AppTarget, restart_path: str | None = None) -> Process:
    """On a dedicated resolver thread, snapshot every render endpoint then verify processes."""
    import comtypes  # pyright: ignore[reportMissingImports]

    try:
        comtypes.CoInitializeEx(comtypes.COINIT_MULTITHREADED)
    except OSError:
        raise Unresolved("Cannot initialize the Windows render-session inventory") from None
    try:
        try:
            owners = _render_owners()
        except Exception:
            # Keep exceptions carrying COM objects inside the apartment.
            owners = None
        if owners is None:
            raise Unresolved("Cannot enumerate active Windows render sessions")
    finally:
        comtypes.CoUninitialize()
    return choose_tree(target, inventory(target, restart_path), owners, os.getpid(), restart_path)
