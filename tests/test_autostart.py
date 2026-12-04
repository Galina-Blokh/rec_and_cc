"""autostart: the macOS LaunchAgent plist and the Windows Run key, both faked on disk.

Stories: US-17, US-18.
"""

import plistlib
import sys

import pytest

from recandcc import autostart


@pytest.fixture
def mac(monkeypatch, tmp_path):
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(autostart, "PLIST_PATH", tmp_path / "LaunchAgents" / "x.plist")
    monkeypatch.setattr(autostart, "LOG_DIR", tmp_path / "logs")
    monkeypatch.delenv("RCC_APP_BUNDLE", raising=False)
    monkeypatch.setattr(autostart.Path, "home", lambda: tmp_path)
    return tmp_path


def test_mac_enable_writes_a_plist_that_runs_python_without_the_app(mac, monkeypatch):
    monkeypatch.setattr(autostart, "find_app_bundle", lambda: None)
    assert not autostart.is_enabled()
    autostart.enable()
    plist = plistlib.loads(autostart.PLIST_PATH.read_bytes())
    assert plist["ProgramArguments"] == [sys.executable, "-m", "recandcc", "run"]
    assert plist["RunAtLoad"] and plist["Label"] == autostart.LABEL
    assert autostart.is_enabled()
    assert autostart.describe().startswith("enabled")
    autostart.disable()
    autostart.disable()  # idempotent
    assert not autostart.is_enabled()


def test_mac_launches_the_app_bundle_when_present(mac, monkeypatch):
    app = mac / "Bundles" / "RecAndCC.app"
    app.mkdir(parents=True)
    monkeypatch.setenv("RCC_APP_BUNDLE", str(app))
    assert autostart.mac_program_arguments() == ["/usr/bin/open", "-a", str(app)]


def test_find_app_bundle_ignores_non_app_paths(mac, monkeypatch):
    monkeypatch.setenv("RCC_APP_BUNDLE", str(mac))  # a folder, but not a .app
    assert autostart.find_app_bundle() is None


class FakeWinreg:
    HKEY_CURRENT_USER, KEY_QUERY_VALUE, KEY_SET_VALUE, REG_SZ = "HKCU", 1, 2, 1

    def __init__(self):
        self.values = {}
        self.types = {}
        self.opened = []  # (access, closed?) per OpenKey

    def OpenKey(self, root, key, reserved=0, access=1):  # noqa: N802 - winreg API
        assert (root, key, reserved) == (self.HKEY_CURRENT_USER, autostart.WIN_RUN_KEY, 0)
        k = _Key(self, access)
        self.opened.append(k)
        return k

    CreateKeyEx = OpenKey

    def _check(self, k, write):
        assert not k.closed, "key used outside its with-block"
        if write:
            assert k.access & self.KEY_SET_VALUE, "writes need KEY_SET_VALUE"
        else:
            assert k.access & self.KEY_QUERY_VALUE, "reads need KEY_QUERY_VALUE"

    def SetValueEx(self, k, name, reserved, kind, value):  # noqa: N802
        self._check(k, write=True)
        assert (reserved, kind) == (0, self.REG_SZ)
        self.values[name] = value
        self.types[name] = kind

    def QueryValueEx(self, k, name):  # noqa: N802
        self._check(k, write=False)
        if name not in self.values:
            raise FileNotFoundError(name)
        return self.values[name], self.types.get(name, self.REG_SZ)

    def DeleteValue(self, k, name):  # noqa: N802
        self._check(k, write=True)
        if name not in self.values:
            raise FileNotFoundError(name)
        del self.values[name]


class _Key:
    def __init__(self, reg, access):
        self.reg, self.access, self.closed = reg, access, False

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.closed = True
        return False


def test_windows_run_key_round_trip(monkeypatch):
    reg = FakeWinreg()
    monkeypatch.setitem(sys.modules, "winreg", reg)
    monkeypatch.setattr(sys, "platform", "win32")
    assert not autostart.is_enabled()
    autostart.enable()
    assert reg.values[autostart.WIN_VALUE].endswith('" -m recandcc run')
    assert reg.opened and all(k.closed for k in reg.opened)
    assert autostart.is_enabled()
    assert "HKCU" in autostart.describe()
    autostart.disable()
    autostart.disable()  # already gone: no error
    assert not autostart.is_enabled()


@pytest.mark.parametrize(
    ("value", "kind"),
    [
        (r'"C:\another checkout\pythonw.exe" -m recandcc run', 1),
        (r'"C:\Tools\Мой проект\pythonw.exe" -m recandcc record', 1),
        (r'"C:\Tools\Мой проект\pythonw.exe" -M recandcc run', 1),
        (r'"C:\Tools\Мой проект\pythonw.exe" -m recandcc run', 2),
        (42, 4),
    ],
)
def test_windows_preserves_foreign_login_entry(monkeypatch, value, kind):
    reg = FakeWinreg()
    monkeypatch.setitem(sys.modules, "winreg", reg)
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(sys, "executable", r"C:\Tools\Мой проект\python.exe")
    reg.values[autostart.WIN_VALUE] = value
    reg.types[autostart.WIN_VALUE] = kind
    assert not autostart.is_enabled()
    assert "Another command" in autostart.describe()
    for action in (autostart.enable, autostart.disable):
        with pytest.raises(autostart.LoginEntryConflict):
            action()
        assert reg.values == {autostart.WIN_VALUE: value}
        assert reg.types == {autostart.WIN_VALUE: kind}


@pytest.mark.parametrize("registered", ["python.exe", "pythonw.exe"])
def test_windows_recognizes_both_interpreters_from_same_checkout(monkeypatch, registered):
    reg = FakeWinreg()
    monkeypatch.setitem(sys.modules, "winreg", reg)
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(sys, "executable", r"C:\Tools\Мой проект\pythonw.exe")
    command = rf'"c:\TOOLS\Мой проект\{registered}" -m recandcc run'
    reg.values[autostart.WIN_VALUE] = command
    assert autostart.is_enabled()
    autostart.enable()
    assert reg.values[autostart.WIN_VALUE] == command
    autostart.disable()
    assert not reg.values


def test_other_platforms_are_unsupported(monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    with pytest.raises(NotImplementedError):
        autostart.enable()
    with pytest.raises(NotImplementedError):
        autostart.disable()
    assert not autostart.is_enabled()
    assert autostart.describe() == "unsupported platform"


def test_installed_login_entry_survives_upgrade_and_preserves_other_checkouts(
    tmp_path, monkeypatch
):
    root = tmp_path / "Программы" / "RecAndCC" / "App"
    root.mkdir(parents=True)
    launcher = root / "RecAndCC.exe"
    launcher.touch()
    reg = FakeWinreg()
    monkeypatch.setitem(sys.modules, "winreg", reg)
    monkeypatch.setattr(sys, "platform", "win32")
    for rev in ("a", "b"):
        runtime = root / ("v-" + rev * 40)
        runtime.mkdir()
        (runtime / "build-inputs.json").write_text("{}")
        monkeypatch.setattr(sys, "executable", str(runtime / "pythonw.exe"))
        autostart.enable()
        assert autostart.is_enabled()
        assert reg.values[autostart.WIN_VALUE] == f'"{launcher}" run'
    autostart.disable()
    launcher.unlink()
    with pytest.raises(OSError, match="repair"):
        autostart.enable()
    assert not reg.values
    reg.values[autostart.WIN_VALUE] = '"C:/another/RecAndCC.exe" run'
    with pytest.raises(autostart.LoginEntryConflict):
        autostart.disable()
    assert reg.values[autostart.WIN_VALUE] == '"C:/another/RecAndCC.exe" run'
