# Windows installer acceptance build

This installer targets x64 Windows 11. Install from an unelevated account. Its fixed
per-user directory is `%LOCALAPPDATA%\Programs\RecAndCC\App`. A Start menu shortcut opens the
tray. Terminal users can call `rcc.exe` by full path. Setup leaves the user's PATH alone.
See the [native launchers](windows-launchers.md) and [preflight checks](windows-install-preflight.md)
for the startup command and the directory checks used during installation. The
[installer CI guide](windows-installer-ci.md) describes the Windows Server standard-user upgrade test.
See the [clean Windows 11 installation results](EVALUATION.md#windows-11-clean-install) for
the unsigned builds tested under [#210](https://github.com/Galina-Blokh/rec_and_cc/issues/210).
The personal installer is unsigned. The [public signing proposal](https://github.com/Galina-Blokh/rec_and_cc/issues/207)
closed without a signed release.

Build the portable runtime at `<stage>\v-<40-digit-commit>`. Put the compiled launchers
`RecAndCC.exe`, `rcc.exe`, and a UTF-8 `current.txt` without a BOM containing that directory's name in
`<stage>`. Use the SHA-256-verified Inno Setup 7.1.1 x64 compiler
(`8a5a6711c3766a6e5fb74f280ba0e3551e719ce94538d901fdbd1f8f9920b3f0` is the installer
digest). Compile with a new, empty output directory:

```powershell
& $iscc "/O$output" "/DStage=$stage" "/DRevision=$commit" "/DProductVersion=$version" scripts/windows/recandcc.iss
```

**File timestamps.** The recipe uses Inno Setup's [`notimestamp` flag](https://jrsoftware.org/inno-setup/documentation/topic_filessection.htm)
for the preflight helper and payload. Setup omits the build machine's last-write times.
Expect installation-time timestamps on extracted files. The bundled Python bytecode uses
checked hashes, so Python validates source content independently of those timestamps.

Set `RCC_TEST_ISCC` to the verified compiler's full path and run
`uv run pytest -rs tests/test_windows_installer_recipe.py` on Windows. The digest test
compiles an unsigned synthetic stage twice, shifting only the file times of the helper
and staged inputs. It never runs those installers. This isolates timestamp variation.
Different file contents, toolchains and signing can still produce different builds.

**Install and repair.** Quit the tray and let any recording or transcription command
finish. Running setup again repairs its tracked files. Setup refuses to install into
an unrecognized nonempty directory or a location overlapping RecAndCC data. Its
preflight temporarily extracts the bundled interpreter, so the check does not require
the user to install Python. Allow room for both a temporary copy and the installed runtime.
An empty old version folder can be reused. If setup reports an unknown installation,
move the existing App directory aside before retrying so its contents remain recoverable.

**Upgrade and rollback.** Run the new installer manually. Version directories have
distinct commit names, and the stable launchers read the active pointer. Reinstall the
previous compatible installer to switch back. Keep a copy of both installers until
the upgrade and queued-session recovery have been checked. User settings and model
downloads continue in their existing locations.

**Launch at login.** The task starts unchecked on every run, so repair and upgrade respect
a login setting turned off in the tray. The optional setup task registers the quoted installed launcher
with the `run` verb when the Run value is free. To migrate from a source checkout,
disable launch at login there first, then choose the task. Uninstall removes a matching
installed command. A different registry command remains untouched.

**Uninstall.** Select RecAndCC under Windows Settings → Apps → Installed apps.
Older version directories stay on disk until uninstall. Uninstall can remove a damaged
runtime even if its interpreter or the user's configuration no longer works.
Uninstall removes the installed program files and Start menu shortcut. Recordings,
transcripts, settings, models, voice profiles, the shared Hugging Face cache and the
adjacent optional CUDA installation remain. For permanent deletion of personal data,
use `& "$env:LOCALAPPDATA\Programs\RecAndCC\App\rcc.exe" voices delete --all`
before uninstalling and follow the Windows locations
in the [README](../README.md#delete-everything).
