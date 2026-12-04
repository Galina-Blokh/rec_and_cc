# 0015. Ship a relocatable Windows x64 Python runtime

- Status: Proposed
- Date: 2026-12-04

## Context

This implements the Windows follow-up in [ADR 0011](0011-stack-and-packaging-after-v0-1.md).
Installing from source needs Python or uv and a checkout. Windows capture needs WASAPI,
COM and PortAudio. The tray uses Tk for captions, with native libraries for CTranslate2,
ONNX Runtime and PDF export. The current default remains local and CPU-capable.

## Decision

Use python-build-standalone 3.12 with Tcl/Tk, locked production wheels, an app-local
Microsoft VC143 runtime and a wheel built from the committed project. Keep fpdf2 as a
replaceable Python package. Normal wheel metadata supports keyring's backend discovery.
Keep the small, pinned Silero voice activity detector shipped with faster-whisper.
Whisper, offline diarization and summary weights stay in the user's model cache.

On 64-bit Windows, run this command with a new destination directory. The cache holds
verified build inputs and downloaded wheels. Distribution of Microsoft's CRT files requires
appropriate redistribution rights. Review the [Microsoft terms](https://learn.microsoft.com/en-us/cpp/windows/redistributing-visual-cpp-files).

```powershell
uv run --locked python scripts/windows/build_runtime.py C:\Build\payload --cache C:\Build\cache
& C:\Build\payload\python.exe -I -B -X utf8 -m recandcc --help
```

The build archives the committed project with `core.autocrlf=false`, so a developer's
line-ending setting cannot change the wheel inputs, the `uv.lock` digest or the bundled
project notices. Git attributes still apply, including machine-specific attribute rules.

The resulting interpreter runs the normal CLI outside the checkout. The build records the
interpreter, input digests, app commit and wheel digest, and installed distribution versions in
`build-inputs.json`. Each wheel retains its license metadata, and `licenses\` contains the
project notices and GPL/LGPL texts. The build downloads pinned inputs. The runtime
uses the same model-download policy as a source install.

## Installer and release

Target per-user Inno Setup with stable GUI and CLI launchers in
`%LOCALAPPDATA%\Programs\RecAndCC\App`. Use versioned payloads with a reversible active
version switch. The adjacent optional CUDA installation remains available via the user's
PATH. Keep recordings, settings, models and voices outside the installer-owned directories.
MSIX adds package identity and can redirect registry and filesystem writes. Supporting it
would require different startup registration, testing data retention across uninstall and
checking microphone attribution for a packaged process.
[Microsoft's packaged desktop app behavior](https://learn.microsoft.com/en-us/windows/msix/desktop/desktop-to-uwp-behind-the-scenes).

The install/upgrade gate must refuse active tray and headless sessions. A moved runtime
smoke on a development laptop covers a narrower environment than a clean-machine install.
The pinned standalone interpreter is unsigned. Publishing requires an owner-approved signing
identity and a decision covering unsigned third-party binaries under Smart App Control.
[Installer acceptance](https://github.com/Galina-Blokh/rec_and_cc/issues/210) ·
[Signing acceptance](https://github.com/Galina-Blokh/rec_and_cc/issues/207).
