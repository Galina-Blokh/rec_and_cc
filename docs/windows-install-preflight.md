# Windows setup preflight

Setup checks the fixed per-user App directory before writing files. It rejects overlap
with recordings, settings, logs, voice profiles and model caches. Quit a source checkout's
tray first so its active recording and queued work can finish.

The staging interpreter runs `scripts/windows/check_install.py` in isolated mode. It
reads the existing configuration without creating defaults. Setup displays only messages
defined by the guard. If setup reports an unknown installation, move the existing App
directory aside before retrying. Empty version directories left by uninstall are safe
to reuse. Leave the adjacent optional CUDA directory in place.
