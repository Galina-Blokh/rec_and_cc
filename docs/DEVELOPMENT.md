# Development

## Setup

```bash
brew install uv                  # or see https://docs.astral.sh/uv/
uv sync                          # creates .venv with Python 3.12 + all deps (incl. dev)
./native/macos/build.sh          # builds bin/rcc-audiotap (macOS helper)
./native/macos/build_app.sh      # builds dist/RecAndCC.app   (--install → ~/Applications)
```

### What to rebuild after a change (and why it matters for permissions)

macOS remembers RecAndCC's permissions by the app bundle's code signature. The app is ad-hoc
signed, so that identity is a hash of the bundle's contents. **If the bundle changes, macOS
sees a new app and you have to grant Microphone and System audio again.** That's why the
bundle holds only the launcher, `Info.plist`, `launcher.json` and the icon:

| You changed | Do this | Permissions |
|---|---|---|
| Python code (`src/`) | Quit and reopen RecAndCC (the app runs the repo's code) | kept |
| Swift helper (`Sources/rcc-audiotap`) | `./native/macos/build.sh`, then restart the app | kept (helper lives in `bin/`, outside the bundle) |
| Launcher, `Info.plist`, icon, or moved the repo | `./native/macos/build_app.sh --install` | **re-grant** (the script tells you) |

`build_app.sh --install` compares a fingerprint of the bundle contents and leaves the
installed app untouched when nothing changed. The build is reproducible: the same sources
give the same cdhash. The repo path is baked into `launcher.json`; `RCC_PYTHON` overrides
the Python path at runtime.

A self-signed code-signing certificate would make permissions survive bundle changes too, by
pinning the identity to the certificate instead of the content hash. That needs a keychain
change and isn't set up.

## Project layout

```
src/recandcc/
  models.py config.py           shared contract (types + settings)
  capture/  detect/             platform backends behind AudioSource / ActivityMonitor
  recorder.py engine.py         session recording + detection state machine
  transcribe/                   chunking, language ID, parallel Whisper, merge, outputs, queue
  permissions.py native.py      TCC permissions + helper discovery (macOS)
  ui/                           common Controller + rumps (mac) / pystray (windows) + live captions
  autostart.py cli.py logging_setup.py
native/macos/AudioTap/          SwiftPM: rcc-audiotap (monitor/capture/permissions/hotkey/settings) + RecAndCC launcher
tests/                          pytest suite
scripts/                        dev tools (captions_demo.py, eval.py, pyinstaller_spike.py)
docs/                           this documentation
```

See [ARCHITECTURE.md](ARCHITECTURE.md) for how the pieces fit together.

To build the portable Windows x64 interpreter and runtime wheels, follow
[ADR 0015](adr/0015-windows-runtime.md).

## Pull requests and AI review

Changes go through pull requests, not straight to `main`:

```bash
git switch -c feature/short-name
# ... commit ...
git push -u origin feature/short-name
gh pr create --fill
```

- **Keep PRs small: aim for ≲ 400 changed lines.** Split bigger work into a series of
  PRs (for example: refactor first, then the feature, then docs), each green on its own.
  Lock files and generated files don't count, but say so in the description.
- Fill in the PR template ([.github/pull_request_template.md](../.github/pull_request_template.md)):
  linked issue (`Closes #…`), acceptance criteria, tests, AI review findings addressed,
  risk/rollback.
- Rules and commands for AI coding agents (also a good checklist for humans) are in
  [AGENTS.md](../AGENTS.md) at the repo root; `CLAUDE.md` is a symlink to it.

Every PR gets two automatic checks:
- **CI** (`.github/workflows/ci.yml`): lint + tests on macOS and Windows.
- **Cursor review** (`.github/workflows/cursor-review.yml`): **four Cursor agents review in
  parallel**, one per focus area (correctness & threading, security & privacy, platforms,
  tests & performance; see `scripts/review_lanes.sh`), using **GPT-5.6 Sol** (`gpt-5.6-sol-high`;
  change it with the repo variable `CURSOR_REVIEW_MODEL`, list models with
  `cursor-agent models`). A final job merges them into one PR comment. Needs the repo secret
  `CURSOR_API_KEY`; without it (and on fork PRs) the jobs are skipped and stay green, so the
  review is advisory. Parallel lanes buy coverage, not speed: wall time is the slowest lane
  (use `gpt-5.6-sol-high-fast` for quicker reviews).
  Hardening: read-only agent (`--mode ask`, sandboxed) on the trusted base tree with the PR as
  a diff file, instruction files removed, pinned + checksummed agent build, SHA-pinned actions,
  secret-leak guard before posting. See the workflow header for the accepted risk.

Run the same parallel review locally (Cursor CLI installed and logged in, or
`CURSOR_API_KEY` set):

```bash
git diff main...HEAD > /tmp/pr.diff
scripts/review_lanes.sh /tmp/pr.diff > /tmp/review.md        # 4 lanes in parallel
scripts/review_lanes.sh /tmp/pr.diff security                # one lane
```

## Testing

On a Windows desktop, run `uv run python scripts/check_windows_ask.py` after changing the
recording prompt or caption window lifecycle. It exercises 30 Tk prompt outcomes and checks
caption visibility four times across two synthetic sessions. It opens no audio devices.
The [Windows caption layout check](windows-caption-check.md) measures speaker placement
and wrapping in both reading directions on a private desktop.

```bash
uv run pytest                    # fast suite (~11 s): no models, no network; coverage report
uv run pytest -m slow            # + real Whisper integration tests (en/ru/he speech made with `say`)
RECANDCC_TEST_MODEL=large-v3-turbo uv run pytest -m slow   # same with the production model
uv run ruff check . && uv run ruff format --check src tests
uv run pyright                   # type check src/ (basic mode; Linux and Windows in CI)
```

The en/ru slow tests download missing models once. `test_hebrew_integration.py` never
downloads: it skips unless the Whisper model, the `base` language-ID model and the speaker
model are cached and the `say` voices Carmit, Samantha and Milena are installed; its ivrit.ai
routing test also needs the pinned ivrit.ai model in the cache.

- **Engine tests** use a fake monitor, fake recorder and fake clock, so detection scenarios
  (debounce, ask/always/ignore/timeout, stop conditions) run in milliseconds.
- **Recorder tests** feed synthetic sine/silence sources.
- **Transcription unit tests** use a fake model. The `slow` test runs real inference.
- **Accuracy on real speech** (WER, language ID, DER, RTF) is measured with
  `scripts/eval.py` on a local consented set; see [EVALUATION.md](EVALUATION.md).
- **`test_offline_e2e.py`** runs whole sessions, live and batch, through the real
  Controller, Engine, Recorder, queue, outputs and diarization fallback with the network
  blocked: socket connects (loopback too), UDP sends, DNS lookups and launching programs
  raise and fail the test, naming the calling app frame. The only attempt allowed is the
  speaker-model loader's connection to Hugging Face, which must give up. C extensions
  that open sockets themselves aren't covered. The `slow` variants load the real Whisper
  models from disk (skipped if not cached); with the speaker model on disk too, they must
  make no attempt at all.
- To check a fresh speaker model on Windows, set `$env:RECANDCC_TEST_MODEL_DOWNLOAD='1'`
  and run `uv run pytest -m slow tests/test_offline_e2e.py -k verified_speaker`. It checks
  the pinned bytes and opens a fresh extractor with networking blocked on the warm pass.
  On macOS, prefix the same test command with `RECANDCC_TEST_MODEL_DOWNLOAD=1`.
- On Windows, run `uv run pytest -m slow tests/test_windows_live_integration.py --no-cov`
  for real CPU inference on locally synthesized speech. It uses the default model and Microsoft
  desktop SAPI voices. A missing Russian desktop voice skips only the bilingual case.
  Run again with cached weights for the offline check. To collect private timings add
  `-o junit_family=xunit1 --junitxml=<private-path>`. Publish only scalar counts, scores and
  timing values. Keep XML, logs and transcript files local. Visible captions and physical
  capture have their own evidence in #5.
- **`test_mac_native.py`** runs only on macOS when `bin/rcc-audiotap` exists. It plays
  audio with `afplay`/`say` and checks that it is detected and captured.
- **Type checking**: `pyright` in basic mode over `src/` (config in `pyproject.toml`). CI runs it
  on Linux and Windows with each platform's installed dependencies. Platform-specific imports use narrow `# pyright: ignore[...]` comments
  (file-level for the PyObjC modules, which have no stubs). Fix real errors; suppress only
  with a rule name and a reason.
- **Traceability:** each test file's docstring names the user stories it covers
  (`Stories: US-03, US-06.`), matching [requirements/traceability.md](requirements/traceability.md).
  Every test file needs that line; tooling tests say `Stories: none.`.
  `test_traceability.py` fails when a story has no tests, a listed test doesn't exist, or a
  docstring disagrees with the table. A new behaviour gets a story in
  [requirements/stories.md](requirements/stories.md) (or a criterion in an existing one).

CI (`.github/workflows/ci.yml`) runs lint on Linux and the fast suite on macOS and Windows.
It uses `--locked`, so commit `uv.lock` with every dependency change (`uv add` / `uv lock`);
Dependabot (`.github/dependabot.yml`) proposes weekly updates.

**Coverage.** Every `pytest` run prints a coverage report (`pytest-cov`, configured in
`pyproject.toml`). CI fails the fast suite below the floor (`--cov-fail-under=70` in
`ci.yml`); local runs only report, so a full local run can pass below the floor. The AppKit/pystray shells
(`ui/mac.py`, `ui/tray.py`, `ui/captions_mac.py`, `ui/toast_mac.py`) and `cli.py` are not
counted; keep their logic in `ui/common.py` / `ui/captions.py` so it's testable. Raise the
floor when you add tests; never lower it to get a PR green. Check it locally with
`uv run pytest --cov-fail-under=70`. Windows sits lower than macOS (macOS-only tests skip), so
watch the Windows number in CI.

## Useful commands while developing

For a Windows release, follow the [Authenticode verification procedure](windows-signing.md)
to check publisher identity, timestamps and the final file digest.

The user-facing `recandcc` subcommands are documented in the README's
[Command line](../README.md#command-line) section; the list below is developer-only.

```bash
uv run recandcc monitor                       # watch detection/classification live
uv run recandcc record --seconds 10 --no-mic  # end-to-end check of capture + transcription
bin/rcc-audiotap permissions                  # TCC status (as seen by the calling app!)
bin/rcc-audiotap hotkey "<ctrl>+<alt>+f9"     # register a shortcut, prints a line per press
bin/rcc-audiotap capture | head -c 64000 > x.raw   # 1 s of f32le 16 kHz mono
tail -f ~/Library/Logs/RecAndCC/recandcc.log
```

### Live captions demo

`scripts/captions_demo.py` shows the macOS captions panel (`ui/captions_mac.py`) without
recording anything. It posts fake `live_start` / `live` / `live_end` events (English and
Russian lines, one per second for ~15 s) through a queue drained by a 0.5 s rumps timer,
the same way `ui/mac.py` does, then quits after the panel auto-hides.

```bash
uv run python scripts/captions_demo.py                       # watch it on screen
uv run python scripts/captions_demo.py --seconds 30 --interval 0.5
uv run python scripts/captions_demo.py --snapshot /tmp/cc.png           # PNG after the end
uv run python scripts/captions_demo.py --snapshot-live --snapshot /tmp/cc.png  # PNG while live
```

`--snapshot` renders the panel window in-process, so it works without Screen Recording
permission for the terminal. The line formatting, ordering and trimming logic lives in
`ui/captions.py` and is covered by `tests/test_captions.py`.

Permissions are tracked per app. When you run things from a terminal, the terminal app is the
one asking. Test permission flows through `RecAndCC.app`.

## Build report

`scripts/report/` turns the repository's own record into one self-contained HTML page: pull
requests, issues, CI and Cursor review runs from GitHub, Claude trailers from `git log`, and
token usage from the local Claude Code session logs (counts only, never prompt text).

```bash
./scripts/report/refresh.sh        # writes .report/report-data.json, report.html, artifact.html
```

`collect.py` gathers everything into `report-data.json` (GitHub responses are cached under
`~/.cache/recandcc-report/`, so a refresh only fetches what changed); `render.py` builds the
page from that file alone, so every number and sentence comes from one place. `refresh.sh`
reads `GH_TOKEN`, or `git_api_key_0307` from `~/.env`, and prints what moved since the last
run. `artifact.html` is the same page without its `<html>` wrapper, for hosts that add
their own. `.report/` is git-ignored. Claude cost is an estimate at
Anthropic list prices (the table is in `collect.py`).

### Reproducing the project retrospective

The retrospective compares the original product goals with delivery and Windows hardware
evidence. The 17 November 2026 analysis and its 27 figures sit alongside seven project and
Windows plots. Four plots and the appendices use the 4 December GitHub snapshot.
The Whisper chart uses fixed, separately dated public measurements in
`scripts/report/edition_plots.py`. The edition inputs are
the byte-pinned archive under `docs/reports/archive/`, the collector JSON and a private
release record. From a repository checkout, capture the three matching ledger references
and the exact collector bytes together.

**Reproduce the published HTML.** Place the original private collector JSON and release
record in `.report/data.json` and `.report/release.json`. Run the following offline and
compare the result with the checked-in standalone page.

```powershell
uv run --no-sync python scripts/report/edition.py --data .report/data.json --release .report/release.json --out-dir .report/edition
if ((Get-FileHash .report/edition/report.html).Hash -ne (Get-FileHash docs/reports/workshop.html).Hash) {
    throw "Generated page differs from the checked-in report"
}
```

**Collect a new snapshot.** Use the authenticated GitHub CLI for this online step.

```powershell
$env:PYTHONUTF8 = "1"
$before = ((git ls-remote origin refs/heads/main) -split "\s+")[0]
uv run python scripts/report/collect.py --cache .report/cache --out .report/data.json
if ($LASTEXITCODE) { throw "GitHub collection failed" }
$after = ((git ls-remote origin refs/heads/main) -split "\s+")[0]
$ledger = git rev-parse origin/main
if (!$before -or $before -ne $after -or $after -ne $ledger) { throw "Collect again with stable main" }
$data = Get-Content -Raw -Encoding utf8 .report/data.json | ConvertFrom-Json
$capture = ([datetimeoffset] $data.generated_at).UtcDateTime
$stamp = $capture.ToString("yyyy-MM-dd'T'HH:mm:ss'+00:00'", [cultureinfo]::InvariantCulture)
$record = @{ record_sha256 = (Get-FileHash .report/data.json).Hash.ToLowerInvariant()
    github_calls = $data.sources.github_calls; captured_at = $stamp
    ledger_sha = $ledger; remote_before = $before; remote_after = $after }
[IO.File]::WriteAllText("$PWD/.report/release.json", ($record | ConvertTo-Json), [Text.UTF8Encoding]::new($false))
uv run python scripts/report/edition.py --data .report/data.json --release .report/release.json --out-dir .report/edition
```

Copy the reviewed `report.html` to `docs/reports/workshop.html`. Use `artifact.html` for a
host that supplies its own HTML wrapper. Verify their SHA-256 values against the adjacent
manifest. Open the standalone file offline, check the plot tables with the keyboard and try
the appendix filters at desktop and phone widths. This edition requires a collecting clone
with no matching saved Claude sessions. That was the case for the December snapshot, so its
cost estimate is unavailable. New usage data needs a separate pricing and privacy review.
Keep raw inputs, API caches and the release metadata private.

## Windows process-loopback hardware check

On Windows 11, the following optional test opens and starts a process-loopback client
twice for a new idle child owned by the test. It stops before the first packet read.

```powershell
$env:RECANDCC_TEST_PROCESS_AUDIO = "1"
uv run pytest -m slow tests/test_windows_process_activation.py
Remove-Item Env:RECANDCC_TEST_PROCESS_AUDIO
```

The packet reader requests shared 16 kHz mono PCM. If Windows rejects that format,
it activates a new client with the shared 44.1 kHz stereo PCM format and zero
duration used in the [Microsoft sample](https://github.com/microsoft/Windows-classic-samples/blob/main/Samples/ApplicationLoopback/cpp/LoopbackCapture.cpp).
Each packet carries its frame count, native flags, device position and QPC timestamp.
A full application queue ends the current capture attempt without delaying Windows.
The converter brackets the native QPC against the recorder's monotonic clock.
It uses arrival time for invalid timestamps and can use recent frame positions
when Windows flags a timestamp error. Fake-clock tests cover timestamp recovery,
independent clock origins and audio arriving after previously emitted silence.

Run `uv run pytest -m "slow or not slow" tests/test_windows_process_clock.py`
for the device-free clock tests. They check transitions in synthetic audio at ±1%
clock skew and the spectrum of a 523 Hz tone at ±200 ppm. These converter tests
cannot verify a physical output switch or explain the
[two-output VM result](https://github.com/Galina-Blokh/rec_and_cc/issues/209#issuecomment-7836604234).

## Third-party licences (transcript export)

The DOCX/PDF export (`recandcc export`, #4) adds these dependencies, all imported lazily:

| Package | Licence | Used for |
|---|---|---|
| fpdf2 | LGPL-3.0 | PDF output |
| python-docx | MIT | DOCX output |
| uharfbuzz | Apache-2.0 | text shaping for Hebrew in the PDF |
| fonttools | MIT | font subsetting and glyph checks (via fpdf2) |
| lxml | BSD | XML for python-docx |
| defusedxml | PSF | via fpdf2 |
| pypdf | BSD | dev only: reads PDFs back in tests |

fpdf2 is LGPL-3.0: it is imported dynamically and used unmodified. When the app is
distributed (for example as a frozen bundle), users must be able to replace fpdf2 with their
own build of it, so keep it a separate, replaceable package and don't patch it. Any packaged
build (e.g. PyInstaller) must keep fpdf2 replaceable the same way: a one-dir bundle with fpdf2
as a separate package, not statically merged into the app, per LGPL-3.0 section 4. Owner
decision 2026-10-27: keep fpdf2.

For Windows packaging, [inventory the staged binaries and notices](windows-payload-inventory.md)
before signing and retain the inventory with the build evidence.

## Conventions

- Python 3.12, type hints, docstrings; `ruff` (line length 100) for lint and format.
- Modules depend only on `models.py`, `config.py` and the `base.py` interfaces, never on each
  other's internals. Platform code is imported lazily through `create_*()` factories.
- Never block a real-time audio thread or the UI main thread. Use queues and worker threads.
- Logging goes through `logging` (`recandcc.*` loggers), never `print`, outside `cli.py`.

Packaging spike (ADR 0011, follow-up 3): `uv run python scripts/pyinstaller_spike.py` (macOS only) builds an unsigned PyInstaller bundle into the gitignored `build/pyinstaller-spike/` and prints size and start-up timings; it never touches `RecAndCC.app`.

On Windows, executable CLI commands hold a per-user named mutex for their lifetime.
Setup checks it before changing the installation. If setup is active, retry the
command after it closes. This also covers source checkouts and direct Python calls.
