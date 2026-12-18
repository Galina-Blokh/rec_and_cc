# Changelog

All notable changes to RecAndCC are documented here. The format is based on
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- Windows 11 can record an identified application process tree when
  `detection.system_audio_scope = "app"`. The tray reports scope fallbacks, and session
  metrics record the effective scope and process-loopback interruptions (#209).
- Open **Settings…** from the Windows tray to edit the common recording, language and
  transcription options. **Edit config.toml** opens the complete configuration (#206).
- Opt in to date- and topic-named meeting folders after a summary on Windows or macOS with `summary.rename_folder` (#198).
- A later summary can move a finished meeting after a local writer exits unexpectedly. Recording, transcription and deferred speaker labels keep their folder until their last write. Finished folders with an unverified older recording lock stay in place (#255).
- Cloud summaries in the menus (macOS and Windows tray): **Summaries with** picks this computer, ChatGPT
  or Claude; **Sign in** opens the provider's key page and keeps the key in the keychain; a summary
  without a key opens the same sign-in once and is written after the key is saved (US-36, #177).
- An unsigned, per-user Windows installer recipe for acceptance testing. Its versioned
  runtime uses a stable tray and CLI launcher. [Build instructions](docs/windows-installer.md).
- Opt-in cloud summaries: `[summary] provider = "openai"` (ChatGPT) or `"anthropic"` (Claude)
  writes `summary.md` from the transcript of that meeting, with timestamps, a prompt and the
  template's sections. Off by default; the API key is kept in the OS keychain (US-36, #177).
- Live captions label other speakers `Speaker 1`, `Speaker 2`, … within a session instead of
  `Others` (`diarize.live_speaker_labels`, on by default; display only, uses the downloaded
  speaker model) (#1).
- Custom DOCX/PDF export templates (`[export] template`): title format, section order and
  headings, header/footer line, from a local TOML file; unchanged without one (US-25, #4). `###` headings in `summary.md` now parse as their own level (`h3`) so they no longer start the action items.
- Windows tray: "Recent transcripts → Name speakers…" (with `speaker_names = true`) and
  "Forget all voices…" (confirmed), the same Controller calls as the macOS menu (#1).
- Opt-in semantic transcript search (`[search] semantic = true`): a pinned, checksum-verified
  multilingual sentence model, downloaded once, merged with full-text results (#4).
- Repeated semantic searches reuse an in-memory vector cache instead of re-reading every
  stored vector from SQLite (up to 100,000 segments, ~190 MB at most; larger indexes stream as
  before); it is dropped whenever vectors change, semantic is turned off, or it is unused for 15
  minutes (#4).
- Meeting summaries on Windows and Linux: the CPU runs a pinned, checksum-verified int4 ONNX
  build of Qwen2.5 1.5B Instruct through ONNX Runtime (the default Qwen3.5 4B has no CPU
  build and maps to it), downloaded once (~1.8 GB); Apple silicon keeps MLX (#4).
- RecAndCC is licensed under the Apache License 2.0 (`LICENSE`, `NOTICE`); completes #17.
- Per-language summary models (`summary.language_models`, default `{}`): e.g. Hebrew
  meetings summarised by the pinned, Apache-2.0 `mlx-community/Qwen3.5-4B-MLX-4bit`
  (thinking off), with a fallback to `summary.model` if it can't load (#6, #4).

### Changed
- New Windows configs default to Ctrl+Shift+R for recording (#5). Existing configs keep
  their saved shortcut. Remove the `hotkey` line or set it to `"<ctrl>+<shift>+r"` to
  adopt the new default. To keep this combination in other apps, set `"<ctrl>+<alt>+r"`
  or disable the shortcut with `""`.
- Documented the Windows 11 in-place upgrade and the clean standard-user installation,
  repair, upgrade, rollback and uninstall checks (#210).

### Fixed

- Windows now applies `ms-teams` recording rules to the packaged Teams microphone as
  well as playback. The microphone label changes from `msteams` to `ms-teams.exe`.
  A lingering consent entry alone no longer prolongs a call after playback ends.
  Check [the rule precedence and older selectors](docs/CONFIGURATION.md#packaged-teams-on-windows)
  if you customized Teams detection (#289).
- Windows per-app audio now adjusts gradually for sustained clock drift. Late
  packets that overlap silence already written to the track lose the overlapping
  samples, keeping the remaining audio in sync (#283).
- The unsigned Windows installer no longer embeds build-machine file timestamps
  that changed the installer hash for identical input files (#278, part of #210).
- On Windows, stopping or discarding a recording closes its captions and retires the
  pending Ask prompt. Late transcription results can no longer reopen a finished session's
  captions. Discard restores the previous kept session in **Open live transcript**.
- Windows live captions keep Hebrew letters and embedded Latin identifiers in reading
  order when a phrase mixes Hebrew, English and numbers (#279).
- The Windows **Summaries with** menu now labels the local provider **This PC (local)**. The
  shared welcome text also uses the Windows device name.
- Windows runtime builds now use the same committed wheel and lockfile inputs under either
  Git `core.autocrlf` setting (#210).
- The Windows release verifier checks the embedded signer and timestamp even when
  Windows also finds a catalog signature for the file (#284).
- Windows launch at login preserves a registry entry owned by another command or checkout.
- Use CPU transcription when `device = "auto"` finds an incomplete CUDA runtime on Windows (#215).
- Restore the first-time speaker model download for diarization using the original verified weights.
- Preserve Unicode paths and values when redirecting `recandcc config` on Windows (#222).
- Keep Windows tray menus usable across status refreshes. A stale Start, Stop, caption or
  login toggle cannot change a newer recording or setting (#208).
- Keep the Windows tray running after answering an Ask-mode recording prompt (#213).
- Windows dual-track recordings and live captions share one timeline. When the microphone
  opens later, `me.wav` begins with the matching duration of silence (#224).
- Windows loopback recordings use native packet times when playback resumes, keeping a
  quiet interval from shifting the next speaker's words earlier in the recording (#227).
- A hung network-volume probe no longer blocks the warning for other folders (one probe per
  folder, capped; local results are cached) (#110).
- Settings errors before the save (temp dir, snapshot file) say "couldn't open settings"
  instead of blaming the transcripts folder; the never-blocks test has a wider margin (#109).

### Security
- CI installs exactly what `uv.lock` pins (`uv sync --locked` / `uv run --locked`), and its
  GitHub Actions are pinned to commit SHAs.
- Dependabot opens weekly, grouped update PRs for GitHub Actions and Python (uv) dependencies.
- Whisper models (MLX and faster-whisper) are downloaded at pinned Hugging Face commits
  (`src/recandcc/transcribe/revisions.py`); offline loading uses the same pinned snapshot.
- Ruff's bandit rules (`S`) run in CI; every exception is justified inline or scoped per file.
- Folders created for recordings and transcripts are owner-only (`0700`).
- Speaker-model downloads refuse non-HTTPS URLs (in addition to the SHA-256 check).
- Every Whisper model the docs offer (`tiny` to `large-v3-turbo`, both backends, and the
  `large`/`turbo` aliases) is pinned to a commit; an unpinned or custom repo that isn't on
  disk is refused unless `transcription.allow_unpinned_models = true` (#48).
- A model already on disk that fails to load no longer triggers an online re-download; only
  a genuine cache miss goes online (#47).
- Offline is enforced end to end: a test runs whole sessions with sockets, DNS, UDP and
  subprocesses blocked (#49).
- A warning when the output folder is synced to iCloud, OneDrive, Dropbox, Google Drive or
  Box, in the log, the menu and `recandcc config`; the default folder is unchanged (#43).
- "Open transcripts folder" creates the folder owner-only, like session folders (#32).

### Added
- **Settings…** menu item (macOS): a SwiftUI window, `rcc-audiotap settings`, for mode, folder, languages, keep audio, live captions and speaker names (US-30). Rebuild the helper with `./native/macos/build.sh`; an older helper falls back to opening `config.toml`.
- Per-language model routing, opt-in: `transcription.language_models`, e.g.
  `{ he = "ivrit-ai/whisper-large-v3-turbo-ct2" }`, transcribes Hebrew regions (live and
  final) with the Hebrew-tuned ivrit.ai Whisper, pinned for faster-whisper and MLX, loaded on
  first use; other languages keep the default model (#6).
- `SECURITY.md`: how to report a vulnerability and a threat-model summary.
- README "Privacy & consent": consent laws, where data lives, retention, deleting everything.
- This changelog.
- Search across all transcripts with a local SQLite FTS5 index: `recandcc search` and a
  menu item (#59).
- "Meeting notes…" in the menu and the Windows tray: past sessions newest first, with
  open transcript / summary, reveal, rename (`title` in `session.json`) and delete to the
  Trash (#4).
- Opt-in local meeting summaries (`[summary] enabled = true`, Apple silicon): `summary.md`
  with a short summary and action items after each transcript, from a pinned Apache-2.0
  model via mlx-lm (Qwen3.5 4B by default, see Changed); `recandcc summarize <session_dir>` (#4). The
  larger Qwen2.5 3B is also pinned and selectable with `[summary] model`, but its Qwen
  Research licence allows non-commercial use only: it also needs
  `accept_qwen_research_licence = true` (a TOML boolean). Because of that licence, any
  config with the 3B and without that key, whether saved while it was the default or
  chosen by hand, is migrated to the default: the app rewrites `summary.model` in
  `config.toml` and shows a one-time notice. While only the pinned 3B is downloaded, the 3B is
  kept (offline summaries keep working) and a one-time notice explains how to switch.
  Afterwards the old ~1.7 GB cache can be deleted. The models are pinned to a Hugging Face
  commit (no separate checksum check).
- Speaker names that carry over between sessions, from opt-in local voice profiles; name a
  speaker once from the CLI (#62), or from the macOS menu ("Name speakers…", "Forget all
  voices…").
- `recandcc speakers` suggests a name when a speaker introduces themself in their first
  2 minutes (English, Russian, Hebrew); only a hint, nothing is stored (#1).
- Hebrew in `transcription.languages`, with right-to-left captions and transcripts (#60).
- Record only the app that triggered a session with `detection.system_audio_scope = "app"`
  (macOS per-app audio tap) (#63, #65).
- `scripts/eval.py`: WER per language, language-ID accuracy, DER and RTF on a local,
  consented speech set; see `docs/EVALUATION.md` (#34). `--live` adds live caption latency
  (p50 / p90 / max) by replaying each clip through the live transcriber (#13).
- Requirements docs: intent, user stories with acceptance criteria, and a traceability table
  from stories to modules and tests, checked by a test (#33, #35).
- ADR 0011: stack and packaging after v0.1 (Proposed) (#57).

### Changed
- Document the 2026-12-04 Windows 11 hardware checks and open verification steps in
  [the evaluation](docs/EVALUATION.md#windows-11-hardware) (#5).
- Meeting summaries default to Qwen3.5 4B (`mlx-community/Qwen3.5-4B-MLX-4bit`, Apache-2.0,
  pinned) instead of Qwen2.5 1.5B (maintainer decision, part of #4). Why: on the synthetic
  mixed en/ru 1-hour fixture (`tests/test_summary_timing.py`) the maintainer's measurement was
  that the 1.5B found none of the 3 planted action items, the 3B said "None.", and the 4B found
  all 3. A re-run on this fixture listed all 3 distinct planted tasks (its two Russian turns
  restate two of them). Cost: a ~3.0 GB download instead of ~0.9 GB, ~2.9-3.4 GB peak RAM
  (2.9 GB measured on one machine), and summaries about 2.5x slower than with the 1.5B. Migration: a settings file that still holds the 1.5B (saved while
  it was the default) moves to the 4B once, at the first start, recorded by a
  `.summary-1p5b-migrated` file next to `config.toml`; a 1.5B set by hand after that is kept,
  cached or not. Until then, the offline guard keeps the 1.5B while it is cached and the 4B
  isn't, with a one-time notice. The 3B's migration now targets the 4B too. Hebrew
  `summary.language_models` routing now hits the default anyway, so that entry is redundant
  unless `model` changes.
- The macOS environment no longer installs torch (#69) or numba, llvmlite and scipy (#77),
  which mlx-whisper declares but RecAndCC never uses: `.venv` shrinks from 1.3 GB to
  559 MB (part of #3).
- Menu-bar presentation logic moved out of the AppKit/pystray shells into `ui/present.py`,
  so it is unit-tested on every platform (#67).
- CI type-checks `src/` with pyright and enforces a 70 % coverage floor on non-UI code
  (#36, #54, #55).

### Fixed
- Semantic search (#4): a hand edit of `[search] semantic = false` stops the embedding worker
  and model download at once (not at the next search); a non-boolean value such as `"false"`
  is treated as off with a warning; a download paused right before its last block no longer
  ends in an HTTP 416 and a re-download; a meeting deleted while it was being embedded can't
  leave its text in the index; `recandcc search` leaves the download to a running app and
  waits at most 15 s for another process's download.
- A recording cut off by a crash, force-quit or power loss is transcribed at the next start:
  its end time comes from the audio on disk, and `session.json` marks it `recovered`. A full
  disk at stop no longer keeps a session's end time off disk (#150).
  A recovered session follows the normal retention rules: if it is already older than
  `audio_retention_days`, the next hourly retention run deletes its audio once it is
  transcribed. `recandcc record` keeps a `.recording.lock` in the session folder while it
  records, so the app never finishes that session early.
- PDF export no longer silently drops characters its font lacks: bidi controls are stripped
  and emoji or other uncovered glyphs become a visible placeholder (part of #4).
- A summary stays at the top of DOCX/PDF exports after a speaker rename or call-app names:
  freshness follows the transcript text (`.summary-source` fingerprint), not its mtime (audit
  by rec-and-cc-7e). The CLI `recandcc name-speaker` still marks the summary pending so the app
  redoes it; the menu rename and call-app names keep the existing summary, whose text may still
  mention the old label. A `null` segments list or an empty/unreadable `.summary-source` falls
  back to the mtime rule (Fable review).
- With `keep_audio = false`, audio left behind by a quit during slow diarization or a failed
  delete is removed at the next start (#45).
- A discarded session is never transcribed later, even if deleting it failed; the delete is
  retried at startup (#46, #56).
- A stalled disk (network volume, slow USB, sleep) no longer grows memory without bound or
  freezes the app when a recording stops: each track buffers at most 120 s for its writer
  (overflow is logged and written as silence, so the tracks stay aligned), and stopping waits
  at most 15 s before the writer finishes the file in the background (#150).
- Such a session is transcribed only once its audio is final (never from a half-written
  WAV), and a notice says when a stalled disk cost audio (#150).

## [0.1.0] — 2026-10-26

First version: a local, private, always-on recorder and transcriber for calls, meetings and
videos.

### Added
- **Recording**: system audio ("Others") and microphone ("Me") as separate tracks, on macOS
  through a small Swift helper (`rcc-audiotap`, Core Audio process taps) and on Windows
  through WASAPI loopback (untested on real hardware).
- **Detection**: recognises calls and media playback per app, with modes Off / Ask / Auto,
  per-app overrides and ignore lists. Ask mode starts recording immediately and asks whether
  to keep it. A call that starts during a media recording is followed.
- **Transcription** with Whisper (`large-v3-turbo` by default): VAD chunking, per-region
  language detection among the configured languages, mic echo removal, output as
  `transcript.md`, `.json` and `.srt`.
- **Live transcription** while recording, with a floating live-captions window.
- **Apple-silicon GPU** transcription via MLX, with CPU threads (language ID, VAD) alongside.
- **Speaker diarization** of the "Others" track (`Speaker 1`, `Speaker 2`, …), offline, with
  a checksum-verified speaker model.
- **Global start/stop shortcut** ⌃⌥R (Ctrl+Alt+R on Windows), configurable as `hotkey`.
- **Audio retention**: delete a recording's audio N days after transcription
  (`audio_retention_days`, menu → Delete audio after); transcripts are kept.
- **Offline**: once models are downloaded, nothing contacts the network.
- Menu-bar app (macOS) / tray icon (Windows), in-app toast notifications, first-run
  permissions dialog, launch at login, command line (`recandcc run|record|transcribe|monitor|
  devices|autostart|config`).
- macOS permissions survive code updates (reproducible, ad-hoc signed app bundle).
- **CI** on macOS and Windows, and an advisory AI review of every pull request by the Cursor
  agent (four parallel reviewers), hardened against prompt injection from PR content.
- **Crash reports** in a local `faults.log`, a **Reveal logs** menu item, and per-session
  pipeline metrics in `session.json` (#21).

### Fixed
- UTF-8 file I/O on Windows.
- Crash when requesting the system-audio permission.
- Media sessions stop sooner after playback ends; no false "permission missing" warning.

[Unreleased]: https://github.com/Galina-Blokh/rec_and_cc/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/Galina-Blokh/rec_and_cc/releases/tag/v0.1.0
