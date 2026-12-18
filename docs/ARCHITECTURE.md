# Architecture

> Why things are built this way, with the alternatives and measurements: [Architecture Decision Records](adr/README.md) (`docs/adr/`).

RecAndCC is a Python 3.12 application with a small native helper on macOS. It is organised
as independent modules that only talk to each other through the types in
`src/recandcc/models.py` and the interfaces in `capture/base.py` and `detect/base.py`. Each
platform implements those interfaces, so the engine, recorder, transcriber and UI are shared
across platforms.

```
                ┌──────────────────────── RecAndCC.app (macOS) ────────────────────────┐
                │  Contents/MacOS/RecAndCC   Swift launcher: TCC "responsible process" │
                │      └─ spawns ─► .venv/bin/python -m recandcc run                   │
                │                        ├─ spawns ─► rcc-audiotap monitor   (JSON/s)  │
                │                        ├─ spawns ─► rcc-audiotap capture   (PCM)     │
                │                        └─ spawns ─► rcc-audiotap hotkey    (JSON/s)  │
                └──────────────────────────────────────────────────────────────────────┘

  ActivityMonitor ──snapshot()──► Engine ──start/stop──► Recorder ──SessionInfo──► TranscriptionQueue
  (detect/*)          1/s         (state machine)        (capture/* → WAV)         (transcribe/*)
                                     ▲    │ events          │ frame tap                ▲      │
                                     │    ▼                 ▼                          │      ▼
                                     │  session start/end  LiveTranscriber ──finalize──┘   on_done
                                     │  ──────────────►    (transcribe/live.py)
                                     │                      │ live segments
                                   UI Controller (ui/common.py) ◄──────────────── notify, refresh
                                   + rumps (ui/mac.py) / pystray (ui/tray.py) + captions window
```

## Modules

| Module | Responsibility |
|---|---|
| `models.py` | Shared types: `Mode`, `Track`, `TriggerKind`, `AudioProcess`, `Segment`, `SessionInfo`, `SAMPLE_RATE` |
| `worker_claims.py` | Local worker ownership and directory transition locks, exposed through `models.py` |
| `config.py` | Dataclass config ⇄ TOML, defaults and app lists, platform paths |
| `detect/` | `ActivityMonitor`: which processes are doing audio input/output right now. `mac.py` (Core Audio process objects via helper), `win.py` (pycaw sessions + registry mic-in-use). `room.py`: opt-in room listening (mic + Silero VAD → "room speech active") |
| `capture/` | `AudioSource`: produces float32 mono 16 kHz frames. `mic.py` (sounddevice), `system_mac.py` (process tap via helper), `system_win.py` (endpoint loopback), `system_win_app.py` (process-tree loopback) |
| `recorder.py` | One session: sources → queues → WAV writer threads, live levels, silence tracking, frame tap for live transcription |
| `engine.py` | Detection state machine: classify apps, debounce, ask/auto/off, stop conditions |
| `sensitivity.py` | Pure functions: the outside/inside sensitivity settings and their presets → effective trigger thresholds |
| `transcribe/` | VAD chunking, language ID, parallel Whisper, merge + echo removal, md/srt/json output, background queue, live transcription (`live.py`) |
| `transcribe/chunking.py` | VAD speech regions and chunking of a track for parallel Whisper |
| `transcribe/merge.py` | Merges the `Me`/`Others` segments in time order and drops speaker-phone echo |
| `transcribe/output.py` | Writes `transcript.md` / `.srt` / `.json` (right-to-left marks for Hebrew) |
| `transcribe/queue.py` | Background transcription queue: one session at a time, in order |
| `transcribe/_align_np.py` | Pure-numpy word-alignment kernels (DTW, median filter) for the MLX path, replacing mlx-whisper's numba/scipy ones (wired in a follow-up) |
| `transcribe/diarize.py` | Offline speaker diarization of the `Others` track (the `Me` track too in room sessions: `engine.diarized_tracks`) (speaker embeddings + clustering) and `Others` → `Speaker N` relabelling of the final transcript; owns the CAM++ extractor shared with the live labels (`shared_extractor`); one-time, checksum-verified model download |
| `hotkey.py` | Global start/stop shortcut: parses `hotkey`, runs `rcc-audiotap hotkey` (macOS) or `RegisterHotKey` (Windows) |
| `cloudsync.py` | Is `output_dir` synced to iCloud / OneDrive / File Provider, or on a network volume (`statfs` / `GetDriveTypeW` / UNC)? Local checks only; the controller warns once per folder |
| `participants.py` | Opt-in sampler of the call app's participant list via `rcc-audiotap participants` (macOS Accessibility) |
| `permissions.py` | Query, request and open settings for mic and system-audio permissions |
| `native.py` | Locates the native helper binary (`rcc-audiotap`) |
| `settings_window.py` | Native Settings on Windows or a macOS helper. Each receives a settings snapshot. The controller validates the changed values and saves them under the configuration lock. |
| `retention.py` | Audio retention: deletes the WAV files of fully transcribed sessions (`audio_retention_days`); transcripts are kept. A session whose slow diarization still needs its WAVs (a fresh individual or legacy `.labels-pending` marker, written by the transcriber until the late relabel ends) keeps them |
| `ui/` | `common.Controller` (platform-independent glue) + `present.py` (pure presenter logic: menu titles and check marks, notice texts, the ask dialog script and its answers, toast placement) + `mac.py` (rumps) / `tray.py` (pystray) / `toast_mac.py`, thin shells that only apply it |
| `ui/notes.py` | Meeting notes (pure logic, no UI imports): scan session folders newest first, row texts, `summary.md` excerpt, rename (`title` in `session.json`), delete to the Trash (Foundation / `SHFileOperationW`) or via `discard_session`, the macOS dialog scripts; the Windows window is `TkNotes` in `tray.py` |
| `ui/captions*.py` | Live captions window: `captions.py` (pure logic: ordering, trimming, header, panel frame, speaker colours) + `captions_mac.py` (floating non-activating NSPanel); Windows uses a Tk window in `tray.py` |
| `ui/bidi.py` | Windows Tk captions wrap RTL text in logical order. Each Hebrew line gets its own right-to-left embedding for native layout. Other RTL languages use visual reordering. |
| `autostart.py` | LaunchAgent (macOS) / HKCU Run key (Windows) |
| `logging_setup.py`, `metrics.py` | Log file + crash reporting (`sys`/`threading.excepthook` → log with traceback, thread crash → `notice` toast at most once per thread name per minute; `faulthandler` → `<log dir>/faults.log`); per-session pipeline metrics in `session.json` `metrics` + one INFO summary line |
| `transcribe/voices.py` | Opt-in voice profiles (`speaker_names`): speaker names remembered across sessions, kept in the owner-only voices store. Per-meeting data follows the stable ID in `session.json` when its folder has a date, time and topic name |
| `transcribe/callnames.py` | Assigns participant names from the call app to `Speaker N` labels, only when nothing is left to guess |
| `transcribe/intro_hints.py` | Read-only self-introduction hints for `recandcc speakers` and conservative automatic rename plans |
| `transcribe/address_names.py` | Conservative rename plan from names the others address a speaker by (vote counting, no I/O, nothing logged) |
| `transcribe/speaker_names.py` | Before each summary, the summary model reads who is who from the conversation (JSON with a quote as evidence); only checked names survive (name and quote must be in the transcript, `Me` never renamed, no duplicates or conflicting introductions). `names.apply_names` writes them to every transcript format, then the summary reads the renamed transcript |
| `transcribe/names.py` | Apply clear introduction and addressed names to every transcript format after diarization/call-app naming and before summary callbacks; session labels only, no profile learning |
| `transcribe/export.py` | Export a finished session to `transcript.docx` / `transcript.pdf` (Hebrew right to left) |
| `transcribe/revisions.py` | Pinned Hugging Face commit revisions for every offered Whisper model (MLX and faster-whisper) |
| `transcribe/summary.py` | Opt-in `summary.md` (one section per template section, action items among them) with a local LLM via mlx-lm: English output for every spoken language (including chunk notes and cloud summaries), model routing by the meeting's main spoken language, map-reduce over chunks, pinned offline-first model load (`gpu.local_model_path`); `create_generator` picks mlx-lm on Apple silicon, else `summary_cpu.py` |
| `transcribe/summary_template.py` | The sections of every summary (one model call per section, local and cloud): `summary.template`, a local Markdown file, or when empty the built-in six sections (`default_summary_template.md`); read at each summary, invalid files fall back to the built-in with one warning |
| `transcribe/summary_cpu.py` | The CPU summary generator for machines without MLX (Windows, Linux): ONNX Runtime (`onnxruntime`'s CPU provider, with `tokenizers` for the prompt and the tokens) running a pinned, sha256-verified int4 ONNX build of Qwen2.5 1.5B Instruct, downloaded once to the app's model cache. It serves the default model on the CPU (the default is Qwen3.5 4B on MLX, which has no CPU build). It runs on the summary thread only, and its pause hook yields to a recording between tokens |
| `transcribe/summary_cli.py` | Opt-in summaries and speaker naming through the owner's signed-in coding CLI (`summary.provider` = `claude-code`, `codex` or `grok` via `cursor-agent`): one subprocess (its own process group, killed as a tree on timeout) per model call in an empty temp folder; Claude Code tool-free (no tools/MCP/user settings/skills), Codex and Grok macOS-only inside `sandbox-exec` denying home-folder and transcript reads; prompt on stdin (Grok: a file), never in argv; environment allowlist; answer from stdout (Codex: `-o` file); fixed error reasons only, never the CLI's output; Grok falls back past a usage limit |
| `transcribe/summary_cloud.py` | Opt-in cloud summaries (`summary.provider` = `openai` or `anthropic`): one HTTPS request per summary (plus one for speaker names when `names_from_transcript` is on, see `speaker_names.py`) with `urllib.request` (no SDK, no redirects, a 600 s idle timeout, two retries on 429 and 5xx, honouring `Retry-After`). The key comes from the OS keychain (`keyring`, service `RecAndCC`) or `RECANDCC_*_API_KEY`; errors raise `SummaryUnavailable` without the key or any text. summary.py builds the prompt and the timestamped transcript (`cloud_answer`) |
| `search.py` | Transcript search: incremental SQLite FTS5 index of `transcript.json` segments in the app-data dir (owner-only, never in `output_dir`); `LIKE` fallback without FTS5. With `[search] semantic`, segment embeddings (`seg_vec`) are fused with the BM25 ranking by reciprocal rank. Repeated queries score an in-process cache of the vector matrix plus each row's metadata (folder, time, speaker, text: no re-lookup by rowid), built lazily by a query once the embed worker is idle (one builder, non-blocking; chunked reads, so writers aren't held up) and capped at 100k rows: about 1.5 KB of float32 per 384-d segment plus ~0.3-0.5 KB of Python metadata and text, so ~190 MB at the cap (a cheap `count(*)` first, so an over-cap index never starts a build; the matrix is filled in place, no second copy). Every committed vector change (embed insert, reindex/delete of a session, semantic off) writes a fresh random token into `vec_version` in the same transaction and drops the cache after the commit (a generation counter refuses a cache built meanwhile); a query reuses the cache only while the token matches, so another process's writes (the CLI) are seen too. Triggers on `seg_vec` also replace the token, so an older app or CLI build on the same file (same schema version, unaware of the token) still invalidates the cache; the schema version is not bumped because a bump drops and re-embeds every transcript, and two builds with different versions would keep dropping each other's index. The cache holds each segment's text as well as its vector; the first semantic query after a change builds it on the query's own thread (the UI never waits: search runs off the main thread), a one-off delay that can take a few seconds on a large index. Turning semantic off releases it, and so does 15 idle minutes (`release_idle_cache`, called by the hourly index sync on the retention thread; the generation bump makes a build in flight discard its result; the next query rebuilds). No fresh cache (worker running, another build, over the cap, a write during the build): the query streams the vectors from SQLite as before; an index that can't be cached (over the cap, foreign vectors) is remembered per token, so queries don't retry the build until a write changes it |
| `semantic.py` | Opt-in sentence embeddings: pinned, sha256-verified one-time model download, ONNX Runtime + `tokenizers` (already installed via faster-whisper); `embed()` blocks, so only worker threads call it, and it never downloads: the embed worker calls `prepare(wait)`, which downloads (outside every state lock, under a download lock) and loads, polling the `busy` signal between steps and per block so nothing starts during a recording. One lock order (`_load_lock` -> `_compute` -> `_lock`; `_lock` is held only for assignments) and `close()` takes only `_lock`: it unloads the model, cancels a load or download in flight (a generation counter) and resets failures without waiting, and `search.default_index` closes the dropped embedder under its own lock only if no concurrent call re-attached it (`close` never waits, so that is safe). `embed_query` (the search path) returns None instead of waiting when the indexer holds `_compute`, and a busy index skips the meaning ranking: search is full-text only then. The download runs under a cross-process file lock (`models/.download.lock`; fcntl / msvcrt) with a per-process `.part.<pid>` temp file. A load that fails with an OS-level error (file locked by antivirus, permissions, sharing violation) is soft: quick retries, then a 60 s backoff; only a verified file the runtime rejects as invalid marks the model broken until the next `close()` |
| `cli.py` | `recandcc` command line |
| `__main__.py` | `python -m recandcc` entry point |
| `native/macos/AudioTap` | SwiftPM package: `rcc-audiotap` helper + `RecAndCC` app launcher |

Meeting lists sort each day by recorded start time. An open Notes row identifies its meeting by session ID, so a subsequent folder rename still opens the same meeting. Recent transcript and speaker actions also resolve a moved recording. Local logs redact topics in dated folder names, including paths in exception tracebacks. When `summary.rename_folder` is enabled, the summary worker takes the transcript naming lock and then the metadata lock for one exclusive same-day rename. The stored ID identifies the original folder. During a transcript rewrite, Windows holds the meeting directory open and macOS shares a lock on the day directory. Folder moves acquire a short cross-process filesystem lock after the naming and metadata locks. Each current worker can advertise a random individual claim in the meeting folder and hold its matching private cache file locked. An unlocked, verified local receipt proves the work ended. A missing or unreadable receipt, a foreign claim, or a legacy marker keeps the folder in place. Neither the claim nor its receipt stores meeting text. Recording CLI, stalled WAV writers, batch/live finalization, and delayed speaker labeling hold their own claims until their final file operation. A verified current record claim can also identify its original PID-only startup lock after a crash. Only its owner removes a claim. For synced libraries another device can only see claims that have already synced. Worker-cache files are private transient state and should be excluded from migration and backup restores. Retry waits occur after releasing both locks.

## Concurrency model

The app is built around one rule: **real-time audio threads never block**. Every slow step
(resampling, disk, inference, UI) sits behind a queue on its own thread.

The Windows tray poll thread delivers events and refreshes the icon and tooltip. The Win32
message-loop thread builds a native menu on open and owns its handle and callbacks until
the popup returns. An external state change is reflected on the next open.
On Quit, the tray requests dialog cancellation before leaving the message loop, then waits
up to two seconds for the settings worker to finish a pending Save. A stalled save can be
abandoned at exit. The config writer replaces the complete file atomically.

Windows Settings sends cancellation to the active validation notice and folder picker
before ending the main dialog. An unexpected native callback failure raises an OS error.
The tray adapter translates it into a frontend-unavailable event for the configuration editor.
Before it displays controls, the native worker measures the dialog against the monitor's
work area. It rebuilds an oversized form at a smaller point size so every control fits.
This affects only the Settings window and preserves the selected Windows font face.

| Thread / process | Does | Talks via |
|---|---|---|
| Windows process-loopback reader (MTA) | Verifies and pins the root, activates the client, copies and releases native packets. A full queue ends that attempt. A verified replacement can resume after a 0.25–2 s retry delay. | Bounded 512-item packet queue |
| Windows process-loopback converter | Places packets on the recording clock and fills missing intervals with silence. Stop waits up to 3 s for the reader and 2 s for the converter. | Recorder frame callback |
| Windows process scope check (short-lived MTA) | Validates whether an additional app belongs to the existing tree. | The engine waits up to 1 s for the result. |
| `rcc-audiotap capture` (process) | Core Audio IO proc → copy → conversion queue → stdout; silence-filler timer | pipe (raw f32le) |
| `rcc-audiotap monitor` (process) | Polls Core Audio process list | pipe (JSON lines) |
| `rcc-audiotap hotkey` (process) | Carbon `RegisterEventHotKey` + AppKit run loop; one line per press; exits on stdin EOF | pipe (JSON lines) |
| `rcc-audiotap settings` (process) | SwiftUI window in an `NSApplication` with a regular activation policy; started by the menu on a worker thread, one JSON line on close | JSON snapshot file in, stdout line out |
| Windows Settings worker | Owns the Win32 dialog, its nested picker and validation notice. The dialog uses the system font and its own DPI context. Its top-level window has no cross-thread parent. Captions and Ask continue on the Tk owner thread. | Posted messages for raise/close; the worker returns saved fields, cancellation or a native frontend failure |
| Windows CUDA probe (process) | Run one zero-input encoder check on the cached model | daemon child, phase byte and exit status; 30 s deadline |
| hotkey reader | Reads the helper (restart with backoff) / Windows: `GetMessage` loop for `WM_HOTKEY`; calls `Controller.hotkey_pressed()` (debounced 0.5 s → `start_manual`/`stop` commands + `notice` event) | engine commands, event queue |
| capture reader (per source) | Reads the pipe / PortAudio callback → `on_frames` (+ frame listeners, which only enqueue) | `queue.Queue` |
| WAV writer (per track) | Writes PCM_16 WAV, so disk I/O never stalls capture; backlog bounded (below) | owns its file |
| monitor reader | Parses JSON, keeps the latest snapshot (lock-protected) | `snapshot()` |
| engine | `tick()` loop: the only thread that starts/stops the recorder and the room monitor; on exit it calls the activity monitor's `release_thread()`, so per-thread resources (Windows COM) are released on the thread that created them; `shutdown()` then calls `close()` | command queue + one lock |
| room VAD (room listening on) | Mic frames (the capture thread only copies into the pre-roll ring and a queue) → Silero VAD per ~0.5 s step → sliding speech window | `SimpleQueue`; `triggered()` / `seconds_since_speech()` under its lock |
| transcription dispatcher | Processes sessions in order, one at a time: a full transcription, or the "finalize" job of a live session (waits for `LiveTranscriber.finish()`) | `TranscriptionQueue` |
| live worker (per recording session) | Buffers the tap's frames, VAD every 0.3 s, submits ended phrases, emits results, rewrites `transcript.md`, writes the final transcript | input `SimpleQueue`; callbacks |
| transcription workers (N) | Whisper chunks / live phrases from **both tracks concurrently** (shared by batch and live) | `ThreadPoolExecutor` |
| diarizer (1) + embedding workers (`min(6, cores // 2)`) | Speaker diarization of `others.wav`, one session at a time; then (if it finished late) rewrites the transcript with speaker labels | `Future` + done-callback |
| UI main thread | rumps/AppKit; drains an event queue every 0.5 s | event queue |
| UI workers | Permission checks, recent-transcript scan, `osascript` dialogs, transcript search (syncs the index, posts a `search` event), meeting notes scan / rename / delete (post a `notes` event; a delete also drops the session from the index) | event queue |
| search indexer (per finished transcript) | `TranscriptIndex.index_session` after `on_done`; with semantic search it wakes the single background `search-embed` worker per index (non-blocking guard; embeds outside the write lock in chunks of 64 segments, pausing while the engine is recording or asking (the `busy` signal, as for summaries), re-checks the transcript stamp and the setting before each insert; `search` never waits for it); errors logged | own SQLite connection |
| summary (1, only with `summary.enabled`) | Loads the summary LLM, writes `summary.md`, frees the model (and MLX's buffer cache); one session at a time, queued only once the transcript has its final speaker labels (`Transcriber.after_labels`: after a slow diarization's rewrite and the final introduction-name pass). A `.summary-pending` marker in the session folder lives from queueing until the summary is written or skipped; startup and idle UI refreshes queue marked sessions (not in flight, not waiting for labels; a session already queued is not queued twice). A `.summary-source` file holds a hash of the transcript's start/end/text (speaker labels excluded), written after `summary.md` (the old one is deleted first); exports show the summary only while it matches, so renames keep it, and without the file the summary-vs-transcript mtime rule applies. It never competes with a recording: while the engine is not idle (recording or asking) it waits before a session and pauses between model calls (chunk notes, summary, action items). Each call holds `gpu.MLX_LOCK`, which every MLX Whisper call also holds, for its prompt prefill (≤ 8,000 characters, ~1–2 s, in 512-token steps) and then per generated token, so the GPU is never driven from two threads at once and a post-session Whisper pass waits at most one prefill | `SummaryQueue`; with a cloud `summary.provider` each call is one HTTPS request from this thread (no GPU lock involved), and a failure skips the summary without a local fallback |

- The engine holds one lock and never makes a blocking call while holding it. UI actions
  (`start_manual`, `stop`, `respond`) are queued as commands, so only the engine thread
  touches the recorder.
- A track's writer backlog is bounded (`WRITER_BACKLOG_S` = 120 s of audio queued). On a
  stalled disk the capture thread keeps calling `put_nowait`; past the bound it drops the
  *newest* blocks (the queued audio is older and already in order) and keeps dropping until
  the backlog falls 10 s below the bound (at most half of it), so a disk slightly slower than
  real time gives one gap per stall, not choppy audio. It only counts them (no logging on the
  capture thread); the writer logs one WARNING per track and session, `finish()` the total.
  The dropped span is queued as silence once the writer catches up, so `me.wav` and
  `others.wav` keep one timeline; frames arriving after the stop sentinel count as dropped.
  Silence (padding, dropped spans) is queued as a sample count, not as zero arrays.
- `_TrackWriter.finish()` joins for 5 s + 0.1 s per second of queued audio, capped at 15 s.
  If the writer is still stuck it logs a WARNING and returns, so the engine thread is never
  frozen; the daemon writer finishes and closes the WAV itself when the disk recovers (a quit
  before that leaves the file without a final header). Session folders are unique, so a later
  session never shares a file with it. `stop()` judges such a track by the samples it received
  (its full timeline), never discards it as short or empty, and never deletes its folder.
- Such a session is "still writing" (an in-memory set in `models.py`, plus a `.writing` file
  as a hint for crash recovery) until a `writer-finalize` thread has joined its stuck writers.
  The transcription queue waits for it up to 10 s on its own thread, then moves the job to the
  back of the queue (dropped at shutdown, re-queued at the next start, where a leftover file
  doesn't block). Live captions don't flush/diarize it; the queue transcribes the final WAVs.
- `writer_dropped_s` per track goes into the session metrics; `Recorder.dropped_tracks()`
  makes the engine post one "Some audio was not recorded" notice after that stop. Frames that
  arrive after the stop sentinel (a reader outliving its stop timeout) count as `late_frames`,
  logged at DEBUG, not as dropped.
- AppKit objects are touched only on the main thread. Worker threads post events that the
  main-thread timer applies.
- Windows recording prompts share the captions thread's long-lived Tk interpreter. Tray events
  enqueue a prompt with its engine ID. Closing the prompt destroys only its Toplevel and
  cancels its timer. Captions and the recording continue on the same interpreter.
- Engine → Controller: `on_session_start(session)` / `on_session_end(session | None, kept)`
  run on the engine thread, outside the lock. They create / flush / cancel the session's
  `LiveTranscriber`; `on_session_end` runs before the session is queued or deleted.
- CTranslate2 releases the GIL, so the transcription workers run in true parallel. One
  `WhisperModel(num_workers=N, cpu_threads=T)` is shared by all of them.

## Key design decisions

### macOS system audio: Core Audio process taps (macOS 14.4+)
No virtual audio driver (BlackHole) and no screen-recording permission are needed. A
`CATapDescription(stereoGlobalTapButExcludeProcesses:)` captures everything the Mac plays
except the app itself, through a private aggregate device. The helper converts the audio to
16 kHz mono with `AVAudioConverter` and streams raw float32 to Python.

A process tap delivers **no IO cycles while nothing is playing**. To keep the "others" track
aligned with the mic track and continuous on disk, the helper fills those gaps with zeros,
paced by the wall clock.

With `detection.system_audio_scope = "app"` the engine passes the trigger app as an
`AppTarget` (pattern + pids) through `Recorder.start` to `create_system_source(target)`, and
the helper taps only those processes (`CATapDescription(stereoMixdownOfProcesses:)`). Each
second it re-matches the pattern and updates the running tap's description, so browser or
Electron helpers that start later are included; `pid` / `match` lines on its stdin add a
second app when a call upgrades a media session. No process object yet, or a failing
per-app tap, falls back to the global tap
([ADR 0012](adr/0012-per-app-system-audio-tap.md)).

### Permissions belong to RecAndCC, not Terminal/python
macOS (TCC) attributes permission requests to the *responsible process*. `RecAndCC.app`'s
executable is a tiny Swift launcher that `posix_spawn`s Python as a child, so the app stays
responsible, the prompts say "RecAndCC", and the grant survives restarts. The launcher sets
`RCC_APP_BUNDLE`. The helper deliberately lives **outside** the bundle in `<repo>/bin`: TCC
charges its audio access to the responsible app wherever the binary is. Keeping it out means
helper updates don't change the app's ad-hoc signature, which would make macOS treat
RecAndCC as a new app and drop its permissions.
System-audio permission status/request uses the TCC SPI (`TCCAccessPreflight` /
`TCCAccessRequest`, loaded with `dlopen`). If that SPI is missing, the helper falls back to
starting a tap, which triggers the system prompt.

### Global shortcut without extra permissions

NSEvent global monitors, CGEventTaps and pynput see every keystroke, so macOS requires
Accessibility / Input Monitoring for them. Carbon's `RegisterEventHotKey` only delivers the
one registered combination and needs no permission. It is still the supported API for this
(no modern replacement) and works in a background process with an AppKit run loop, which is
why it lives in the helper (`rcc-audiotap hotkey "<cmd>+<shift>+r"`): registered with
`kEventHotKeyExclusive`, so a combination another app already holds fails with a clear
`{"error":"taken"}` (exit 2) instead of silently sharing it. A registered hot key takes
precedence over the focused app's own shortcut. The helper matches the physical key, so the
shortcut doesn't depend on the keyboard layout (en/ru). Its stdin is a pipe from Python and
EOF ends it, so it never outlives the app. The Windows backend uses `RegisterHotKey`
(`MOD_NOREPEAT`) on a thread with a `GetMessage` loop.
New Windows configs use Ctrl+Shift+R. Global registration takes precedence over the active
application's normal keyboard binding. Existing configs retain their selected shortcut.

### Settings window: a helper subcommand, validation stays in Python
`rcc-audiotap settings --config <snapshot.json>` shows a small SwiftUI window (mode, output
folder, languages, keep audio, live transcription, live captions, speaker names, Whisper
model; the hotkey is shown read-only). The model picker offers only
`transcribe/revisions.OFFERED_MODELS` (every name pinned), passed in the snapshot as `models`;
`validate_settings` rejects any other name, so the helper can't introduce an unpinned repo.
The saved model is written to `config.toml` but not loaded: the shared `Transcriber` keeps
its model until the app restarts, when the usual lazy load (and, if missing, the one-time
pinned download) runs on a transcription worker, never on the UI thread. A notice says so.
`--config` is a JSON snapshot that Python writes to a private temp file, **not** `config.toml`:
Swift would need a TOML parser, and an unvalidated second writer. On close the helper prints
one line, `{"settings":"saved","values":{...}}` or `{"settings":"cancelled"}`. Python
(`settings_window.py`) runs it on a worker thread (`Controller.open_settings_async`, one
window at a time), checks the values with `config.validate_settings`, writes them with
`config.save_settings` (other keys kept; comments are not, as with every other write) and posts a `settings_saved` event;
the UI thread then applies them (`Controller.apply_settings`). A helper without the
subcommand exits 2 with no JSON, and a missing helper raises, both leading to a
`settings_fallback` event: a notice and `config.toml` opened in the editor. The window is
a separate process, so the main thread never waits on it. Effort: about 170 Swift and 170
Python lines; the protocol is one-shot, not the two-way JSON-lines channel of
[ADR 0011](adr/0011-stack-and-packaging-after-v0-1.md). The window is a regular-policy app
(Dock icon while open) and needs no permission.

The Windows settings form for [#206](https://github.com/Galina-Blokh/rec_and_cc/issues/206)
uses standard Win32 buttons, edit fields and combo boxes. Their accessible names and control
patterns come from the Win32 UI Automation proxy. The dialog manager handles Tab, mnemonics,
Enter and Escape. Each editable
field follows its label in the dialog template. The form returns values through the same
settings contract as the macOS helper. It retains configured languages outside the three
checkboxes and displays an existing custom model without adding it to the allowed models.

### Detection = who is doing audio I/O, not "is there sound"
Core Audio reports per process whether input or output is running
(`kAudioProcessPropertyIsRunningInput/Output`); Windows reports active audio sessions. The
engine matches bundle ids against call / media / ignore lists, requires 3 s of continuous
activity (debounce), and applies the per-app or global mode. Level-based silence (recorder
dBFS) is a second stop condition, for apps that keep the audio device open while paused.

Windows observations can carry a process creation time alongside a PID so a later
capture attempt can reject a reused identifier. A microphone-only observation can
provide that time when its executable path matches the Windows consent entry.

The process-loopback resolver verifies the observation against current processes and
checks active render owners on every active render endpoint. A second independent
matching renderer or an unattributed shared host makes the selection ambiguous.
A silent initial target requires one verified tree. A replacement must render again.
Windows includes every descendant of that root, including a different executable
launched by the chosen app. An independently launched process is outside its tree.

### Room listening: a pseudo-app `@room` with its own trigger kind
Opt-in (`detection.room_listening`), for conversations near the laptop that involve no app
(#2; the monitor, its ring buffer and session tap come from #58). `detect/room.RoomMonitor`
keeps a mic stream open while the engine wants it (room listening on, mode not `off`,
`record_mic` not `never`, nothing recording) and runs Silero VAD on ~0.5 s steps on its own
thread; the capture thread only copies frames into a pre-roll ring buffer and a queue. The
engine thread alone opens and closes it, never under its lock. Off means the mic is never
opened.

**Mic handoff.** A room session doesn't open a second mic stream: its `Me` track is the
monitor's own stream (`session_source()`), which replays the last
`max(room_preroll_s, room_window_s)` seconds and then continues with the live frames,
sample-exact, so the sentence that triggered it is kept. The recorder opens that track first
and starts the other tracks padded to its length, so they stay aligned. When the session's
mic track stops, the pre-roll and the speech history are cleared, so the next session
neither repeats this audio nor triggers on it. Before any *other* session starts, the
engine closes the monitor's mic (the recorder opens its own) and reopens it when idle again.

**Trigger kind.** `TriggerKind.ROOM` (not `MANUAL` or `CALL`) because the stop rules,
diarization and UI differ: there is no app, so a room session stops after
`room_stop_after_silence_s` without speech (VAD on the session's own mic stream) or by the
level rule (`stop_after_silence_s`), and the `calls` mic policy includes it. Everyone in the
room is on the mic, so diarization numbers the speakers of the `Me` track in room sessions.
After a call upgraded one (`SessionInfo.started_as_room`) both tracks are diarized, each on
its own: the room on `Me`, then the call on `Others`, whose numbers continue after the
room's (`transcribe/engine.py: diarized_tracks`). The replayed pre-roll is not counted as
writer backlog.

**Precedence.** In `tick()` sustained room speech is a candidate `@room`, appended *after*
the app candidates and only when nothing records or asks and **no other process is doing
audio** (even one the user switched off, stopped, or that is ignored, such as Voice Memos or
Spotify): the mic would hear exactly that. System chimes and alerts that only play
(`SYSTEM_SOUNDS`: notification center, system sounds, `coreaudiod`) are the exception, so a
notification doesn't cut a conversation. While another process uses the mic, the
monitor's mic is closed (nothing is heard or kept); while one plays, its pre-roll and speech
window are reset every tick, and once more on the first clean snapshot (detection lags the
audio by ~1-2 s), which must come before room speech can trigger. A running room session
stops as soon as a process uses the mic or plays audio that the user excluded, or room
listening is turned off; a call that may still upgrade it (debouncing, mode not `off`) and
an app that may record are allowed. Detection latency still lets up to ~2 s of excluded
audio into a running room session before it stops; a session pinned with the shortcut
(manual) skips these checks like any manual session. When a call upgrades a room session
that is still asking "Keep it?", the prompt follows the session, so Discard still discards
it. `started_at` is moved back by the replayed pre-roll. A room session records
`Others` (system audio) too, so a call can upgrade it without a gap. The writers keep
`max(room_preroll_s, room_window_s) + 5` s for listeners on room sessions, so live
transcription, which attaches after `recorder.start()`, still gets the whole pre-roll. The `@` keeps
`app_modes["@room"]` ("Always" on a room prompt) out of the substring matching of real apps.
A call that starts during a room session (a call app that uses the mic, or plays audio for
15 s, as in a muted call; a Slack or Teams notification plays for only a few seconds)
upgrades it like a media session (`recorder.upgrade_to_call`; the mic is already there) and
from then on the call's
inactivity rule applies; the monitor stays open because it is that session's mic. The
pseudo-app's "last seen" is refreshed while the room talks or a room session records, so a
session the user stopped or discarded stays suppressed until the room has been quiet for
`stop_after_inactive_s`. If the mic can't be opened, the engine retries after 60 s. An idle
room mic that delivers no frames for 10 s (the device went away) is closed and reopened at
once; if the new one stalls too, it retries after 60 s. A reopened mic counts as healthy
again only once frames arrive 10 s after the open, so a dead device that sends one block
while it opens still backs off. The menu
toggle goes through `Controller.set_room_listening`, which explains the always-on mic
indicator, battery and consent each time it is turned on; the same notice appears at every
start with room listening on and when a hand edit of `config.toml` turns it on.

### Sensitivity: thresholds scaled, not a new trigger
`sensitivity.py` maps `outside_sensitivity` / `inside_sensitivity` (0–100, unset = off) to the
existing thresholds with pure functions (#7). Inside scales `min_active_s`, which `tick()`
reads every poll. Outside scales `room_speech_s`, widens the window so that speech is at most
half of it (every setting stays reachable by a real conversation) and adds a noise-floor
margin. `RoomMonitor` gets the mapping as its `thresholds` callable and reads it on every VAD
step, so a preset change applies without reopening the mic and `room.py` doesn't depend on
`sensitivity.py`. The gate (`room.NoiseFloor`) runs on the `room-vad` worker before the VAD,
per ~0.5 s step: the step's VAD speech counts in full if the 90th percentile of its 32 ms
levels is at least the margin (12 dB at 0 down to 9 dB at 100) above the floor, otherwise
not at all and Silero is skipped. Per step, not per window, so the dips between syllables
don't cut a 65% conversation below the threshold. The floor is the 35th percentile of the
per-32 ms levels of the last 20 s, independent of the VAD: a conversation is at the floor over
half the time (pauses, syllable gaps), chatter of two or more people much less, so it sits
under a conversation but on top of babble. It falls within a few quiet seconds and rises
slowly; it restarts from the last 3 s when even their 30th percentile is more than half a
margin above it (carried into a louder place), is cleared when the mic opens, and when
`_on_frames` sees a wall-clock gap of over 5 s (sleep/wake). Outside a session that gap also drops the pre-roll and the speech history before the new block, so a session starting on wake never replays or triggers on pre-sleep audio; the floor reset is a marker through the VAD queue, so the callback never blocks. `reset()`, which the engine calls every tick while an app does audio, clears the floor in queue order too, so speaker bleed from playback is never learnt. Until 3 s of history exist nothing counts. The gate only decides what starts a session: while a room session's tap is attached, the worker skips it and freezes the floor, so the silence stop (`seconds_since_speech`) is plain VAD, as with no sensitivity set. The constants were
tuned on seeded syllabic speech, a brown-noise fan and 2/4/8-talker babble
(`test_sensitivity.py`). A room session's recorder replays the source's own pre-roll length
(`_Tap.preroll_s`) to live transcription. Unset keeps every code path as it was.
Not yet: live level meters, caption priority by sensitivity.

### Two tracks → speaker labels for free

A system source that requires asynchronous scope confirmation can start alongside the
mic. The track writer holds the converter's first audio blocks until the recorder knows the scope.
If confirmation fails, the recorder discards those blocks and reuses the writer and
original clock for system-wide output. The UI reports which output was available.

When a media source can capture one process tree and a different call app joins,
the recorder confirms the system-wide replacement before switching. The session
records the effective transition as `app→all` and the UI reports it. If the replacement
fails, the original tree continues and the UI names the call it could not include.

Mic → `Me`, system → `Others`. A mic track that joins mid-session (a media recording upgraded
to a call) starts with silence up to that moment, so both tracks share one timeline. If you use speakers instead of headphones, the mic also picks
up the other side. Echo removal drops a `Me` segment that overlaps an `Others` segment in time
and has similar text (`difflib` ratio ≥ 0.6).

For ordinary Windows dual-track recordings the recorder captures one monotonic origin
before opening WASAPI. Both input callbacks timestamp the first nonempty block and
account for its duration. The WAV writer and live/replayed listeners share the initial
offset. An idle loopback holds back one input buffer before filling silence, then adds
only the missing samples before the first real packet. Callback delivery and device
latency can still affect initial alignment. Room pre-roll follows its own timeline.

Windows loopback uses PortAudio stream timestamps to place packets after playback
resumes. When that clock is unavailable, the worker subtracts the last reported input
latency from delivery time, or one buffer if no latency was reported. Timing estimates
based on delivery include the local monotonic clock's resolution. Idle polling reserves
at least one input buffer and waits until 250 ms of silence is due before writing it.
At stop the worker pads to the stop time if the track has emitted data or silence.

On the tested endpoint the stream timestamp followed callback time minus a fixed latency.
A callback delayed beyond the gap threshold can therefore insert silence during continuous
playback. Further corrections use the first real packet as their reference. A late packet
keeps its PCM even if it overlaps silence that was already delivered. The
`recandcc.capture.system_win` logger at DEBUG records the resumed packet's target,
placement, inserted frames, overlap and native status on the resampling worker.

**Windows per-app timing.** On the converter thread, the next sample position
advances even when idle silence already covers the entire packet. This discards
overlapping late audio instead of shifting it later. A gap in device positions,
an adjacent timestamp jump over 25 ms or an idle fill resets the clock correction.

Some Windows process-loopback clients report an unchanged device position. For a
counter that has never moved since the format started, two equally sized packets
can use their native timestamps to establish continuity. Both timestamps must be
valid and the second must land within half a packet of the expected time, capped
at 5 ms. This lets the converter absorb small timestamp jitter. It can also smooth
over an unflagged gap below that bound. A discontinuity flag, an idle fill or a
format change still breaks continuity. Once the counter advances, the normal
device-position rule applies for the rest of that stream.

For continuous packets the converter averages the difference between native packet
start and output position over at least four packets and 0.5 seconds. It ignores
the first 3 ms of error and gradually changes the existing resampler's rate by
up to 0.4 percentage points per second, within ±2%. This can slightly change pitch.
The 16 kHz path uses linear interpolation without an additional anti-alias filter.
After a rate adjustment it keeps interpolating at the nominal rate to retain
fractional phase until the resampler is reset or restarted.
Invalid timestamps clear the current average and hold the last rate during continuous
capture. Frequent invalid timestamps can prevent updates. If a valid timestamp
diverges from the continuous output cursor by more than 250 ms, the converter starts
from the timestamp again. This may trim audio or insert silence. The `reanchors`
diagnostic counts these corrections separately from native discontinuities.

### Speaker diarization: `Others` → `Speaker 1`, `Speaker 2`, …
The system-audio track mixes everyone else on the call. Only the **final** transcript splits
it, and `Me` is never touched (`diarize.py`), except in a room session, where the `Me`
track is the one split (both tracks, numbered one after the other, when a call upgraded the
room session). Live captions are labelled separately (below):

1. Silero VAD (the one used for chunking) finds speech in `others.wav`. With the opt-in
   `diarize_overlap` ([ADR 0014](adr/0014-overlap-aware-segmentation.md)), pyannote
   segmentation-3.0 (6 MB ONNX, ONNX Runtime, 10 s chunks every 5 s over the speech) finds
   speaker-change points, where the regions are cut, and overlapped speech. Then ~2 s
   windows; without the segmentation model, fixed ~2 s windows of the regions.
2. One 192-d speaker embedding per window with **3D-Speaker CAM++** (zh+en "advanced",
   28 MB ONNX, Apache-2.0) through **sherpa-onnx**, on `min(6, cores // 2)` threads (ONNX
   Runtime releases the GIL).
3. Average-linkage agglomerative clustering on cosine distance of the windows ≥ 1 s. The
   number of speakers is picked adaptively ([ADR 0013](adr/0013-adaptive-speaker-count.md)):
   the k ≤ 20 with the best cluster silhouette (read off the linkage matrix as it merges),
   one speaker if no split scores ≥ 0.3, within the optional `min_speakers` / `max_speakers`
   hints; with fewer than 10 windows the fixed threshold 0.5 decides. Clusters with < 2 s of
   speech, shorter windows and overlapped windows join the nearest speaker (for an overlap:
   the dominant voice); overlapped windows are also left out of the voice centroids. Clustering 3000 windows (the
   subsample cap; an hour is ~1800) takes ~0.15 s.
4. Each `Others` segment takes the speaker it overlaps most (nearest one if none), numbered by
   first appearance. If only one speaker is found the label stays `Others`. A segment with
   ≥ 0.5 s of overlapped speech gets `"overlap": true` in `transcript.json` (only there).

**Live labels** (`live_speakers.py`, display only): after Whisper, the pool thread asks a
dedicated embedding thread (bounded queue of 8, dropped when full; same CAM++ model, loaded
only if already on disk, never downloaded) for the embedding of each `Others` segment ≥ 1 s.
The live worker then clusters them in time order: cosine ≥ 0.5 to a running-mean centroid,
else a new speaker, at most 8. Only the copies sent to the captions are relabelled; stored
segments, `transcript.md` and the final transcript are unchanged. Without the model, or for
segments without an embedding, captions keep `Others` (or the previous label, inherited only if
the previous segment ended within 1.5 s, else `Others`). One CAM++ extractor
is shared with the offline Diarizer (`diarize.shared_extractor`, loaded once per process;
live failures are remembered, no lock is held across `compute`, so a compute orphaned by a
closed session blocks nobody); requests past their 0.5 s deadline are skipped, where the
cold model load is not counted (at most 1.5 s, `LOAD_GRACE_S`), and a finished embedding wakes the live worker. Live numbers are
provisional: they come from incremental clustering and can differ from the final transcript's
labels (the offline diarization), e.g. one other voice is `Speaker 1` live but `Others` in
the final transcript. The captions colour each `Speaker N` from a fixed palette. Room sessions (and calls that started as a room) show no live
`Speaker N`, only `Me` / `Others`: the final transcript numbers `Me`'s speakers first, so live
numbers would not match; this is decided at session start, so a call upgraded to a room
mid-way keeps its live labels (and the final numbering may then differ from them). When the
session stops, the live worker does not wait for pending embeddings: it uses the ones already
done and shows `Others` / the previous label for the rest, so finishing is never delayed by
display labels. The shared
speaker model (~28 MB) stays loaded for the app's life, by design (it was already kept until
quit before); there is no idle unloading.

Why not sherpa-onnx's own pyannote pipeline (segmentation-3.0 + embeddings per 10 s window):
on the same synthetic en/ru voices it took **20 s for 13 min** of audio and got 141/170
phrases right, against **1.5 s per 10 min** and 170/170 here. It does find speaker changes
without a pause and overlapping speech, which this window approach resolves only to ~2 s.
pyannote's own HF models need an account/token, so they are out.

Timing (M5 Max, 6 threads): 2 min of audio 0.5 s, 10 min 1.5 s, 60 min 8.5 s (about half
of it VAD); segmentation adds ~4 s per hour. It runs on the CPU and overlaps other work: the batch pass starts it together
with Whisper; a live session starts it at `flush()`, while the tail phrase is transcribed.
`write_final` waits up to `DIARIZE_WAIT_S` (5 s) for it; after that, the transcript is
written with `Others` straight away and rewritten with labels when diarization ends (WAVs
are deleted only after that, if `keep_audio = false`). No WAV (deleted) or `diarize = false`
→ skipped. The models are downloaded once (sha256-checked) to
`platformdirs.user_cache_dir("RecAndCC")/models`; if that fails (offline) diarization is
skipped, retried at most every 10 minutes, and transcripts keep `Others`. Once it is on
disk, nothing touches the network (tested with all network access blocked).

**Word-level split.** Whisper segments can span a speaker change. Opt-in
(`split_on_speaker_change = false` by default, like `diarize_overlap`: word timing costs CPU
time and is unmeasured). On the batch path (`live = false`, CLI, re-queue) Whisper runs with
word timestamps (requested only for the diarized tracks, decided once per session in
`_word_tracks` with a single model-on-disk check; never for live phrases, whose latency
matters), `merge.split_on_speaker_change` cuts a segment at the word boundary where the
turn-dominant speaker changes, before `label_speakers`. Runs under 1 s and under 3 words are
absorbed by neighbours; text is rebuilt from the words; segments without words and `Me` are
untouched. Words live in `Segment.words` (memory only, not in `transcript.json`).
On MLX, upstream `mlx_whisper/timing.py` needs numba and scipy, which are excluded (ADR 0011),
so `transcribe/mlx_timing.py` is a copy of its `find_alignment` / `add_word_timestamps`
(mlx-whisper 0.4.3; MIT, © 2022 OpenAI Whisper, © 2023 Apple mlx-examples, licence in the
file header) on the numpy kernels in `_align_np.py`. `gpu.import_mlx_whisper` registers it
as `mlx_whisper.timing`; for any other mlx-whisper version it registers a stub instead, logs
one warning and MLX segments keep no words. The alignment runs inside `mlx_whisper.transcribe`
on the GPU thread under `MLX_LOCK`: one extra forward pass per window plus the CPU median
filter and DTW, during which live captions and the summary model wait. mlx-whisper never
loads tuned alignment heads, so every head of the decoder's last half is used (40 on turbo,
320 on large-v3); `capped_heads` keeps at most 64 (last layer first, evenly spaced) to bound
that cost. This differs from upstream, and its accuracy on large models (large-v3, ivrit) is
unmeasured; turbo's 40 heads are unaffected. Either way MLX word times are approximate (untuned
heads): split points can be 0.3–1 s off, less precise than faster-whisper's. If the word pass raises on a chunk, that chunk
is transcribed again without words (a warning with no text), so it stays whole; the failed
lazy faster-whisper generator is closed first. After the first such failure the rest of the
session runs without words (one warning per session). The alignment stays under `MLX_LOCK`: it runs
inside `mlx_whisper.transcribe`, and releasing the lock mid-call would be riskier. The version is read from `mlx_whisper/_version.py` (a frozen bundle has no
dist-info), and a test pins the SHA-256 of upstream `timing.py` so an upgrade forces a review.

**Speaker names (opt-in, `speaker_names`, `voices.py`).** Diarization also returns each
speaker's centroid (unit mean of its window embeddings). With the option on, the final pass
names a speaker whose centroid matches a voice profile (cosine ≥ 0.75 and 0.1 ahead of the
next profile; each name once per session, `Me` never; numbers skip names) and saves the
session's centroids, so `recandcc name-speaker` can name a speaker later without re-running
diarization. Profiles (sum + count + embedding model, one JSON file per name, so a corrected
name can take a session's centroid out again) and the session centroids (`sessions/`, keyed
by session id, with the session folder: pruned once it is deleted) live in the owner-only (0700/0600)
`platformdirs.user_data_dir("RecAndCC")/voices`, never in `output_dir`, which may be synced
to a cloud drive. A transcript written without labels or with the option off deletes its
session's centroids. `name-speaker` rewrites the transcript first, then re-keys the session
voices and saves the profile (into the new name first, then out of the old one); on any
failure, even a partial transcript write, the old label, the session voices and the profile
files are put back, so the speaker stays nameable. A retry after a kill between the two steps
completes the store step. Within the store step it marks the session as folded
into the profile before it changes the profile, so a failure partway can't count one session twice. All of it runs on the diarizer / writer threads, after the audio threads.
Locking: `voices.NAMING_LOCK` (in-process) serialises everything that changes a session's
speaker labels — finalize/relabel, `name-speaker`, the call-app rename and "Forget all
voices" (`forget_all`, so a forget comes after any of them and no forgotten name is written
after it). The voices folder has an OS file lock for every store change (shared with the
CLI); it is polled before the in-process `voices.LOCK` is taken, and slow session-folder
checks happen outside it. Finalize waits for it at most once (`LOCK_WAIT_S`), then labels
with numbers only and skips the voice writes. Every forget bumps a `generation` file; a
session records the generation when it starts recording, and every voice or name write for
it, and the names put into its transcript, are dropped if a forget came since. Profiles and
session files carry their generation, so a file a failed forget left behind never matches.
`intro_hints.py` only reads a transcript: `recandcc speakers` suggests a name for a
`Speaker N` who introduces themself in their first 2 minutes ("I'm Anna", "Меня зовут Анна",
"קוראים לי דנה"); strict patterns, nothing stored, renamed or logged by that command.
With `names_from_transcript` (default true), `names.py` applies only direct, unique and
uncontested introductions, and names addressed to a speaker who answers (`address_names.py`), before `after_labels` releases summary callbacks. The menu's Summarize runs the same step first, for meetings recorded earlier. All transcript
formats change together with existing session voice keys when voice storage is enabled; a
failed write restores the transcript. Names stay session-local: no voice profiles are learned.
Ambiguous or unavailable names leave labels intact and do not block automatic summaries.

### Mixed English/Russian
Whisper normally detects one language per 30 s window. Instead:
1. Silero VAD splits each track into speech regions.
2. A small `base` model detects the language of **each region**, restricted to
   `languages = ["en", "ru"]`. This prevents ru→uk/bg misdetection and costs 0.14 s per call,
   versus 2.5 s with the large model. Short, uncertain regions take the language of the
   region next to them; low-confidence chunks (< 0.75) are re-checked with the main model.
3. Same-language regions are merged into chunks of ≤ 30 s (gaps ≤ 2 s) and transcribed with
   a fixed language.

In testing, 26 of 26 alternating en/ru sentences came out with the correct language. With
per-chunk detection, English sentences were labelled `ru` and some were dropped.

### Performance: GPU (MLX) with CPU threads alongside

On Apple silicon the main model runs as **MLX Whisper on the GPU** (`transcribe/gpu.py`,
`backend = "auto"`). MLX must be driven from one thread, so every GPU call goes through a
dedicated `whisper-gpu` thread. The CPU worker pool keeps doing VAD, language ID with the
small `base` model and bookkeeping in parallel, and hands phrases to the GPU queue. Measured
on an M5 Max, `large-v3-turbo`:

| | CPU (faster-whisper, 4 × 4 threads, float32) | GPU (MLX) |
|---|---|---|
| One Whisper pass (any phrase ≤ 30 s) | ~2.45 s | **~0.13 s** |
| Live: phrase end → text on screen (median) | 3.4 s | **1.19 s** |
| Full session, 120 s en/ru two-track worst case | RTF 0.249 (4.0× realtime) | **RTF 0.039 (25.8× realtime)** |
| 1-hour meeting, post-session pass (`live = false`) | ~15 min | **~2.5 min** |

On the GPU most of the remaining live latency is waiting ~0.6 s to be sure the phrase ended,
plus ~0.16 s of language ID. Machines using CPU transcription use
`N = max(1, min(4, cores // 4))` workers × `cores // N` threads, float32 on macOS / int8
elsewhere; CPU numbers for other worker splits are in git history (docs/ARCHITECTURE.md
before the GPU backend).

On Windows a model-loading worker runs a bounded CUDA check before loading Whisper. A
process-wide lock protects snapshot selection and one cached result per compute type.
The daemon child encodes zero features sized for the local model, with no session data.
Automatic device selection uses the CPU when this check fails or exceeds 30 seconds.
A successful language-ID probe checks the runtime; larger models can still exceed GPU memory.

### Names from the call app (opt-in, macOS)

`participants.py` + `transcribe/callnames.py`, helper subcommands `ax-status` and
`participants` (`Accessibility.swift`). Concurrency: one daemon thread per recorded call session
(started by the recorder only for call sessions with `names_from_call_app` and
`speaker_names`; never on audio or engine threads, never under the engine lock), one helper
process per ~15 s sample. `Recorder.stop()` signals the sampler before flushing and joins it
(3 s at most) after releasing its lock, then keeps the union of names in the owner-only voices
store (`voices/sessions/<hash>.names.json`; not in `session.json`, because the session folder may
sync to a cloud). After the transcript is written the transcriber relabels one speaker only
when it is certain (`callnames.plan`: name count equals non-`Me` speaker count, voice-matched
speakers match names by shared word, one `Speaker N` and one name left, no disagreeing
self-introduction). In a room session a call upgraded (`started_as_room`) the mic track is
numbered too, so the owner can be a `Speaker N`: `_labelled` records each label's track on its
segments (`Segment.track`, `"track"` in `transcript.json`; renames keep it), and
`callnames.call_side` counts and offers only the "others" track's labels. A transcript without
that (written before it, or a label of unknown/mixed track) fails closed, and `_rename`
re-checks the track under `NAMING_LOCK`. It rewrites the transcript only and never creates a
voice profile from a call-app name. The menu toggle checks Accessibility trust on a worker thread and writes only
its own key to `config.toml`. Helper runs are killed (and waited for) when the session stops. Only Zoom, new Teams and browser windows titled as a Meet/Teams/Zoom page are walked; a name must be in two samples in a row before it is kept (and kept after it scrolls out of view). With more than one call-titled browser window nothing is read from browsers (fail closed).

Whose Accessibility grant is used? Checked on a Mac with `rcc-audiotap ax-status` started from
Terminal while watching `log show --predicate 'subsystem == "com.apple.TCC"'`: tccd logged
`Handling access request to kTCCServiceAccessibility, from Sub:{com.apple.Terminal}
Resp:{identifier=com.apple.Terminal, ...}` for the helper process
(`identifier=com.gblokh.recandcc.audiotap`). So the decision is made for the *responsible
process* that spawned the helper (here Terminal, which had no grant, so the answer was
"untrusted"), not for the helper binary. When RecAndCC.app spawns the helper the user therefore
grants **RecAndCC** in System Settings > Accessibility, and a stranger process that runs
`rcc-audiotap` from its own parent is judged by that parent's grant, not RecAndCC's. As defense
in depth `participants` also refuses unless `--parent-pid` equals its real parent (a Python or
RecAndCC process); this is not a security boundary, since any same-user process can run
RecAndCC's Python. The same log shows `ax-status` only does a preflight (`preflight=true`),
so it never prompts.

Accessibility is only ever *checked* (`AXIsProcessTrusted`); the prompting API is never
called (a test greps the Swift sources for it). The sole entry point towards the permission is
the menu action, which shows a dialog and opens the Accessibility pane.

Investigation (what the tree exposes). Read-only, from the Accessibility hierarchy of the
app's windows; **not verified against live Zoom/Teams/Meet in this change** (no call app was
available to the author), so treat the details as expected behaviour to confirm:

| App | Where the names are | Needs open | Reliability |
|---|---|---|---|
| Zoom (native) | A separate "Participants" window (also a panel in the main window): an `AXTable`/`AXOutline` with one `AXRow` per person; the row's text is "Name" or "Name, Computer audio muted…" | the Participants panel | good; names can be shortened or carry "(Host)", "(Me)" suffixes |
| Microsoft Teams (new Teams, WebView2) | The "People" pane: an `AXList` of `AXListItem`s inside web content; only exposed when Teams' accessibility is on (it is usually when VoiceOver/AX clients are active) | the People pane | medium; the web tree is virtualized and labels change between releases |
| Google Meet (Chrome, Safari) | "People" side panel: `AXList` named "Participants" of `AXListItem`/`AXGroup` with `AXStaticText`; Chrome builds its web accessibility tree only after an AX client appears, so the first sample may be empty | the People panel | medium; same virtualization caveat, long lists show only visible rows |

The helper therefore uses no app-specific selectors: it looks for a list-like element whose
title/description mentions participants/people/attendees (also ru/he words) and reads the first
text of each row (bounded: 4000 nodes, 3 s). No list means no names. The list does not say
who is speaking, so several unknown speakers cannot be matched to several names; active-speaker
highlighting could be a follow-up. The user's own entry ("(Me)", "(You)") and role suffixes are
dropped; names also never override `Me`.

### Cloud summaries: the one opt-in exception to the offline guarantee
Off by default (`summary.provider = "local"`). With `openai` or `anthropic`, each summary sends
the transcript text of its own session (times and speaker labels, the prompt, the template's
sections) over HTTPS to that provider, and nothing else leaves the device: no audio, no other
session, no telemetry. Keys live in the OS keychain, never in `config.toml`. The sign-in opens the provider's key page, then asks for the key; a summary without one waits for it (`NeedsKey`) and is queued again once it is saved. A cloud failure
skips that summary with a notice (not retried at each start) and is never answered by the local
model. The network code is imported only for a cloud provider; `test_summary_cloud.py` checks
that the local path builds none, and `test_offline.py` keeps the default offline.

## Session lifecycle

```
detected ─(active 3 s)─► recording ──────────────────────────────────────────────┐
   ask mode: "Keep it?" pop-up → Keep/Always/no answer: keep · Discard: stop+delete │
   call app appears during a media recording → upgrade: + mic track, padded        │
   (room: 6 s speech in 15 s → ROOM session + 15 s pre-roll; a call upgrades it)   │
stop: app inactive 20 s │ silent 3 min │ manual stop ◄─────────────────────────────┘
  stop(): flush writers, save session.json ─► (< 3 s audio? delete) ─► TranscriptionQueue
  ─► transcript.md/.srt/.json (+ Speaker N labels), session.transcribed = true ─► (keep_audio = false? delete WAVs)
```

With `transcription.live` (default):

```
recording ── frames ──► LiveTranscriber: phrases → captions + transcript.md (every ≤ 3 s)
stop ─► flush(): tail phrase ∥ diarization, final transcript.md/.srt/.json, transcribed = true ─► live_end
     └► TranscriptionQueue "finalize" job waits for it (⏳) ─► transcribed event
discard / too short ─► cancel() (nothing written) ─► live_end ─► directory deleted
```

The controller posts `capture_end` with the recording identity before flushing or cancelling
its live worker. The Windows tray uses it to dismiss that session's captions. The separate
`live_end` event marks the end of live transcription and still drives the macOS finished banner.

At startup, sessions with `transcribed = false` (for example after quitting mid-queue) are
queued again. A session an earlier run never stopped (crash, force-quit, power loss:
`session.json` still has no `ended_at`) is finished first, on the same worker thread: its
`ended_at` becomes `started_at` plus its longest track (`soundfile` reads a WAV whose header
was never finalised), tracks without frames leave `tracks` (the files stay), and
`metrics.recording.recovered = true`. Left alone (and retried at the next start): a session
with no frames at all or with a track that can't be read now (held open, evicted by a sync
client); one that began after this start, or whose WAVs were written less than
`RECOVER_QUIET_S` (120 s) before it, since another writer may own it (a folder synced from
another Mac); the live session and those in flight, asked again just before each write; and
one holding a `.recording.lock` whose pid is alive (`recandcc record` keeps one while it
records; a lock whose process is gone, or written before the last boot so that its pid may
now be another process, is deleted). `recorder.stop()` saves `ended_at` before the recording
metrics, so a full disk can't orphan a session.

Discarding a session drops a `.discarded` marker in its folder before
`recorder.stop()` (or, if that fails, renames `session.json` to it); the files are then
deleted one by one on a background thread, the marker last. If some file can't be deleted
(Windows locks an open WAV) the user gets a notice, the leftover is never transcribed or
listed, and deletion is retried at the next start, after the re-queueing. `session.json` is
written atomically (temp file + `os.replace`, retried briefly and then written in place if
another process holds it open on Windows).
