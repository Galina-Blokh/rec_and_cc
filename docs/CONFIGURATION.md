# Configuration

File: `~/Library/Application Support/RecAndCC/config.toml` (macOS) or
`%LOCALAPPDATA%\RecAndCC\config.toml` (Windows). It is created with defaults on first run.
Open it from **menu → Edit config.toml**, or print it with `recandcc config`.
On Windows and macOS, **menu → Settings…** edits the common keys in a
window: `detection.mode`, `output_dir`, and in `[transcription]` `languages`, `keep_audio`,
`speaker_names`, `live` and `model` (a picker of the pinned names listed below; any other
name is rejected), plus `live_captions`. A model change applies after the app restarts (the
loaded model is kept until then); a model not on disk yet is downloaded once then, pinned and
checksum-verified, on the transcription worker. `live` applies from the next session when set in the window; a hand edit of `transcription.live` applies at the next app start. Unknown keys are ignored, and missing keys take their default values.

A menu change (or `recandcc autostart on/off`) writes only its own key, so other hand edits in
the file are kept; like any save, it drops comments and rewrites the keys in a fixed order.

The packaged Windows tray and installer use the same stable `"RecAndCC.exe" run` command
with the launcher's full path. Upgrading the app leaves this entry valid. A source checkout
registers its own interpreter. To switch between them, disable launch at login in the
current installation before enabling it in the other.

If Windows reports that another command owns the login entry, use Registry Editor to inspect
the **RecAndCC** value under `HKEY_CURRENT_USER\Software\Microsoft\Windows\CurrentVersion\Run`.
For a checkout you still use, turn off launch at login from that checkout first. If the value
points to a removed RecAndCC installation, delete that individual value in Registry Editor and
enable launch at login in the current installation. Leave an unrelated command in place.
If Windows disabled this startup item, re-enable it under **Settings → Apps → Startup** as well.

RecAndCC picks up hand edits to these config.toml keys a few seconds after you save the file:
`[detection]`, `[summary]`, `[export]`, `output_dir`, `hotkey`, `live_captions`, and in `[transcription]`
`languages`, `keep_audio`, `audio_retention_days`, `speaker_names` and `names_from_transcript`. Restart the app after
changing any other `[transcription]` key (models, device, ...). Reload and menu saves never
interleave, so a menu change made at the same moment is not lost. Saves take a lock file next
to config.toml (shared with the CLI) and give up after 10 s if another process holds it
("Settings not saved"). A failed menu save puts the setting back to what the file says, except
for settings whose effect already happened (launch at login, live captions, detection mode and
per-app modes, room listening, names from the call app, summary provider). Those keep the new value, and the app
retries the save every few seconds until it succeeds; meanwhile a reload of config.toml leaves
them alone (a hand edit of that setting is overwritten by the retry). If the app quits before
the retry succeeds, the file's value applies at the next start. A retention change deletes
audio only once it is saved.

## Top level

| Key | Default | Description |
|---|---|---|
| `output_dir` | Windows `~/Transcribes`, macOS `~/Documents/Transcribes` | Where sessions are saved (`<date>/<time>_<app>/`). A saved path takes precedence on upgrade. Changing it leaves earlier sessions in place. If it is in a known cloud-synced folder (iCloud Drive incl. "Desktop & Documents", `~/Library/CloudStorage`, `~/Dropbox`, `~/Google Drive`, `~/OneDrive*`, `~/Box`; case-insensitive, also through symlinks; Windows: OneDrive, `%USERPROFILE%\Dropbox`, also through junctions; see README → Privacy), the app warns once per folder (log + notification; `recandcc config` too): recordings would be uploaded. Pick a local folder, e.g. `~/Transcribes`, to keep them on this device. The same one-time warning appears for a network volume (SMB/AFP/NFS/WebDAV mount, UNC path or mapped network drive): recordings would leave this device over the network |
| `autostart` | `false` | Informational; use **menu → Launch at login** or `recandcc autostart on`. On Windows, each checkout manages only its own login command. If another checkout owns the entry, run `recandcc autostart off` from that checkout before enabling this one. |
| `hotkey` | `"<ctrl>+<alt>+r"` on macOS, `"<ctrl>+<shift>+r"` on Windows | Global shortcut to start or stop recording. Combine `<cmd>`, `<shift>`, `<alt>`/`<option>`, `<ctrl>` or `<win>` with one of `a`–`z`, `0`–`9`, `f1`–`f12` or `space`. Only F1–F12 work without a modifier. On Windows `<cmd>` means Ctrl and `<win>` means the Windows key. Set `""` to disable the shortcut. Changes apply immediately. |
| `live_captions` | `true` | Show the floating captions window while recording (needs `transcription.live`) |

On Windows, the default Ctrl+Shift+R takes precedence over browser hard reload.
To keep hard reload available, choose a different shortcut or disable it.
Check every keyboard layout you use before choosing Ctrl+Alt+R. Some layouts use
that combination to type a character with [AltGr+R](https://learn.microsoft.com/en-us/windows/win32/api/winuser/nf-winuser-vkkeyscanexw#remarks).
[Windows error 1409](https://learn.microsoft.com/en-us/windows/win32/debug/system-error-codes--1300-1699-)
means the shortcut is already registered.

## `[detection]`

| Key | Default | Description |
|---|---|---|
| `mode` | `"ask"` | `off` never records · `ask` records and asks whether to keep it · `auto` records automatically |
| `poll_interval_s` | `1.0` | How often audio activity is checked |
| `min_active_s` | `3.0` | An app must be doing audio this long before a recording starts or a prompt appears |
| `stop_after_inactive_s` | `20.0` | Calls: stop when the trigger app has stopped doing audio for this long |
| `stop_after_silence_s` | `180.0` | Calls: stop when all tracks have been below `silence_dbfs` for this long |
| `media_stop_after_inactive_s` | `8.0` | Same as `stop_after_inactive_s`, for media (videos end crisply; calls have pauses) |
| `media_stop_after_silence_s` | `30.0` | Same as `stop_after_silence_s`, for media (e.g. a paused tab that keeps its audio open) |
| `silence_dbfs` | `-50.0` | Level below which audio counts as silence |
| `ask_timeout_s` | `30.0` | The "Keep it?" pop-up closes after this |
| `ask_timeout_action` | `"record"` | What an unanswered pop-up means: `record` keeps the recording (nothing is lost if you're away), `ignore` discards it. A stop from the menu or the hotkey always keeps the recording, whatever this is. In Ask mode recording always starts right away; the pop-up only decides whether to keep it |
| `record_mic` | `"calls"` | `always` · `calls` (calls and manual recordings only) · `never` |
| `system_audio_scope` | `"all"` | What the `Others` track records. `all`: all system audio (the default output device on Windows). `app` on Windows 11: a verified application process tree, as described below. `app` on macOS: only the app that triggered the session, including helper processes it starts later; a call joining a video session adds the call app. A room session has no app to follow and records `all` until a call joins it; from then on `Others` records only the call app (the moment of the switch is silence; `session.json` notes `all→app`). If the call app has no audio process yet, the room session keeps recording `all`. Manual sessions, apps with no audio process yet, an outdated `bin/rcc-audiotap` and FaceTime (its calls play through the `avconferenced` daemon) record `all`, with a warning in the log; `session.json` notes the scope actually used ([ADR 0012](adr/0012-per-app-system-audio-tap.md)) |
| `room_listening` | `false` | Opt-in **room listening**: while nothing records, keep the mic open and start a `room` session when people talk near the laptop. Menu: **Listen for conversations in the room**. macOS shows the orange mic indicator the whole time. Only when no app is doing audio and no other app uses the mic; a call that starts during a room session turns it into a call session. Needs `mode` other than `off` and `record_mic` other than `never`. Ask/Auto apply as for apps; override with `app_modes = {"@room" = "auto"}` |
| `room_speech_s` | `6.0` | Room listening starts a session once speech totals this many seconds … (must be positive: zero, negative or non-numbers fall back to the default with a warning) |
| `room_window_s` | `15.0` | … within this sliding window, so a short remark doesn't start one. A `room_speech_s` longer than this is clamped to it when used (with a warning in the log; the file keeps your value). With `outside_sensitivity` set the window widens instead. Must be positive, like `room_speech_s` |
| `room_preroll_s` | `15.0` | Audio from before the trigger put at the start of a room session, so the first sentence is kept (at least `room_window_s`; kept only in memory) |
| `room_stop_after_silence_s` | `90.0` | A room session stops after this long without speech |
| `room_vad_threshold` | `0.5` | Silero speech probability (0–1) that counts as speech; raise it if noise starts sessions |
| `outside_sensitivity` | unset | 0–100: how readily the room (mic, room listening) starts a recording. Scales `room_speech_s` by 4× at 0, 1× at 50, 0.25× at 100; the window widens so that speech is at most half of it (0 = 24 s within 48 s). A half-second step only counts if its loud parts are 12 dB (at 0) to 9 dB (at 100) above the room's noise floor: the 35th percentile of the last 20 s, which sits under a conversation's pauses but on top of a fan or café babble. The floor is relearnt when the mic opens, after a pause in the audio of over 5 s (sleep/wake), and when the room suddenly gets louder (carried into a café): the first ~3 s after the mic opens or the Mac wakes are used to learn the room, and speech in them doesn't count. Known limit of level-based gating: voices must be clearly louder than the background, about 10 dB at 0–25 (*Noisy place*) and 8 dB at 50–75. Normal and Noisy place ignore 2–8 talker babble; 100 is for quiet rooms (walking from a quiet room into chatter can start a session). Unset = plain `room_speech_s` / `room_window_s`, no level gate. *Normal* (50/50) keeps those thresholds but is not the same as *Off*: it adds the noise-floor gate and the ~3 s warm-up after each mic open. The gate only decides what starts a session; while a room session records, plain voice detection decides when the talk has ended (`room_stop_after_silence_s`). Non-numbers are ignored with a warning. Apps always take precedence: while any app does audio the room holds off, whatever this is set to. Menu: **Sensitivity** |
| `inside_sensitivity` | unset | 0–100: how readily app audio (calls, videos) starts a recording. Scales `min_active_s` the same way (12 s at 0, 0.75 s at 100 with the default 3 s). Unset = plain `min_active_s`. Presets: Quiet room = 75/50, Normal = 50/50, Noisy place = 25/50 (outside/inside), Off = both unset |
| `call_apps` | Zoom, Teams, FaceTime, Slack, Discord, Telegram, WhatsApp, Skype, Webex | Patterns for call apps |
| `media_apps` | browsers, QuickTime, VLC, Podcasts, TV | Patterns for media apps |
| `ignore_apps` | Spotify, Music, system sounds (`com.apple.systemsound`, `coreaudiod`), Notification Center, Siri, Voice Memos, RecAndCC itself, `afplay`, `rcc-audiotap` | Never trigger |
| `app_modes` | `{}` | Per-app mode overrides, e.g. `{"us.zoom" = "auto", "com.google.chrome" = "ask"}` |

**Patterns** are case-insensitive substrings matched against the app's bundle id (macOS,
e.g. `us.zoom.xos`) or process/exe name (Windows, e.g. `zoom.exe`). To find the right
pattern, run `uv run recandcc monitor` while the app plays audio.

Classification order: ignore → call → media → unknown. An unknown app using the mic counts
as a call, and an unknown app that only plays audio counts as media. A media app (a browser)
using the mic is treated as a call (Google Meet). The global `mode = "off"` overrides all
`app_modes`.

### Packaged Teams on Windows

Use `ms-teams` in `ignore_apps` or `app_modes` to cover both the packaged microphone and
playback. For example, `app_modes = {"ms-teams" = "off"}` disables automatic triggers for
both. The microphone observation uses the matching label `ms-teams.exe`. It never supplies
a process ID for capture. The monitor lists the observations separately and shows modes
per observation. The engine makes a single decision for the group at trigger time.

While the packaged microphone is in the group, any matching Off rule wins. Otherwise
the first matching current rule takes precedence over an exact `msteams` override, then
the global mode applies. Choosing **Always** writes Auto for the current group key.
An older `msteams` mode can therefore affect the whole group when the microphone is
present. It does not apply to playback alone or change a recording already underway.
Older ignore patterns still match substrings of `msteams` for the microphone only.
For `call_apps` and `media_apps`, replace the old spelling with `ms-teams`.

Windows may leave a microphone consent entry active after a crash. Once playback has
been seen, a lingering package entry alone cannot keep a call open or restart it.
The inactivity timeout can therefore end a quiet call. Playback returning, or fresh
activity after a snapshot without the group, starts detection again. A microphone-only
entry seen first can still be stale. If it starts a call before playback is available,
app-scoped capture lacks a verified target and the call does not retarget later.

### Windows application audio

Set `detection.system_audio_scope = "app"` on Windows 11 (build 22000 or newer) to
capture a verified triggering application's process tree. The Windows API follows this tree across render endpoints. These tests used one physical endpoint.
This includes other tabs in that browser tree and programs launched as descendants
of the selected application. Multiple independent matching renderers,
a package-only microphone entry, an unattributed Teams WebView or a failed start can
cause a switch to system-wide output. The tray reports that switch or a missing output.
A target that exits leaves silence until a unique active replacement is verified. For a
second independent call during an existing media recording, the recorder tries the full
output and reports the effective scope. `session.json` records the transition and
process-loopback diagnostics. Room sessions switch from full output to a verified call tree
(`all→app`). Manual recordings use full output. On Windows 10, choosing `app` falls back to
full output when available and shows a notice. The default is `all`.
[Windows process-loopback decision](adr/0016-windows-process-loopback.md) ·
[Measured scope and limits](EVALUATION.md#built-in-speakers-and-microphone)

## `[transcription]`

| Key | Default | Description |
|---|---|---|
| `model` | `"large-v3-turbo"` | faster-whisper model name (`tiny`, `base`, `small`, `medium`, `large-v3`, `large-v3-turbo`), each pinned to an exact repo commit; or a local CTranslate2 model path. A custom repo id needs `allow_unpinned_models` to download |
| `backend` | `"auto"` | `auto` = MLX on the Apple-silicon GPU when available (one pass ~0.13 s vs ~2.5 s on the CPU), else faster-whisper · `mlx` · `faster-whisper` (CPU/CUDA) |
| `device` | `"auto"` | `auto` · `cpu` · `cuda` (NVIDIA on Windows). Windows checks the optional CUDA runtime before automatic use. If unavailable, auto uses the CPU; explicit CUDA reports a load error. |
| `compute_type` | `"float32"` on macOS, `"int8"` elsewhere | Quantisation. On Apple silicon float32 is ~20% faster (Accelerate) at ~3 GB RAM; int8 uses ~1 GB. Windows automatic CPU fallback keeps float32, int8, int8_float32, auto and default; other requested types use int8 |
| `languages` | `["en", "ru"]` | Detect only among these Whisper language codes, e.g. `["en", "ru", "he"]`; `[]` = any language. Codes are lowercased, `"iw"` is read as `"he"`, and unknown codes are dropped with a warning in the log (all invalid, or not a list → the default). Your own spelling stays in `config.toml` when the app saves settings. Hebrew (and other right-to-left languages) is shown right-aligned and right to left in live captions; `transcript.md` wraps its text in Unicode bidi isolates and `transcript.srt` starts its lines with RLM, while `transcript.json` keeps the raw text. For Hebrew-tuned transcription see `language_models`. Also in **menu → Languages** (English / Russian / Hebrew / Any language); a change there or in `config.toml` applies from the next piece of audio transcribed, without a restart |
| `workers` | `0` | Parallel transcription workers; `0` = auto (`min(4, cores // 4)`) |
| `dedupe_echo` | `true` | Remove mic segments that are speaker echo of the other side |
| `diarize` | `true` | Split `Others` into `Speaker 1`, `Speaker 2`, … (numbered by first appearance) in the final transcript (md/srt/json), with offline speaker diarization of the system-audio track. One other speaker stays `Others`; `Me` is never changed; live captions are labelled separately, see `live_speaker_labels`. Costs ~1.5 s per 10 min of audio (CPU, overlapped with transcription). Needs the audio, so sessions whose WAVs were deleted are not diarized. The 28 MB model is downloaded once to `~/Library/Caches/RecAndCC/models` (Windows: `%LOCALAPPDATA%\RecAndCC\Cache\models`); without it (offline) transcripts keep `Others` |
| `live_speaker_labels` | `true` | Live captions show `Speaker 1`, `Speaker 2`, … instead of `Others`, consistent within a session (incremental clustering of speaker embeddings of each finished caption, cosine ≥ 0.5 to a running centroid, at most 8 speakers). Display only, and provisional: numbers can differ from the final transcript's labels, which keep the offline `diarize` result, and `Me` stays `Me`. Uses the model `diarize` downloads and never downloads it itself: without it captions keep `Others`. Costs a small CPU share on a background thread; embeddings are dropped, not queued, when it falls behind |
| `split_on_speaker_change` | `false` | Opt-in, not yet measured: split an `Others` segment at the word where the diarized speaker changes, so each part gets the right `Speaker N` (runs under 1 s and 3 words are ignored). Needs word timestamps, which cost extra CPU time, so it applies only to batch transcription (`live = false`, `recandcc transcribe`, sessions re-queued at startup) on the faster-whisper backend, or on the MLX (Apple GPU) backend with mlx-whisper 0.4.3 (RecAndCC's numpy word aligner; another mlx-whisper version logs a warning and keeps whole segments). On MLX each window costs an extra forward pass plus CPU alignment while the GPU is held, so it can delay live captions and summaries running at the same time, and its word timings are approximate: they use untuned alignment heads (at most 64), so split points can be 0.3–1 s off and are less precise than faster-whisper's. It does not apply to live sessions (their phrases are transcribed without words); those keep whole segments. Needs `diarize = true`; `Me` is never split |
| `min_speakers` | `0` | Diarization hint: at least this many other speakers (`Others` only, `Me` not counted). `0` = no hint: the count is estimated per session (up to 20). Useful when you know the size of the meeting. Both hints apply to the remote side (the `Others` track) only. A room session diarizes only the room mic, so they are ignored there by design; in a room session a call joined, they apply to its `Others` track |
| `max_speakers` | `0` | Diarization hint: at most this many other speakers (`Others` only, as `min_speakers`); `0` = no hint (estimated, up to 20). If both are set and `min_speakers` is larger, `max_speakers` wins |
| `diarize_overlap` | `false` | Opt-in, experimental: tuned on synthetic voices only, not yet measured on real meetings (#13). Before the speaker embeddings, find speaker changes without a pause and overlapped speech with pyannote segmentation-3.0 (6 MB, downloaded once next to the speaker model only when this is `true`; ~4 s per hour of audio). Sharper speaker boundaries; overlapped speech goes to the dominant speaker and the segment gets `"overlap": true` in `transcript.json` (md/srt unchanged). `false`, the model missing (offline) or broken: fixed ~2 s windows |
| `speaker_names` | `false` | Remember voices so a speaker named once is named in later sessions. Opt-in because voice profiles are biometric data; while `false` nothing is stored. When `true`, each diarized session's speaker voice centroids are kept in the owner-only `~/Library/Application Support/RecAndCC/voices/sessions/` (Windows: `%LOCALAPPDATA%\RecAndCC\voices\sessions`), never in `output_dir`, and `recandcc name-speaker <session_dir> "Speaker 2" "Anna"` saves Anna's profile in `voices/` and rewrites that transcript. Names can't be `Me`, `Others` or `Speaker N`. Later sessions use a name when a speaker's voice matches its profile clearly (cosine ≥ 0.75 and 0.1 ahead of any other profile); each name once per session, `Me` never. `recandcc voices list` / `voices delete <name>` / `voices delete --all` (profiles and session voices). Turning the option off stops storing new voice data; run `recandcc voices delete --all` to remove what is already stored |
| `names_from_transcript` | `true` | After final diarization and call-app naming, apply clear, unique self-introductions in English, Russian or Hebrew, and names the others address a speaker by (`Name, ...` at the start of a clause, answered by the next speaker within a few seconds; needs two such answers, or one when the name is capitalised at least twice in the transcript; capitalised names only, so not Hebrew), to all transcript formats before automatic summarization. **Summarize a meeting…** applies it to an older meeting first. Also, before each summary, the summary model (local or the cloud provider; one more request with the same transcript) is asked which `Speaker N` (or the single `Others` of a 1:1 call) is whom, with a quote as evidence; a name is written into every transcript format only if the name and the quote are in the transcript, the label is unnamed, and no other speaker has or claims it, so the summary uses it. The introduction must be direct and within that speaker's first 2 minutes; conflicting, duplicate or already-used names are rejected. Numbered speakers and an `Others` track confirmed by diarization to have one speaker can be named. `Me` stays unchanged so summaries retain the owner context; an unseparated room mic or `Others` track is never guessed. Unresolved labels remain and summaries continue automatically. Independent of `speaker_names`: no voice profiles are learned, and no voice data is read or saved while `speaker_names` is off. Can be reloaded live |
| `names_from_call_app` | `false` | macOS only, opt-in, effective only with `speaker_names`. While a call is recorded, read the other participants' display names from the call app's **visible** participants panel (Zoom, Teams, Meet in a browser) through the Accessibility API, every ~15 s, and keep them in the owner-only `voices/sessions/` store (never in the session folder or `output_dir`; pruned with the session, removed by `voices delete --all`). Only the Zoom and Teams apps and, in a browser, a window whose title shows a Meet/Teams/Zoom call page are read (Slack, Discord, WhatsApp, FaceTime, Telegram and others are skipped; with more than one call window open in browsers, or more than one participant list anywhere, nothing is read; the app is matched by bundle id or name at every sample, never by a saved process id); a name counts only when it is in two samples in a row; trust is re-checked at every sample, so granting Accessibility mid-call works. After diarization a `Speaker N` is renamed (the transcript only, no voice profile is created) only when certain: the number of names equals the number of speakers besides `Me`, every voice-matched speaker matches a name (by shared word, case-insensitive), exactly one `Speaker N` and one name remain, and no self-introduction disagrees. Otherwise nothing is guessed (`recandcc speakers` lists the names). `Me` is never renamed. Needs the Accessibility permission, which RecAndCC never asks for by itself: **menu → Use names from the call app** explains it and opens System Settings > Privacy & Security > Accessibility. Without the permission, or without the panel open, nothing is read. Names are never logged. Unused names stay in the owner-only `voices/` store on this Mac (until the session is deleted); a name that was applied is part of the transcript and therefore follows `output_dir`, including any cloud sync of it |
| `keep_audio` | `true` | `false` deletes the WAVs after a successful transcription (~115 MB per track-hour). WAVs a quit left behind (e.g. before a slow diarization finished) are deleted at the next startup; audio of sessions not yet transcribed is never deleted |
| `audio_retention_days` | `0` | Delete a recording's audio (`*.wav`) this many days after it was transcribed; `0` = keep forever. Transcripts are never deleted; session folders linked from elsewhere (symlinks, junctions) are skipped. Checked at startup and hourly. Also in **menu → Delete audio after** (macOS menu and Windows tray; Never / 1 / 7 / 30 / 90 days) |
| `live` | `true` | Transcribe while recording: each phrase appears ~1 s after it is spoken (~3 s on the CPU backend) (captions, and `transcript.md` is rewritten every few seconds), and the final transcript is written about a second after the session stops. `false` = transcribe the whole session after it stops |
| `language_models` | `{}` | Per-language model routing (opt-in): `{ he = "ivrit-ai/whisper-large-v3-turbo-ct2" }` transcribes every speech region detected as Hebrew with that model and all other languages with `model`, in live captions and the final transcript. The key is a Whisper language code (`"iw"` is read as `"he"`; unknown codes and empty names are dropped with a warning; a language missing from `languages` is never detected, so its entry is unused and logged). The value takes the same forms as `model`. The routed model is loaded in the background when a session starts (if its language is in `languages`), offline-first at a pinned revision like `model`; until it is ready (e.g. during its one-time download) live captions use `model` for that language, while the final transcript waits for it. Pinned Hebrew-tuned [ivrit.ai](https://huggingface.co/ivrit-ai) builds: `ivrit-ai/whisper-large-v3-turbo-ct2` (recommended) and `ivrit-ai/whisper-large-v3-ct2` are CTranslate2 (faster-whisper) builds; on the MLX backend the app loads their MLX conversions `mlx-community/ivrit-ai-whisper-large-v3-turbo-mlx` / `…-large-v3-mlx` instead (either name works on both backends). Other repos follow `allow_unpinned_models`. **Memory:** both models stay loaded, so Whisper needs about twice the RAM: a turbo build adds ~1.6 GB on the GPU (MLX, fp16), ~3 GB on the CPU at `float32` or ~1 GB at `int8`; `large-v3` builds roughly double that. If the routed model can't be loaded (refused unpinned repo, failed download, corrupt cache), its language falls back to `model` with a warning in the log and a one-time notice; the load is retried every 5 minutes (a refused unpinned repo is not) |
| `allow_unpinned_models` | `false` | Allow downloading a Whisper model with no pinned revision (a custom Hugging Face repo id). Every offered `model` name is pinned to an exact repo commit for both backends ([`revisions.py`](../src/recandcc/transcribe/revisions.py)); other repos are refused with a logged error unless this is `true`, because upstream could swap their weights. Already-downloaded models and local paths load either way |

With `live = true`, the latency is dominated by one Whisper pass per phrase (~2.5 s for
`large-v3-turbo` with the default 4 workers on an M5 Max). `workers = 1` gives every pass all
cores (~2.6 s phrase-to-text instead of ~3.4 s), but the two tracks then wait for each other
and a post-session transcription is ~40% slower. `model = "small"` gets ~1.7 s, at a clear
loss of accuracy in the final transcript too. Sessions recorded with `live = false`, sessions
left untranscribed when the app quit, and `recandcc transcribe` always use the full
post-session pass.

## `[summary]`

| Key | Default | Description |
|---|---|---|
| `enabled` | `false` | After each session's final transcript, write `summary.md` next to `transcript.md`: one section per section of the summary template (`template`; by default six, with **Action items** among them), each answered in English, regardless of the meeting's spoken language. This applies to local and cloud summaries, including menu and CLI requests; transcripts keep their original languages. The headings are the template's, as written (English by default). Runs a local LLM through mlx-lm on its own background thread, never while a recording is in progress (it waits, and pauses between chunks, or between tokens on the CPU, if a recording starts). On Windows and Linux (no MLX) it runs on the CPU through ONNX Runtime (the `onnxruntime` package) instead: Qwen2.5 1.5B Instruct as int4 ONNX (`onnx-community/Qwen2.5-1.5B-Instruct`, ~1.8 GB, pinned to a repo commit and sha256s in [`summary_cpu.py`](../src/recandcc/transcribe/summary_cpu.py), downloaded once to the app's model cache, `%LOCALAPPDATA%\RecAndCC\Cache\models` on Windows, then loaded without the network). The default `model` (Qwen3.5 4B) and the old 1.5B both map to that build, since the 4B has no CPU build (logged once at INFO, with the model names). That 1.5B is a smaller model, weaker than the 4B, especially for Hebrew and Russian and for action items. It is much slower than MLX: about 25 tokens a second on an Apple M5 Max CPU, where an 826-word meeting took about 18 seconds and a transcript of about 9,000 words (an hour of talk) about 2.5 minutes with the earlier two-call layout (each of the six sections is now a call of its own, so expect longer); laptop CPUs, Windows laptops especially, may be slower. Any other model with no CPU build is skipped there (a `language_models` one falls back to `model`, i.e. the 1.5B build), unless `model` is a local folder laid out like the pinned build (`onnx/model_q4.onnx` and `tokenizer.json`). Intel Macs aren't supported (onnxruntime has no macOS x86_64 wheel). On Apple silicon, a broken or missing mlx-lm install falls back to this CPU 1.5B (logged at INFO). The CPU path peaks at about 5 GB of RAM while loading and about 3.2 GB while generating (measured on an Apple M-series machine); 8 GB Windows laptops may struggle. A "Downloading the summary model" notice is shown on every platform before the one-time download; when the model is missing and can't be downloaded (offline), the summary is skipped with a log line and a one-time "Summary skipped" notice. Long meetings are reduced in chunks first (their notes keep the timestamps), then each section is written from those notes. `recandcc summarize <session_dir>` writes one on demand, also when this is `false`. Summaries are drafts from a small model: check names and dates against the transcript. The default model (Qwen3.5 4B) summarizes English, Russian and Hebrew transcripts in English; `language_models` (below) can send a language to another model |
| `rename_folder` | `false` | On Windows and macOS, after a successful summary, rename a finished recording once to `<day>/YYYY-MM-DD_HHMM_<topic>`. The current Meeting notes title wins. Otherwise the first section must be **Updates by person**, **Topic**, or **Summary** and supply 2–6 usable words. For custom templates, put `## Topic` first. A collision gets `-2`, `-3`, etc. RecAndCC drops trailing words to fit the path and keeps the original if too few fit. Windows retries files held in use. On macOS, another transcript rewrite on that day can briefly defer the move. Summarize again to retry. Re-summarizing an older meeting (including a pending summary at startup) can rename it. A title set after the move changes only its display name. The original folder remains encoded in the stable `session.json` ID. Topics may contain participant names and are visible to programs that index or sync the folder. An active worker or a marker of unknown origin keeps the original folder, even after a long pause. An abandoned claim with a verified local receipt allows another summary to move it. |
| `model` | `"mlx-community/Qwen3.5-4B-MLX-4bit"` | mlx-lm model: a Hugging Face repo id or a local path. The default (Qwen3.5 4B, 4-bit, **Apache-2.0**; ~3.0 GB download, which includes vision weights mlx-lm doesn't load; ~2.9-3.4 GB peak RAM while it runs, 2.9 GB measured on one machine) is pinned to an exact repo commit in [`revisions.py`](../src/recandcc/transcribe/revisions.py) and downloaded once on first use, then loaded from disk without the network; another repo needs `transcription.allow_unpinned_models` to download. It is a hybrid thinking model: summaries run with thinking off, and any thought block is stripped. Summaries take about 2.5x as long as with the 1.5B (measured on the synthetic one-hour meeting). `"mlx-community/Qwen2.5-1.5B-Instruct-4bit"` (the previous default, Apache-2.0; ~0.9 GB download; ~1.1-1.4 GB peak RAM) is also pinned and selectable. `"mlx-community/Qwen2.5-3B-Instruct-4bit"` (~1.7 GB, ~2 GB RAM) is also pinned, but its Qwen Research licence allows **non-commercial use only**; it needs `accept_qwen_research_licence = true` too. A settings file that still holds the 1.5B (saved while it was the default) moves to the default once, at the first start, recorded by a `.summary-1p5b-migrated` file next to `config.toml` (noticed once with summaries on, with how to keep the 1.5B). After that, a `model` set back to the 1.5B is kept, cached or not. Until the move, while the 1.5B is cached and the default isn't, the move waits: the 1.5B is kept, with a one-time notice, and nothing is downloaded by surprise (set `model` to the default to switch) |
| `accept_qwen_research_licence` | `false` | Must be the TOML boolean `true` (a string such as `"true"` or a number doesn't count: the app says so in a notice). `true` keeps `model = "mlx-community/Qwen2.5-3B-Instruct-4bit"` (non-commercial use only). With `false`, that model is read as an older default, which earlier versions wrote into every `config.toml`, and the current default is used instead: the switch is written to `config.toml` (only the `model` line is rewritten, so comments and layout stay) and, with summaries on, shown once as a notice. To keep the 3B afterwards, set `model` back to `"mlx-community/Qwen2.5-3B-Instruct-4bit"` and this key to `true`. Exception: while the 3B (its pinned commit) is already downloaded and the new default isn't, the 3B is kept, so offline summaries keep working and nothing is downloaded by surprise. With summaries on, the app says so once ("Keeping the cached Qwen2.5 3B summary model, which is non-commercial; …", remembered by a `.summary-3b-kept-noticed` file next to `config.toml`); set `model` to the default to switch. The switch is saved and noticed by the app at startup; CLI commands apply it in memory only. A hand edit of `[summary]` is picked up by the running app's config reload, with the same in-memory switch (only the next start saves it and shows the notice). After the switch, the 3B's cached copy (~1.7 GB, `~/.cache/huggingface/hub/models--mlx-community--Qwen2.5-3B-Instruct-4bit`) can be deleted |
| `max_tokens` | `400` | Longest generated answer (each section's answer, each chunk's notes) |
| `language_models` | `{}` | Per-language summary model: `{ he = "mlx-community/Qwen3.5-4B-MLX-4bit" }` summarises a meeting whose main language (the most speech time, overlapping speech counted once; used only to choose the model, since summaries are always English) is Hebrew with that model, all others with `model`. `{}` = `model` for every language. A model must be pinned in `revisions.py` or a local path (otherwise the entry is ignored with a warning), unless `transcription.allow_unpinned_models` is on. If the listed model can't be downloaded or loaded (offline before its download, or an mlx-lm too old for it), that summary falls back to `model`, with a log line. Hebrew meetings already get the default, `mlx-community/Qwen3.5-4B-MLX-4bit` (Qwen3.5 4B, Apache-2.0; ~3.0 GB download, which includes vision weights mlx-lm doesn't load; ~2.9-3.4 GB peak RAM while it runs), so an entry for Hebrew only matters when `model` names another model: it keeps Hebrew meetings on the 4B. Routed models are pinned like the default and downloaded once, on the first meeting that needs it; only one summary model is loaded at a time, and it is freed after each summary. Keys are Whisper language codes (`iw` = `he`). An entry with an unknown language code or an empty or non-string model name is dropped, with a WARNING log line (`ignoring unknown language 'xx' in summary.language_models`, `ignoring summary.language_models.he: not a model name`); a value that isn't a table is ignored whole (`summary.language_models must be a table; ignoring it`) |
| `template` | `""` | Path to a local Markdown file that sets the sections of `summary.md` (an example is in [`examples/summary-template.md`](examples/summary-template.md)). Each `## ` heading is one section, and the lines under it are the instruction for that section: one model call per section, on the same reduced transcript, after the notes pass (a local answer that copies non-Latin passages gets one extra English translation call; known speaker names and empty-section markers are exempt); with `prompt` in each call's system message (local) or in the request (cloud). The first `# ` line is the title; other text before the first section is ignored. At most 10 sections. The headings are used as written; the generated text is always English. In the DOCX/PDF export, the section titled like the default action items (`Action items`, `Задачи`, `משימות`) is the export's action items, wherever the template puts it; the other sections stay under the summary. Empty: the built-in template (`transcribe/default_summary_template.md`), six sections: Updates by person, Decisions, Action items, Unresolved questions, Unclear transcription, Personal data, for local and cloud summaries alike. The value is a path you choose (absolute, `~` or `..` are fine; a relative one is taken from the config folder). Read at each summary. A missing, oversized (> 16 KB), invalid or section-less file logs one warning (never transcript text) and the built-in template is used |
| `provider` | `"local"` | Who writes the summary: `"local"` (the model above, on this computer); a signed-in coding CLI, no API key: `"claude-code"` (`claude -p`, your Claude plan), `"codex"` (`codex exec`, your ChatGPT login; uses `reasoning_effort`) or `"grok"` (`cursor-agent`, a Cursor API key; tries `grok-4.7-high`, then older Grok models past a usage limit), each run per call in an empty temp folder (Claude Code with no tools, MCP servers, user settings or skills; Codex and Grok macOS-only, inside `sandbox-exec` that denies reading the home folder except the tool's own folders and keychain files, and the transcripts folder), counting against that plan's usage (two calls per summary with speaker naming); or a cloud API provider, `"openai"` (ChatGPT's API, key from platform.openai.com) or `"anthropic"` (Claude's API, key from console.anthropic.com). **Off by default.** With a cloud provider each summary sends the transcript of its own session over HTTPS to that provider (the text with its times and speaker labels, `prompt`, and the template's sections), and nothing else. A missing key opens the sign-in once per run and leaves the summary waiting for the key. Other failures (a rejected key, a network or provider error) skip that summary with a notice and never fall back to the local model. `language_models` doesn't apply to cloud summaries. The key comes from the OS keychain (service `RecAndCC`, account `openai` or `anthropic`) or from `RECANDCC_OPENAI_API_KEY` / `RECANDCC_ANTHROPIC_API_KEY`. The menu's sign-in opens the provider's key page first, then asks for the key (hidden); the key is billed per use as API credit, separate from a subscription, so set a spending limit on that site. A summary that needs a key and has none opens the same sign-in once and is written after the key is saved |
| `cloud_model` | `""` | The model of the cloud provider. `""` = `gpt-6.1` (OpenAI) or `claude-opus-5-5` (Anthropic). Ignored for `local` |
| `reasoning_effort` | `"xhigh"` | How hard the cloud model thinks: `none`, `minimal`, `low`, `medium`, `high`, `xhigh` or `max`. OpenAI gets it as `reasoning.effort` (`max` as `xhigh`); Claude gets it as `output_config.effort` with `none` and `minimal` as `low`, and `xhigh` as `high` on Opus and Sonnet 4.6. The answer gets `max_tokens` (at least 4000) and the thinking eight times that. An unknown value logs a warning and uses `xhigh`. Ignored for `local` |
| `prompt` | the default prompt | What every summary asks for, local and cloud alike, above the transcript (a local summary gives it in the system message of each section's call). The default names the six sections of the built-in template, in the same order: "Summarize this meeting using only the transcript. Include updates by person, explicit decisions, action items with owners and deadlines, and unresolved questions. Attach timestamps to decisions and actions. Preserve uncertainty. Never invent names, assignments, commitments, or explanations. Flag unclear transcription." A cloud transcript over 400,000 characters is summarised in parts first, each with this prompt. Empty or not text: the default, with a warning. The default is not written to `config.toml`, only a changed prompt is |

If a summary completed while a worker was busy, use **Summarize again** after it finishes.
A current claim from an exited local worker is recognized even after a reboot. An older empty
marker, a missing private receipt, a synced claim from another computer or a sync-conflict copy
can still block a move. A restart alone cannot establish where such a marker came from.
To recover one manually, quit RecAndCC and stop recording/transcription commands on every computer
that uses the library. Only after you can verify they have all stopped, open the meeting folder
and show hidden files (Finder **Command–Shift–.**, or Explorer **View → Show → Hidden items**).
For a finished meeting, remove only the confirmed abandoned `.writing`, `.labels-pending`,
`.recording.lock` or individual worker marker, then request another summary. Keep any marker whose owner is still running or uncertain.

## `[export]`

| Key | Default | Description |
|---|---|---|
| `template` | `""` | Path to a local TOML file that restyles the DOCX/PDF export (`recandcc export`, **Export latest transcript**). Empty: the default layout, unchanged. The value is a path you choose (absolute, `~` or `..` are fine, a relative one is taken from the config folder); it is read as a local TOML file and never executed. A missing, oversized (> 64 KB) or invalid file logs one warning (no transcript text) and the default layout is used. Read at each export |

Template keys, all optional:

```toml
title    = "Meeting {date} {time} ({duration})"   # default "Transcript {date} {time}"
header   = "Confidential"                         # extra line under the title and meta line
footer   = "{app}: {speakers}"                    # extra last line
sections = ["action_items", "summary", "transcript"]   # parts and their order; omit one to drop it; must not be empty
[headings]                                        # replace the headings of a part
summary      = "Overview"
action_items = "To do"
transcript   = "Full text"
```

Placeholders apply to `title`, `header` and `footer` only (not to `[headings]`) and are a plain `{name}` substitution (no attribute access, no formatting, no code):
`{date}` (2026-10-26), `{time}` (14:03), `{duration}` (hh:mm:ss), `{title}` (the default
title), `{app}`, `{speakers}`, `{languages}`. Unknown names stay as written. If `sections` leaves out `transcript`, the export has no transcript (a summary-only file is a valid choice; one INFO line says so); an empty `sections` is invalid and the default layout is used. `summary` and
`action_items` come from `summary.md` (US-27); the "generated by" note follows the last of them.

## `[search]`

| Key | Default | Description |
|---|---|---|
| `semantic` | `false` | Also rank transcript search by meaning, so `payment` finds "settle the invoice" (English and Russian). Off: nothing is downloaded or stored and results are the full-text ones. On: a small multilingual sentence model (`paraphrase-multilingual-MiniLM-L12-v2`, int8 ONNX, 118 MB + 17 MB tokenizer, Apache-2.0, pinned to an exact Hugging Face commit and sha256s in [`semantic.py`](../src/recandcc/semantic.py)) is downloaded once (by the background worker, never while a recording or prompt is active: it pauses or stops if one starts) to `~/Library/Caches/RecAndCC/models` (Windows: `%LOCALAPPDATA%\RecAndCC\Cache\models`) when first needed, then runs offline on the CPU. Segment embeddings are kept in the owner-only `search.sqlite3` next to the text index (never in `output_dir`), added by one background worker as transcripts are indexed (it pauses while a recording, a prompt or the transcription backlog is active, like summaries, so a backlog never competes with live captions; search never waits for it or for the download: until the model is loaded, while the indexer is embedding a chunk, or while a recording, a prompt or the backlog is active, you get full-text results only), tagged with the model that made them, and merged with the full-text ranking by reciprocal rank fusion. Meaning-only matches need a cosine similarity of at least 0.45 and rank after exact word matches. If the model can't be downloaded (offline) search stays full-text and retries later. Switching it off (a hand edit of `config.toml` is applied by the running app at once) stops the embedding worker and any download in progress, deletes the vectors and unloads the model from memory (turning it on reloads it). Only `true` or `false` is accepted: any other value (e.g. the string `"false"`) is logged as a warning and treated as `false`. Repeated queries reuse an in-memory copy of the vectors and segment text (about 2 KB per segment including its text, up to 100,000 segments, so at most ~190 MB; released when you switch it off or after 15 minutes without a search, and rebuilt after any change: the first semantic search after a change builds it, which can take a few seconds on a large index); a larger index is scored in chunks of 2,048 rows straight from the file. `recandcc search` is a one-shot process, so it does the work itself: it downloads the model if needed (with a notice on stderr, once), indexes, and waits up to 120 s for the embeddings before searching (on timeout it prints `still indexing; showing what's ready`). While the app is running and the model isn't on disk yet, `recandcc search` leaves the download to the app (which pauses it during recordings) and shows full-text matches; it waits at most 15 s for another process's download, then prints `Semantic search model not available yet: full-text matches only.` The download refuses redirects to anything but https, writes a per-process temp file under an exclusive file lock (`models/.download.lock`, shared by the app and `recandcc search`: the second process waits up to 10 minutes, then uses the finished file). Applies without a restart |

Saving from the **Settings…** window or the **Languages** menu rewrites `config.toml`
through a TOML library: values are kept, comments are not.

## Example

```toml
output_dir = "~/Transcribes"  # Windows default. On macOS the default is ~/Documents/Transcribes.

[detection]
mode = "ask"
record_mic = "calls"
ignore_apps = ["com.spotify.client", "com.apple.music", "coreaudiod", "recandcc", "rcc-audiotap"]

[detection.app_modes]
"us.zoom" = "auto"
"com.microsoft.teams" = "auto"

[transcription]
model = "large-v3-turbo"
languages = ["en", "ru", "he"]
keep_audio = false

[transcription.language_models]
he = "ivrit-ai/whisper-large-v3-turbo-ct2"   # Hebrew regions: Hebrew-tuned ivrit.ai Whisper

[summary]
enabled = true

[summary.language_models]
he = "mlx-community/Qwen3.5-4B-MLX-4bit"     # Hebrew: the default already; needed only if `model` changes
```
