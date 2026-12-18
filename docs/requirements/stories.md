# User stories

What RecAndCC does for its user, with stable IDs and acceptance criteria. Reference the IDs
in PR bodies ("Story: US-07") and test docstrings, so every behaviour can be traced to the
tests that check it. The *why* is in [intent.md](intent.md).

**Status:** ✅ done (v0.1) · 🟡 partial · ⬜ planned. Planned stories from the future-work
issues (#1–#7) get their acceptance criteria copied in here when they are picked up.

The [Windows hardware evaluation](../EVALUATION.md#windows-11-hardware) covers detection, recording,
transcription, native menus and the remaining Windows checks. CPU speed was not benchmarked.
In the baseline manual two-track recording (US-05/08), Me and Others missed the 0.25 s alignment target.
The media-to-call upgrade was exercised separately, without a timing measurement.
Across ten minutes the baseline source streams gained 0.303 s of offset. In the combined candidate's final WAVs, Others led Me by 100 ms at both markers 600 seconds apart (20 ms bins). A short check on the final capture source measured leads of 80 and 100 ms. [Timing evidence](https://github.com/Galina-Blokh/rec_and_cc/issues/5#issuecomment-7408016392)

| ID | Story | Status |
|---|---|---|
| US-01 | Auto-record calls | ✅ |
| US-02 | Auto-record videos without the microphone | ✅ |
| US-03 | Ask mode: record now, decide later | ✅ |
| US-04 | Off mode and per-app modes | ✅ |
| US-05 | Manual recording and global shortcut | ✅ |
| US-06 | Stop automatically when the audio ends | ✅ |
| US-07 | A call during a video recording becomes a call | ✅ |
| US-08 | Separate `Me` / `Others` tracks without echo | ✅ |
| US-09 | English and Russian detected automatically | ✅ |
| US-10 | Fast local transcription | ✅ GPU · 🟡 CPU slower |
| US-11 | Live captions and live transcript | ✅ |
| US-12 | Speaker labels for the other side | ✅ |
| US-13 | Readable transcripts in private folders | ✅ |
| US-14 | Works offline, nothing leaves the device | ✅ |
| US-15 | Delete old audio automatically | ✅ |
| US-16 | Permissions set up from the app | ✅ |
| US-17 | Always on, visible state | ✅ |
| US-18 | Runs on Windows | ✅ Automated Windows 11 checks on the built-in speakers and microphone ([#5](https://github.com/Galina-Blokh/rec_and_cc/issues/5)) |
| US-19 | Hebrew transcripts and right-to-left captions | 🟡 Language ID checked on a synthetic set and through the built-in mic. Optional ivrit.ai routing was outside this check (#6) |
| US-20 | Search my transcripts | ✅ search (summaries and export: see US-27, US-25) |
| US-21 | Speaker names remembered across sessions | 🟡 CLI (#62), macOS menu and Windows tray (US-26, #76); self-intro hints (#81) and overlap segmentation (#96) shipped (#1) |
| US-26 | Name speakers and forget voices from the menu | 🟡 macOS menu (first lines and an audio sample) and Windows tray (speaker-naming dialogs awaiting hardware checks) (#1) |
| US-31 | Speaker names from the call app's participant list | 🟡 shipped (#80, #1 A.3): opt-in, macOS, one-to-one only |
| US-35 | Call-app names in a room recording a call joined | 🟡 claimed (#1): fake-tested; older transcripts stay unnamed |
| US-25 | Export a transcript to DOCX and PDF | 🟡 CLI, macOS menu and Windows tray, custom templates (#4) |
| US-27 | Meeting summaries and action items | 🟡 opt-in, Apple silicon (MLX) and Windows/Linux (CPU, ONNX Runtime); no quality evaluation yet (#4) |
| US-22 | Room listening (opt-in) | 🟡 locked screen, CPU and battery not measured (#2) |
| US-23 | Sensitivity: room vs system audio | 🟡 presets and keys shipped (#7, #102); live level meters not yet |
| US-28 | Browse past meetings | 🟡 Windows 11 checks covered opening Meeting notes, Rename and Refresh (#5) |
| US-32 | Find transcripts by meaning | 🟡 opt-in; no accuracy measurement on real transcripts yet (#4) |
| US-29 | Right-to-left text readable in the Windows captions | 🟡 Mixed-direction wrapping and speaker placement measured on Windows Tk (#279, #293) |
| US-33 | Live captions name the speakers | 🟡 no accuracy measurement on real speech (#1) |
| US-30 | Change common settings in a window | 🟡 macOS (#86) and Windows (#206); human screen-reader, high-contrast and mixed-DPI checks remain |
| US-34 | Warn when recordings go to a network volume | 🟡 shipped (#110): detection is fake-tested, no real share or Windows drive checked |
| US-36 | Cloud summaries (opt-in): ChatGPT or Claude writes the summary | 🟡 backend and menus (#177): macOS menu and Windows tray (cloud-provider actions untested on Windows hardware); keys, requests and prompts fake-tested |

---

### US-01 Auto-record calls
*As the owner, I want calls (Zoom, Teams, Meet, FaceTime, Telegram…) recorded without
pressing anything, so that I never forget to record one.*

- **Given** Auto mode, **when** a call app (or an unknown app, or a browser) uses the
  microphone for 3 s, **then** a session starts with both tracks (mic and system audio).
- **Given** a gap in audio activity shorter than 3 s, **when** activity resumes, **then** the
  3 s debounce restarts instead of starting a session.
- **Given** an app in `ignore_apps` or RecAndCC itself, **when** it does audio, **then**
  nothing is recorded.

### US-02 Auto-record videos without the microphone
*As the owner, I want videos and podcasts recorded too, but without my room's sound.*

- **Given** `record_mic = "calls"` (default), **when** a media app (browser, video player)
  plays audio for 3 s, **then** only system audio is recorded.
- **Given** `record_mic = "always"` or `"never"`, **then** the mic follows that policy.

### US-03 Ask mode: record now, decide later
*As the owner, I want to be asked whether to keep a recording, without losing the start
while I decide.*

- **Given** Ask mode, **when** an app becomes active, **then** recording starts immediately
  and a "Keep it?" prompt appears.
- **When** I click **Keep**, **then** the session continues. **Always** also sets that
  app to Auto in the settings.
- **When** I click **Discard**, **then** capture stops and RecAndCC starts deleting the
  session, including audio already written. It suppresses the prompt until the app's
  audio stops. Files still in use can remain marked for deletion until the next launch.
- **Planned in [#299](https://github.com/Galina-Blokh/rec_and_cc/issues/299)** — delete
  each file as soon as it is released, retry locked files without restarting, and
  prevent late transcription work from recreating the session. A delayed retry must
  leave a newer session intact even if it reuses the same folder name.
- **Given** no answer within 30 s, **then** the recording is kept (or discarded when
  `ask_timeout_action = "ignore"`).
- **When** the audio ends before I answer, **then** the timeout policy applies.
  If I stop manually while the prompt is open, the recording is kept.
- **When** a Windows Ask prompt is answered, expires or is superseded, **then** its dialog
  closes and the tray withdraws its active Ask notification while preserving any newer notice.

### US-04 Off mode and per-app modes
*As the owner, I want to switch recording off, or treat specific apps differently.*

- **Given** Off mode, **then** nothing is ever recorded automatically; switching to Off
  stops an automatic recording.
- **Given** `[detection.app_modes]` overrides, **then** the app's own mode wins over the
  global one (an `off` override blocks it, `auto` skips the prompt).

### US-05 Manual recording and global shortcut
*As the owner, I want to record in-person meetings, where no app does audio.*

- **When** I press ⌃⌥R on macOS or Ctrl+Shift+R in a new Windows config or use the menu, **then** a manual session
  starts, or the current session stops; a toast confirms it.
- **Given** an open Windows tray menu, **when** the recording it showed ends or changes,
  **then** its stale Start or Stop click is ignored.
- **Given** a manual session, **then** it is never stopped automatically.
- **Given** I stop a manual session, **then** nothing that is still playing or talking starts a
  new recording until it has been quiet for a while (an app until its audio stops, the room for
  `stop_after_inactive_s`).
- **Given** the shortcut is taken by another app or invalid, **then** I am told once and can
  change it with `hotkey`.

### US-06 Stop automatically when the audio ends
*As the owner, I want recordings to end by themselves.*

- **When** the active app stops doing audio, **then** the session stops after 8 s (media)
  or 20 s (calls).
- **When** the tracks are silent while the app stays active (a paused tab), **then** the
  session stops after 30 s (media) or 3 min (calls).
- **When** I stop an automatic session manually, **then** it doesn't restart until that
  app's audio stops.

### US-07 A call during a video recording becomes a call
- **Given** a media session is recording, **when** a call starts, **then** the session
  becomes a call: the mic joins, aligned in time, and the call's stop rules apply.

### US-08 Separate `Me` / `Others` tracks without echo
- **Then** the mic is labelled `Me` and system audio `Others`, as separate WAV tracks.
- **Given** the mic picks up the speakers, **then** echoed `Others` speech is not shown again
  as `Me`, live or in the final transcript.
- **Given** `system_audio_scope = "app"` on macOS, **when** an app triggers a session,
  **then** `Others` records only that app's processes (also helpers that start later), and a
  call joining a media session adds the call app. Manual sessions, FaceTime, an app without
  an audio process, an outdated helper or a failing per-app tap record all system audio
  instead, and session.json records which scope was used.
- **Given** app scope on Windows 11, **when** a single trigger process tree can be
  verified, **then** its descendants are included and unrelated renderers are excluded.
  A lost target stays silent until a matching active tree is verified. The tray reports
  fallback at startup or when a second independent call joins a media session. The
  session records `all`, `app`, `all→app` or `app→all` according to the source used.

### US-09 English and Russian detected automatically
- **Given** `languages = ["en", "ru"]`, **then** each speech region gets its own language,
  so a mid-meeting switch is transcribed correctly.
- **Given** a short, uncertain region, **then** it inherits the previous region's language.

### US-10 Fast local transcription
- **Then** Whisper runs on the device: MLX on the Apple-silicon GPU with CPU workers
  alongside, faster-whisper on CPU elsewhere. A 1-hour meeting takes about 2–3 minutes
  on the GPU (M5 Max); the CPU-only path (Windows) takes about 15 minutes.
- **Given** a transcription failure, **then** the session is still saved and the error
  reported; other queued sessions continue.

### US-11 Live captions and live transcript
- **Given** `transcription.live = true`, **when** a phrase ends, **then** it appears in the
  floating captions window about 1 s later, labelled `Me` / `Others`.
- **Then** `transcript.md` is rewritten every few seconds during the recording, and is final
  a few seconds after the stop, with no second pass.
- **Given** live transcription fails or is off, **then** the whole recording is transcribed
  after it stops.
- The captions window stays on top (also over full-screen video), never takes focus,
  remembers its position and auto-scrolls unless I scrolled up. Windows dismisses captions
  when recording stops or is discarded; on macOS they hide after the 10 s finished banner.

### US-12 Speaker labels for the other side
- **Given** several people on the `Others` track, **then** the final transcript labels them
  `Speaker 1`, `Speaker 2`… in order of first appearance; `Me` is never relabelled.
- **Given** one speaker, or no speaker model, **then** the label stays `Others`.
- **Given** a large meeting (up to 20 other speakers, some with similar voices) or one speaker
  with noisy audio, **then** the number of speakers is estimated per session instead of fixed
  by a threshold, within `min_speakers` / `max_speakers` if set, and an hour still
  diarizes in seconds.
- **Given** `split_on_speaker_change = true` (opt-in) and a batch transcription
  (`live = false`, `recandcc transcribe`, re-queued session; not live sessions) on the
  faster-whisper backend or the MLX backend (mlx-whisper 0.4.3), with a segment in which the speaker changes mid-way, **then** it is split at that word boundary and each part gets its
  own speaker label, with flicker under about 1 s / 3 words ignored, the text kept word for
  word, `Me` never split, and segments without word timings (live, option off, another mlx-whisper version) unchanged.
- **Given** `diarize_overlap = true` and a speaker change without a pause, or two speakers
  at once, **then** the turn
  boundary follows the change (segmentation model), overlapped speech gets the dominant
  speaker, and that segment has `"overlap": true` in `transcript.json` (only there); without
  the segmentation model (off, offline or broken), fixed ~2 s windows as before.

### US-13 Readable transcripts in private folders
- **Then** each session is saved under `<output_dir>/<date>/<time>_<app>/` with
  `transcript.md`, `.srt`, `.json`, WAVs and `session.json`.
- **Then** the folders RecAndCC creates are readable only by the owner: `0700` on macOS; on
  Windows a protected access list (owner and SYSTEM only, nothing inherited from the parent).
- **Then** the menu lists the 10 most recent transcripts.

### US-14 Works offline, nothing leaves the device
- **Given** the models are on disk, **when** all network access is blocked, **then** a
  session records and transcribes end to end.
- **Then** models download once: every offered Whisper model (`tiny` to `large-v3-turbo`,
  both backends) pinned to an exact revision, the speaker and segmentation models verified by SHA-256 (a bad
  checksum is rejected). A custom repo without a pin is refused unless
  `allow_unpinned_models = true`.
- **Then** RecAndCC uploads nothing itself. The default output folder may still be synced
  by iCloud or OneDrive; the app detects that locally and warns once (log, notification,
  `recandcc config`), suggesting a local folder.
- **Then** this is enforced end to end: `test_offline_e2e.py` records and transcribes a
  session (live and batch) with sockets and DNS blocked; only the speaker-model download
  is attempted, and it fails fast, leaving "Others".
- **Then** logs contain events, app names and paths, never transcript text or audio.

### US-15 Delete old audio automatically
- **Given** `audio_retention_days = N` (macOS menu or Windows tray: Never / 1 / 7 / 30 /
  90; the current choice is checked), **then** WAVs of
  transcribed sessions older than N days are deleted; transcripts are always kept.
- **Given** `keep_audio = false`, **then** WAVs are deleted right after transcription. WAVs
  left behind (the app quit before a slow diarization finished, or a delete failed) are
  deleted at the next startup; audio of sessions not yet transcribed is never deleted.

### US-16 Permissions set up from the app
- **Given** first run on macOS, **then** a setup dialog requests Microphone and System audio.
- **Then** the Permissions menu shows granted / not asked / denied and opens the right
  System Settings page.
- **Given** System audio is missing, **then** I am warned before recording and after a
  completely silent recording.

### US-17 Always on, visible state
- **Then** the menu-bar icon shows Off / Ask / Auto / recording time / queued transcriptions /
  missing permission.
- **Given** "Launch at login" is on, **then** RecAndCC starts at every login.
- **Given** a worker thread crashes, **then** it is logged and I get one notice per minute
  at most, and the app keeps running.

### US-18 Runs on Windows
- **Then** redirecting `recandcc config` to a file or pipe preserves Unicode text in UTF-8 with CRLF.
- **Then** WASAPI loopback capture, pycaw detection, a tray icon and registry autostart
  implement the same interfaces; CI runs the fast suite on Windows.
- **Verified on Windows 11:** a native tray popup remained usable across a mode change.
  Selecting Auto persisted the setting, and Quit released the app's run lock.
- **Verified on Windows 11 (#5):** the default global shortcut starts and stops a manual recording.
- **Then** CPU live transcription emits Windows SAPI fixture caption callbacks before Stop and writes
  final speaker-labelled outputs. The English case passed on Windows 11; the English/Russian
  case requires a Russian desktop voice.
- **Built-in audio:** the [Windows checks](../EVALUATION.md#built-in-speakers-and-microphone)
  cover playback and microphone language detection in English, Russian and Hebrew (#5).

### US-19 Hebrew transcripts and right-to-left captions
- **Given** `languages = ["en", "ru", "he"]`, **then** each speech region gets one of the
  three languages (never Arabic or Yiddish), and Hebrew regions are transcribed in Hebrew.
- **Given** a Hebrew line, **when** it is shown in the live captions, **then** it is
  right-aligned and reads right to left, with the speaker label on the right; English words
  inside it stay readable.
- **Given** a Hebrew segment, **then** `transcript.md` wraps its text in a right-to-left
  isolate and `transcript.srt` starts its line with RLM, so editors and players render mixed
  Hebrew/English correctly; en/ru lines and `transcript.json` are unchanged.
- **Given** the three languages, **then** per-region language ID is at least 95% correct on the
  synthetic he/en/ru set, and a short region with low confidence takes its neighbour's
  language (en/ru behaviour is the same with or without `he`). This is checked on synthetic
  TTS only; accuracy on real Hebrew recordings is still open until the consented set has
  Hebrew (#13).
- **Given** `"iw"` or an unknown code in `languages`, **then** it is mapped to `he` or
  dropped with a log warning.
- **Given** the menu **Languages** (English, Russian, Hebrew, Any language), **when** I tick
  or untick one, **then** `languages` is saved (codes added by hand and their spelling kept)
  and the next piece of audio is transcribed with it; unticking the last language is refused
  unless **Any language** is chosen.
- **Given** `language_models = { he = "ivrit-ai/whisper-large-v3-turbo-ct2" }`, **then**
  Hebrew regions (live and final) are transcribed by that model, loaded once in the
  background at a pinned revision, and en/ru regions by the default model; **given** it
  can't be loaded, **then** Hebrew falls back to the default model with a log warning and a
  one-time notice, and the load is retried after 5 minutes.
- **Not yet:** a Hebrew evaluation set and WER (#6); `tests/test_hebrew_integration.py`
  covers he/en/ru switching, RTL outputs and a two-speaker dialogue on synthetic `say` audio.
- **Windows captions:** the Tk renderer handles Hebrew glyph order per wrapped line.
  For synthetic Windows 11 checks and remaining review, see US-29 and #279.

### US-20 Search my transcripts
*As the owner, I want to find what was said in any past meeting, so that I don't have to
open transcripts one by one.*

- **Given** transcripts in `output_dir`, **when** I search for words (menu **Search
  transcripts…** in the macOS menu or the Windows tray, or `recandcc search "<words>"`), **then** I get the segments that
  contain all of them, best match first, each with its session, time in the recording,
  speaker and a snippet; choosing one opens its transcript.
- **Given** English or Russian text, **then** matching ignores case and diacritics and
  matches word prefixes (`бюдж` finds `бюджет`).
- **Given** 100+ sessions, **then** a search returns in < 200 ms (`test_search_latency.py`).
- **When** a transcript is final, **then** it is indexed in the background; a changed
  transcript is re-indexed and a deleted or discarded session leaves the index.
- **Then** the index is local and owner-only, outside `output_dir` (never synced), and logs
  never contain the searched or found text.
- **See also:** local summaries and action items (US-27) and DOCX/PDF export (US-25), both
  shipped under #4.

### US-21 Speaker names remembered across sessions
*As the owner, I want to name a speaker once and see that name in later transcripts, so that
I don't have to work out who `Speaker 2` was every time.*

- **Given** `speaker_names = false` (default), **then** no voice data is stored anywhere
  (voice profiles are biometric data).
- **Given** `speaker_names = true`, **when** a final transcript is diarized, **then**
  each speaker's voice centroid is kept in the owner-only app-data `voices/` folder (never
  in `output_dir`), and
  `recandcc speakers <session>` lists the speakers with their first lines.
- **When** I run `recandcc name-speaker <session> "Speaker 2" "Anna"`, **then** that
  session's `transcript.md`, `.srt` and `.json` say `Anna`, and Anna's voice profile is saved
  (or updated as a running mean) in the owner-only app-data `voices/` folder, never in
  `output_dir`.
- **Given** a profile, **when** a later session has a speaker whose voice matches it clearly
  (cosine similarity ≥ threshold and a margin over the next profile), **then** that speaker
  is labelled `Anna`; otherwise `Speaker N`. Each name is used once per session; `Me` is
  never relabelled.
- **Then** `recandcc voices list`, `voices delete <name>` and `voices delete --all` show and
  delete the profiles (`--all` also deletes every session's voices).
- **Given** a `Speaker N` who introduces themself in their first 2 minutes ("I'm Anna",
  "Меня зовут Анна", "קוראים לי דנה"), **when** I run `recandcc speakers <session>`,
  **then** it shows `suggested: Anna (said: …)` next to that label (at most one per label,
  never for `Me`; "I'm sure", "Я думаю", "This is Paris." or "אני מדבר" are not names), with
  `speaker_names` on or off, and
  that command never renames, stores or logs anything.
- **Given** `names_from_transcript = true` (default), **when** final speaker labels are ready,
  **then** direct introductions in a speaker's first 2 minutes rename that speaker in all
  transcript formats before automatic summaries. Conflicts, duplicates, existing names and
  reported speech are rejected; unknown speakers retain their labels. Numbered speakers and an
  `Others` track diarized as a single speaker are eligible. `Me` stays unchanged for summary
  ownership; an unseparated room track is never guessed. No voice profile is learned; this works with `speaker_names` off.
- **Given** a `Speaker N` whom another speaker addresses by name at the start of a clause
  ("Mira, are you in?") and who answers within a few seconds, **then** that speaker is named
  Mira when the evidence is consistent: two such answers, or one when the name is capitalised
  at least twice in the transcript. Lists ("Nina and Omar, I believe"), fillers and clause
  openers ("Tomorrow,", "Yep,"), ties and names another label has are rejected; `Me` is never
  renamed. **Summarize a meeting…** applies this to an older meeting before summarizing it.
- **Given** `names_from_transcript = false`, **then** no automatic introduction or addressed names apply.
- **Measured (synthetic only, not validated):** a voice named once got its name on 21/21 of
  its segments in three later `say`-voice sessions; an unnamed voice was wrongly named on
  5/9 of its segments at threshold 0.6 and 3/9 at the shipped 0.75, which was tuned on the
  same small set (`tests/test_voice_recall.py`, docs/EVALUATION.md). The ≥ 90% criterion
  on real speech is still open.
- **Not yet:** naming from the menu with a voice sample, and an accuracy measurement on real
  speech and overlapping speech (#1, #13). Shipped since: overlap-aware segmentation (#96,
  opt-in until measured on real meetings); names from the call app are under US-31 (#80).

### US-26 Name speakers and forget voices from the menu
*As the owner, I want to name a speaker and delete all voice data from the menu, so that I
don't need the command line for it.*

- **Given** `speaker_names = true`, **when** I choose "Recent transcripts → Name speakers…",
  pick a session and a `Speaker N` (shown with their first lines; on macOS the name dialog
  can play a short sample of their voice), and type a name, **then**
  the result is exactly that of `recandcc name-speaker` (same function): transcript files and
  the voice profile are updated.
- **Given** `speaker_names = false` (default), **then** "Name speakers…" is greyed out and
  naming through the controller is refused.
- **When** I choose "Forget all voices…" and confirm, **then** every voice profile and every
  session's saved voices are deleted (like `voices delete --all`); cancelling (or leaving the
  dialog unanswered until it times out) deletes nothing. A session recorded or queued before
  the forget keeps no voices or call-app names either, even if it is transcribed after it.
- **Then** dialogs run off the menu thread, disk work on worker threads, and neither names
  nor transcript text are logged at INFO or above.
- **Given** the session's audio is still kept, **when** I press "Play sample" (macOS),
  **then** a few seconds of that speaker (their first segment of at least 2 s, else the
  longest, at most 6 s) play from the session's own WAV, cut into a private temp file that
  is deleted after playback (its folder on quit), off the menu thread. **Given** the audio
  was purged or is missing, or a session is recording (it would record the sample), **then**
  there is no "Play sample" button, only the first lines. A label from a call is never
  played from the user's own mic track.
- **Given** Windows, **then** the tray has the same two items; its dialogs are small tkinter
  windows on worker threads and time out as Cancel (unit-tested with fake dialogs, not yet
  checked on Windows hardware).

### US-31 Speaker names from the call app's participant list
*As the owner, I want `Speaker 2` named after the person shown in Zoom/Teams/Meet, so that I
don't have to name them myself, without the app ever asking for more permission on its own.*

- **Given** `names_from_call_app = false` (default) or `speaker_names = false` or Windows,
  **then** nothing is read from any other app.
- **Given** it is on and Accessibility is granted, **when** a call is recorded and the call
  app's participants panel is open, **then** the visible names are sampled every ~15 s on a
  worker thread and kept in the owner-only voices store (not in the session folder); in a
  only Zoom, Teams and browser call windows are read, and a name must be in two samples in a row; the panel is never opened or clicked for me.
- **Given** Accessibility is not granted, **then** nothing is read and macOS never shows its
  prompt because of RecAndCC: trust is only checked silently. Only **menu → Use names from the
  call app** explains why and opens System Settings > Accessibility.
- **Given** the participant names are exactly as many as the speakers besides `Me`, every
  voice-matched speaker matches one of them, and one `Speaker N` and one name remain,
  **then** that speaker is relabelled in the transcript (no voice profile is created from it).
  Otherwise (several unknowns, mismatched spellings such as "Robert" vs "Bob Smith", extra
  names, a disagreeing self-introduction) nothing is assigned and `recandcc speakers` lists the
  names. `Me` is never renamed.
- **Then** names appear nowhere in logs at INFO or above and nowhere outside the owner-only
  voices store (and a transcript they were used in).
- **Not yet:** matching several speakers to several names (needs active-speaker highlighting),
  tested layouts for each app version (see ARCHITECTURE). Shipped: the participant-list names
  (#80); the self-introduction hints (A.4, #81) are under US-21.

### US-35 Call-app names in a room recording a call joined
*As the owner, I want the remote speaker of a call that joined a room recording named after the
call app's participant, like in any other call, without ever being renamed myself.*

- **Given** a room recording that a call upgraded (both tracks diarized), **when** the
  transcript is written, **then** every speaker label records the track it came from
  (`"track": "me"` or `"others"` on its segments in `transcript.json`), and naming a speaker
  later keeps it.
- **Given** `names_from_call_app` and `speaker_names` are on, **when** the call app's names are
  applied, **then** only labels from the call's (system audio) track are counted and can be
  named, under the US-31 rules (as many names as call-side speakers, voice-matched speakers
  match names, one `Speaker N` and one name left, a disagreeing self-introduction wins).
  People in the room, including the owner numbered `Speaker N`, are never named or counted.
- **Given** a transcript written before labels carried their track, or a label whose track is
  unknown or mixed, **then** nothing is assigned and the kept names are deleted (fail closed).
- **Then** the rename checks the label's track again under `NAMING_LOCK`, a "forget all" since
  the session began names nobody, and names appear nowhere in logs at INFO or above.
- **Not yet:** a lone remote speaker keeps `Others`, which is never named (as in US-31).

### US-25 Export a transcript to DOCX and PDF
*As the owner, I want a transcript as a Word or PDF file, so that I can share or print it.*

- **Given** a session with a `transcript.json`, **when** I run `recandcc export <session>
  [--format docx|pdf|both]` (or choose **Export latest transcript** in the macOS menu or
  the Windows tray), **then**
  `transcript.docx` and/or `transcript.pdf` are written next to it: title, date, speakers,
  and one paragraph per segment with its timestamp.
- **Given** English, Russian and Hebrew segments, **then** all are readable; Hebrew segments
  are right to left (bidi paragraphs in DOCX, shaped and reordered text in the PDF).
- **Given** the session folder also has a `summary.md` (US-27), **then** its summary and
  action items come first in the DOCX and PDF, under their own headings and before a
  "Transcript" heading (Hebrew right to left); without `summary.md` the files are unchanged.
- **Given** `export.template` names a local TOML file, **then** its title format
  (`{date}` `{time}` `{duration}` `{title}` ...), section order and headings (summary, action
  items, transcript) and header/footer line shape the DOCX and PDF; unknown placeholders stay
  literal; a missing or invalid file logs one warning and the default layout is used
  (unchanged without a template).
- **Then** export needs no network, the files are owner-only and logs never contain the
  transcript text.
- **Given** the session folder (or a parent) is swapped for a link or junction during the
  export, **then** nothing is written through it: the folder is pinned once before anything
  is read, and both files go to that folder or the export is refused (#129). A folder that
  was already a link when the export started is exported as usual.
- **Not yet:** the PDF needs a system font with
  Latin, Cyrillic and Hebrew (Arial, DejaVu Sans), otherwise only DOCX is produced (#4).

### US-27 Meeting summaries and action items
*As the owner, I want a short summary and the action items of each meeting written next to
its transcript, so that I know what was decided and who does what without rereading it.*

- **Given** `summary.enabled = false` (default), **then** no summary is generated and no
  summary model is downloaded or loaded.
- **Given** `summary.enabled = true` with a supported local provider, **when** a session's final transcript
  is saved and final speaker naming is complete (including delayed diarization), **then** a background job (never on the audio or UI threads, and never while
  a recording is in progress: it waits, and pauses between chunks) writes
  `summary.md` next to `transcript.md`: one section per section of the summary template (by
  default six: updates by person, decisions, action items, unresolved questions, unclear
  transcription, personal data), always in English, regardless of the meeting's spoken language.
  The transcript stays in its original languages.
- **Given** a transcript longer than the model's context, **then** it is summarised in
  chunks and the chunk notes are merged (map-reduce).
- **Then** the model runs locally (mlx-lm on Apple silicon or ONNX Runtime on CPU), pinned to an exact Hugging Face commit, loaded
  from the local cache without the network, and downloaded once only on a genuine cache miss.
- **Given** no local provider is available, or the model is missing while offline, **then** the summary is
  skipped with an INFO log line and a one-time **Summary skipped** notice.
- **When** I run `recandcc summarize <session_dir>`, **then** that session's `summary.md` is
  (re)written, also with `summary.enabled = false`.
- **Given** `summary.language_models = { he = "mlx-community/Qwen3.5-4B-MLX-4bit" }`
  (Apache-2.0), **when** a meeting's main spoken language (most speech time) is Hebrew,
  **then** that pinned model writes its summary in English, loaded only then and freed
  afterwards (one summary model in memory at a time), with thinking off and any thought
  block stripped; other
  meetings, and everyone with the default `{}`, keep `summary.model`. If the routed model
  can't be downloaded or loaded, `summary.model` writes that summary instead. The same
  measure (most speech time) picks only the model; the summary is always English.
- **Then** logs never contain transcript or summary text.
- **Given** a 1-hour en/ru meeting on an M-series Mac, **then** the summary is ready within
  ~1–2 min, offline. Checked by the slow `test_summary_timing.py` (hard bound 120 s, a
  synthetic ~9,000-word en/ru transcript, model from the local cache; interim result in
  `docs/EVALUATION.md`).
- **Windows CPU:** the local ONNX Runtime provider produced a summary on Windows 11. A
  quality evaluation on real meetings remains open (#4).

### US-22 Room listening (opt-in)
*As the owner, I want a conversation next to the laptop (an in-person meeting) recorded
without pressing anything, like a call, and only when I have turned that on.* (#2, with #58)

- **Given** a fresh install (`room_listening = false`), **then** the microphone is never
  opened while nothing records.
- **Given** room listening is on and nothing records, **when** nobody speaks or I make a
  short remark (less than `room_speech_s` of speech within `room_window_s`), **then**
  nothing is recorded; **when** people talk for `room_speech_s` (6 s) within
  `room_window_s` (15 s), **then** a `room` session starts (Auto), or starts and asks whether
  to keep it (Ask).
- **Then** the session's audio begins up to `room_preroll_s` (15 s) before the trigger, so
  the first sentence is kept, with no gap or overlap, and the other track stays aligned.
- **Then** the mic is never opened twice: a room session records the monitor's own stream,
  and the monitor's mic is closed before any other session opens one.
- **Given** an app is doing audio or another app uses the mic (even one I switched off,
  stopped or that is ignored), **then** room speech starts nothing, the room mic is closed
  while the other app uses it, and nothing it heard reaches a later room session; a call
  that starts during a room session turns it into that call's session, without a second
  session, and an excluded app starting during a room session (or turning room listening
  off) stops it.
- **Given** a room session, **then** it stops after `room_stop_after_silence_s` (90 s)
  without speech; after a manual stop or a discard it doesn't restart until the room was
  quiet for `stop_after_inactive_s`.
- **Given** a room session, **then** the final transcript numbers the speakers on the mic
  track (`Speaker 1`, `Speaker 2`, …).
- **Given** the menu item "Listen for conversations in the room", **then** it switches the
  setting (saved) and closes or reopens the mic; turning it on explains the always-on mic
  indicator, the battery cost and consent, and warns if mic access is denied.
- **Then** speech detection runs on its own thread (the audio thread only copies frames);
  nothing about the room audio is logged beyond on/off states, and nothing leaves the device.
- **Not yet:** verified with the screen locked; idle CPU and battery impact measured.

### US-23 Sensitivity: room vs system audio
*As the owner, I want to tell the app how readily the room (outside, microphone) and the
laptop's own audio (inside, apps) start a recording, so that it fits a quiet office or a
noisy café.* (#7)

- **Given** `outside_sensitivity` and `inside_sensitivity` are unset (the default), **then**
  detection behaves exactly as before: `min_active_s`, `room_speech_s`, no level gate.
- **Given** *Normal* (50/50), **then** the thresholds are the plain ones, but unlike *Off* the
  noise-floor gate and its ~3 s warm-up after each mic open apply.
- **Given** a room session is recording, **then** the gate and floor are paused (frozen) and
  plain voice detection decides when the talk has ended, so a long lecture never becomes
  "background" and stops the session.
- **Given** a sensitivity 0–100, **then** the threshold is scaled 4× at 0, 1× at 50 and
  0.25× at 100: inside scales `min_active_s`; outside scales `room_speech_s` (the window widens
  so speech is at most half of it, so even 0 triggers on a real conversation) and sets a
  12–9 dB margin above the room's noise floor, judged per ~0.5 s step by its loud parts (so
  the dips between syllables still count). A non-numeric value counts as unset.
- **Given** inside low, **then** short app audio starts nothing yet; **given** inside favoured,
  **then** app audio starts a recording within a second. Apps always take precedence over the
  room: while any app does audio the room holds off (by design), and the outside setting only
  changes how much room speech starts a recording when no app does.
- **Given** a turn-taking conversation (1–3 s turns, 0.3–1.5 s pauses), **then** settings 0,
  25, 50 and 75 all start a recording, in a quiet room and in a café with the voices 10 dB
  (0, 25) or 8 dB (50, 75) over the babble; quieter voices are a known limit.
- **Given** steady background noise (a fan, 2–8 talker café babble, even if the voice detector
  calls it speech), **then** it becomes the noise floor (35th percentile of the last 20 s) and
  Normal, Noisy place and Quiet room neither start nor, after a room session, restart a
  recording; 100 is meant for quiet rooms. A mic opened mid-conversation still counts it.
- **Given** the place changes with the mic open (carried into a café, or after sleep), **then**
  the floor is relearnt (a level jump of the quieter moments, or a gap of over 5 s in the
  audio) and the new background doesn't start a recording at 25, 50 or 75.
- **Given** the laptop slept, **then** the speech and audio from before the gap are forgotten:
  nothing triggers on them and a session never starts with pre-sleep audio. **Given** an app
  played audio (the room holds off), **then** its playback never becomes the room's floor.
- **Then** a room session's live transcript starts with the whole pre-roll, even when a low
  outside sensitivity widened it beyond `room_preroll_s`.
- **Given** the menu "Sensitivity" (Off / Quiet room / Normal / Noisy place), **then** the
  preset applies at once and only its two keys are written to `config.toml`, so hand edits
  to other keys are kept; "Off" removes them.
- **Not yet:** a settings window with live level meters, a per-source speech score, caption
  priority between the tracks.

### US-28 Browse past meetings
*As the owner, I want to see my past meetings in one place and open, rename or delete them,
so that I don't have to dig through dated folders.*

- **When** I choose **Meeting notes…** (macOS menu or Windows tray), **then** I see the
  sessions in `output_dir`, newest first, each with its title (the triggering app, "Manual
  recording", or the title I gave it), date and time, duration, speakers, languages and
  whether it is transcribed; discarded sessions are not listed. The folder is read off the
  UI thread.
- **Given** a session folder with a `summary.md`, **then** its first lines show as an
  excerpt and I can open it; without one the listing works the same, minus that action.
- **When** I pick a session, **then** I can open its transcript, reveal its folder, rename
  it or delete it. A rename is stored as `title` in `session.json` (older files without it
  still load) and an empty title goes back to the default.
- **When** I delete a session and confirm, **then** its folder goes to the Trash / Recycle
  Bin (permanently via `discard_session` where there is none), it leaves the search index,
  the recent list and the stored speaker voices (those don't come back from the Trash).
  If the Trash refuses it, nothing is deleted and I am told. If the Trash takes only part
  of it, the rest is deleted for good (files in use: at the next start) and I am told. A
  folder that is a link, or not inside `output_dir`, is never deleted.
- **Given** a session from its start until its transcription is done, **then** rename and
  delete are refused with a notice.
- **Then** logs never contain titles, excerpts or transcript text.
- **Not yet:** a native macOS window (it is a pair of dialogs) (#4).

### US-32 Find transcripts by meaning
*As the owner, I want a search for "payment" to also find "we need to settle the invoice",
so that I find a discussion without remembering its exact words.*

- **Given** `[search] semantic = false` (default), **then** nothing is downloaded, embedded
  or stored, and search results are exactly the full-text ones (US-20).
- **Given** `semantic = true`, **then** a small multilingual sentence-embedding model
  (English and Russian) is downloaded once, pinned to an exact revision and sha256, and runs
  offline afterwards (US-14); no other network access.
- **When** a transcript is indexed, **then** its segments are embedded in the background
  (off the UI and audio threads) into the same local, owner-only index; unchanged sessions are
  not re-embedded and deleted sessions leave the vectors with their text.
- **When** I search, **then** the full-text ranking and the meaning ranking are merged
  (reciprocal rank fusion): a segment found by both comes first, then exact word matches,
  then meaning-only matches (only above a similarity floor), and words are still
  highlighted. Search never waits for embedding: while the model is downloading or loading,
  or part of the archive is not embedded yet, I get the full-text (plus already embedded)
  results.
- **When** I switch it off again, **then** the stored vectors are deleted at the next sync (the text index stays).
- **Not yet:** an accuracy measurement on real transcripts, multi-segment chunks, and
  summaries (#4).

### US-29 Right-to-left text readable in the Windows captions
*As a Hebrew speaker on Windows, I want mixed Hebrew/English/number captions to read
correctly.*

- **Given** a Hebrew line in the Tk captions, **then** Windows handles bidirectional
  layout with the speaker label at the right edge and the line right-justified.
- **Given** English words or numbers inside Hebrew, **then** they keep their reading order
  (`3.5`, `1,000` stay whole) and brackets are mirrored. Incoming direction controls
  cannot override the Hebrew layout. A balanced right-to-left embedding ends before
  the speaker label. Wrapped pieces without strong right-to-left characters keep
  their original order, including punctuation and accented letters (#279).
- **Windows Tk 8.6.15:** copying captions from the widget may include invisible
  U+202B and U+202C display markers. These markers are never added to the saved
  transcript. Recheck layout and speaker label placement on Tk 8.7 or 9.
- **Given** an English or Russian line, **then** it is unchanged (`label<TAB>text`); macOS
  captions and the transcript files are unchanged.
- **Given** a Hebrew line longer than the window, **then** it is wrapped at word boundaries
  in logical order first. Windows Tk lays out each piece independently. The right-aligned
  label stays on the first line. Very long single words are hard-split.
- **Verified on Windows Tk 8.6.12:** the [isolated rendering test](../windows-caption-check.md)
  separates the label and body by changing their colours independently. All eight layout
  cases passed, including long lines at both widths. The previous mask counted some
  body pixels as part of the label (#293).

### US-33 Live captions name the speakers
*As the owner, I want live captions to say `Speaker 1` / `Speaker 2` instead of `Others`, so
that I can follow who says what during the call.*

- **Given** `live_speaker_labels = true` (default) and the speaker model on disk, **when** a
  finished `Others` caption is shown, **then** it says `Speaker N`, the same N for the same
  voice for the whole session; a clearly different voice gets a new number (at most 8
  speakers). `Me` stays `Me`.
- **Given** a room session, or a call that started as a room, **then** captions keep `Me` /
  `Others` (the final transcript numbers `Me`'s speakers first, so live numbers would clash);
  decided at session start, so a call upgraded to a room mid-way keeps its live labels.
- **Then** the labels are display only: the final transcript keeps the offline diarization.
- **Given** the model is not on disk, **then** captions keep `Others`, nothing is downloaded
  and nothing is logged above DEBUG.
- **Then** the work never runs on a capture callback or the UI thread, and when it falls
  behind, requests are dropped rather than queued without limit.

### US-30 Change common settings in a window
*As the owner, I want a settings window with the options I change most, so that I don't have
to edit `config.toml` by hand.*

- **Given** Windows, or macOS with a helper that has the `settings` subcommand, **when** I choose
  **Settings…** in the menu, **then** a window shows mode (off/ask/auto), transcripts folder,
  languages (English, Russian, Hebrew), keep audio, live captions, speaker names and the
  shortcut (read-only), without blocking the menu bar or tray.
- **When** I press Save, **then** the values are validated by the app and written to
  `config.toml` (other keys are kept) and applied at once; **when** I cancel or close the
  window, **then** nothing changes.
- **Given** invalid values, **then** nothing is written and a notice says so.
- **Given** an unavailable Windows dialog or a missing or older macOS helper, **then** the app says so and opens `config.toml`
  instead.
- **Then** the window shows no transcript or audio content, uses no network and asks for no
  new permission.
- **Not yet:** the other keys (detection tuning, hotkey editing), a two-way helper protocol.

### US-34 Warn when recordings go to a network volume
*As the owner, I want a warning when my transcripts folder is on a network share, so that I
know recordings and transcripts leave this computer.*

- **Given** `output_dir` is on an SMB, AFP, NFS or WebDAV mount (macOS), a UNC path or a
  mapped network drive (Windows), or an NFS/CIFS/SSHFS mount (Linux), **when** the app starts,
  `output_dir` changes (also from Settings) or the menu refreshes, **then** a notification
  says so and suggests a local folder; it is shown once per folder, and `recandcc config`
  prints the same warning.
- **Then** recording is never blocked, the check asks the OS about the volume (no subprocess, no traffic of its own; a dead mount
  is probed on a side thread with a short wait, so the menu never hangs) and
  logs contain the kind of share but never the path.
- **Not yet:** shares that a sync or FUSE tool presents as a local disk are not detected.

### US-36 Cloud summaries (opt-in)
*As the owner, I want a meeting's summary written by ChatGPT or Claude when I choose it, so that it
is more thorough than the small local model, knowing that the transcript of that meeting then
leaves this computer.* (#177)

- **Given** `summary.provider = "local"` (default), **then** nothing is sent and no key is read.
- **Given** `summary.provider` is `"openai"` or `"anthropic"` and summaries are on, **when** a
  session's final transcript is written, **then** one request for that session goes to that
  provider with the prompt, the transcript with the time of each paragraph and the template's
  sections (a transcript over 400,000 characters goes in parts first); `summary.md` keeps the
  usual title and says it was written in the cloud, and by which model.
- **Given** a rejected key, a network failure or a
  provider error, **then** the summary is skipped with a notice (once for each reason, as for
  local summaries), and the local model is not used. Rate limits and server errors are retried
  twice first (after the server's `Retry-After`, at most 60 s, else 2 s and then 4 s).
- **Then** the key is never logged or shown, logs never contain transcript or summary text, and
  requests use HTTPS with certificate checks.
- **Given** a cloud summary has no key, **then** the provider's key page opens once, the key prompt
  follows, and the summary is written after a key is saved (no failure notice is the only outcome).
- **When** that setup is cancelled, **then** the summary waits without repeated idle retries and
  a notice explains how to sign in from the menu. A provider change, including a config reload,
  resumes waiting summaries using the current choice.
- **When** Local is selected, **then** it applies immediately for new summary work, an older cloud
  dialog cannot override it, and a failed settings save never silently restores cloud summaries.
- **Not yet:** a Windows hardware check of the tray's opt-in cloud actions and a quality evaluation on real meetings (#4).
