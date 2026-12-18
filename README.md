# RecAndCC: Record & Closed-Captions, locally

**[RecAndCC Project Retrospective](docs/reports/workshop.html)** · Download the HTML to read the lessons and explore the chart data offline.

A small always-on menu-bar app that notices when your computer is playing or capturing voice
(Zoom/Teams/Meet calls, YouTube, podcasts, any video), records **audio only**, and turns it
into a **text transcript with speaker labels**. Everything runs on your machine: no cloud, no
account, nothing uploaded.

- 🎙️ Records **you** (microphone) and **everyone else** (system audio) as separate tracks,
  so the transcript knows who spoke: `Me` / `Others`.
- 🗣️ **Speaker labels** for the other side: in a 5-person call, `Others` is split into
  `Speaker 1`, `Speaker 2`, … in the final transcript (offline speaker diarization, a few
  seconds per hour of audio). Live captions label them too (`live_speaker_labels`), provisionally: a live `Speaker 2` can be a different person than the final transcript's `Speaker 2`, because both cluster independently. Opt in to
  `speaker_names` and name a speaker once (`recandcc name-speaker`): later sessions
  recognize that voice and write `Anna` instead of `Speaker 2`. Optionally (macOS,
  `names_from_call_app`, off by default) the name shown in the call app's open participants
  panel can be used when it is unambiguous; see [Names from the call app](#names-from-the-call-app).
- 🏷️ **Names from the conversation**: after transcription, clear self-introductions such as
  “My name is Sebastian”, and names the others address a speaker by (“Donovan, you were
  there?” followed by that speaker's answer), replace speaker labels in every transcript
  format, so summaries use real names. Then, before each summary, the summary model reads
  who is who from the whole conversation (as a person would) and names the remaining
  `Speaker N` too; a name is written into the transcript only when the name and a quote
  proving it are really in the transcript. On by default (`names_from_transcript`);
  uncertain names keep their labels and `Me` stays the owner label. **Summarize a
  meeting…** applies it to older meetings too. With a cloud summary provider this is one
  more request with the same transcript. It does not learn voice profiles.
- 🌍 **English and Russian** are detected automatically, even when the language switches
  mid-meeting. **Hebrew** can be added (`languages = ["en", "ru", "he"]`): captions and
  transcripts show it right to left. [Windows caption checks](docs/windows-caption-check.md)
  measure speaker placement and wrapping in mixed Hebrew and English. Hebrew accuracy with the stock model
  is not yet tuned; for better Hebrew, opt in to the Hebrew-tuned
  [ivrit.ai](https://huggingface.co/ivrit-ai) Whisper: with
  `language_models = { he = "ivrit-ai/whisper-large-v3-turbo-ct2" }` Hebrew regions are
  transcribed by it (its MLX build on the Apple-silicon GPU), English and Russian by the
  default model. It is downloaded once, pinned, in the background when a session starts, and needs about
  as much memory again as the default model.
- 🧠 Local Whisper (`large-v3-turbo`) on the **Apple-silicon GPU** (MLX), with CPU threads
  working alongside: a 1-hour meeting transcribes in about 2–3 minutes. The final transcript is ready a moment
  after recording stops. See [Windows](#windows) for device selection and [the CPU transcription checks](docs/EVALUATION.md#windows-11-hardware).
- 🟡 Three modes: **Off**, **Ask** (starts recording and asks "Keep it?"), and **Auto**. You
  can also set a different mode per app.
- 🔐 On macOS, a first-run setup dialog guides you through permissions. On Windows, the tray can open microphone privacy settings.
- 💻 macOS 14.4+ menu-bar app and Windows 11 tray app. [Run the Windows app from source](#windows).

Windows saves new sessions in **`%USERPROFILE%\Transcribes`** by default.
On macOS the default is **`~/Documents/Transcribes`**. Each session has its own
`<date>/<time>_<app>/` folder.

```
2026-10-26/
  143005_zoom-us/
    transcript.md    ← readable transcript
    transcript.srt   ← subtitles
    transcript.json  ← machine-readable (segments, timestamps, languages)
    me.wav, others.wav, session.json
```

Sample `transcript.md`:

```markdown
# Transcript 2026-10-26 14:30
- **Trigger:** call (zoom.us)
- **Duration:** 00:42:10
- **Languages:** en, ru

**[00:00:02] Speaker 1:** Hello team, this is the weekly sync. We will discuss the release schedule.
**[00:00:09] Me:** Привет всем, давайте обсудим бюджет на следующий квартал.
**[00:00:15] Speaker 2:** Sounds good. I have the numbers from the last quarter ready.
**[00:00:21] Speaker 1:** Great, let's start with those.
```

---

## Install (macOS)

Requirements: macOS 14.4 or later, Xcode Command Line Tools (`xcode-select --install`),
[Homebrew](https://brew.sh) and [uv](https://docs.astral.sh/uv/) (`brew install uv`).

```bash
git clone https://github.com/Galina-Blokh/rec_and_cc.git
cd rec_and_cc
uv sync                               # Python 3.12 + dependencies into .venv
./native/macos/build_app.sh --install # builds RecAndCC.app → ~/Applications
open ~/Applications/RecAndCC.app
```

The first transcription downloads the Whisper models once (~1.6 GB `large-v3-turbo` +
~145 MB `base` for language detection) into `~/.cache/huggingface`. After that, everything
works offline.

> The app runs the Python code from the folder you cloned into, so keep that folder where it
> is. If you move it, rebuild the app with `./native/macos/build_app.sh --install`.

## First run: permissions

macOS requires your explicit consent before any app can hear the microphone or what your Mac
plays. RecAndCC asks for both in a setup dialog. Click **Grant now**, then **Allow** in each
system prompt.

You can check or fix permissions at any time in **menu bar icon → Permissions**:

| Shows | Meaning | Click "Grant…" to |
|---|---|---|
| ✅ granted | all good | (nothing) |
| ⚠️ not asked | macOS hasn't asked yet | show the macOS prompt |
| ❌ denied | you declined earlier | open the right page in System Settings |

Without **System audio** permission, macOS gives the app silence instead of an error. The
app warns you before recording, and again after a recording that came out completely silent.
After setup, test once: play a YouTube clip in Ask mode, click **Keep**, stop it, and check
that the transcript has text.

## Using it

The menu-bar icon shows the state:

| Icon | State |
|---|---|
| ⚪ | Off: never records |
| 🟡 | Ask mode, idle |
| 🎧 | Auto mode, idle |
| 🔴 03:12 | Recording (elapsed time), including while a "Keep it?" pop-up is open |
| ⏳ | Transcriptions in progress (number = queued sessions) |
| ⚠️ (prefix) | A needed permission is missing |

These menu items are available on macOS and Windows unless marked *macOS only*. See the [Windows hardware results](docs/EVALUATION.md#windows-11-hardware) for the native menu and tested shortcut.
- **Record now** (Windows tray, only while an Ask prompt is pending): answers it with "record".
- **Mode → Off / Ask / Auto**
- **Start recording / Stop recording  ⌃⌥R**: manual control. A manual recording only stops
  when you stop it. The global shortcut **⌃⌥R** (Control+Option+R; Ctrl+Shift+R on new Windows installations) does the same from
  any app without opening the menu: it stops whatever is recording, otherwise it starts a
  manual recording, and a small toast confirms it. Change or disable it with `hotkey` in the
  settings.
- **Show live captions**: on/off switch for the floating captions window (saved to settings).
- **Listen for conversations in the room** (off by default): while nothing records, the mic
  stays on (macOS shows the orange dot the whole time; it costs some battery, and Bluetooth
  headsets switch to their call profile) and about 6 s of speech within 15 s near the laptop
  starts a recording, as in Auto/Ask mode, including the 15 s before it (system audio is
  recorded too, all of it: there is no app to follow; with `system_audio_scope = "app"` only
  the call app once a call joins). It stops after 90 s without speech. Apps take precedence:
  nothing starts while another app plays or uses the mic (music too), and a room recording
  stops if an app you switched off, stopped or ignore starts. The people in the room become
  `Speaker 1`, `Speaker 2`, … in the transcript (one person alone stays `Me`); if a call joins,
  its participants are numbered after them. Tell the people in the room: recording them may need their consent.
- **Sensitivity** (Off by default): presets *Quiet room / Normal / Noisy place* for how
  readily the room (microphone) and app audio start a recording; a noisy place needs more
  and louder-than-background speech. Fine-tune with `outside_sensitivity` /
  `inside_sensitivity` in the settings.
- **Open live transcript**: opens the current (or last) live session's `transcript.md`.
- **Recent transcripts**: the last 10, click to open.
- **Search transcripts…**: full-text search across all your transcripts (English, Russian,
  any language); pick a match to open its transcript. Same as `recandcc search`. On
  Windows the tray item opens a small window: type the words, press Enter, and
  double-click a match (time, speaker, snippet) to open it.
- **Recent transcripts → Name speakers…** (only with `speaker_names = true`): pick a session
  and a `Speaker N` (their first lines are shown to help), type a name. On macOS, **Play
  sample** in the name dialog plays a few seconds (up to 6 s) of that speaker from the
  session's own audio while it is still kept (not while recording); the clip is a temp
  file deleted after playback. Same as `recandcc name-speaker`. On Windows the tray shows
  small windows for the same steps.
- **Forget all voices…**: after a confirmation, deletes every voice profile and all saved
  session voices (`recandcc voices delete --all`), including those of sessions still waiting
  to be transcribed. Closing the confirmation, or leaving it until it times out, deletes nothing.
- **Export latest transcript (DOCX + PDF)**: writes `transcript.docx` and `transcript.pdf`
  next to the newest transcript. Same as `recandcc export`. If the session has a
  `summary.md`, the summary and action items come first (their freshness follows the transcript text, start/end/text, not file times, so speaker renames and call-app names keep them; deleting `.summary-source` falls back to the file-time rule, which also applies to sessions summarised before this version). The export renders the summary's
  headings, bullets, numbered items and notes (Hebrew headings follow the text, right to left).
- **Meeting notes…**: your past sessions, newest first, with title (the app that triggered
  it, or one you gave it), date and time, duration, speakers, languages and whether it is
  transcribed. Pick one to open its transcript or `summary.md` (if there is one; its first
  lines show as an excerpt), **Summarize** it (writes or redoes `summary.md` with the local
  model, also when automatic summaries are off; its sections are the summary template's (the built-in six unless `summary.template` is set),
  reveal its folder, rename it (the title is kept in
  `session.json`) or delete it. Delete moves the folder to the Trash / Recycle Bin and drops
  it from the search index; a session still recording or waiting to be transcribed can't be
  changed. On macOS it is a pair of dialogs; on Windows a small window with buttons.
- **Summarize a meeting…**: lists the meetings that have a transcript, newest first; the one
  you pick gets its `summary.md` written, as **Summarize** in Meeting notes does. A summary you
  asked for from this menu or from Meeting notes opens when it is written, with a "Summary
  ready" notice naming the meeting; automatic summaries never open anything. On Windows the
  list is a small dialog.
- **Open transcripts folder**
- **Permissions**: status and "Grant…" actions.
- **Launch at login**: starts RecAndCC every time you log in. Turn it on once.
- **Languages**: English / Russian / Hebrew checkboxes, plus **Any language**: which
  languages speech is detected among (`languages` in the settings). Applies at once, also to
  the rest of a recording in progress; at least one stays ticked unless Any is chosen. Codes
  you added in the settings by hand are kept and listed as "Also from settings".
- **Use names from the call app** (*macOS only*, off by default): see
  [Names from the call app](#names-from-the-call-app).
- **Delete audio after**: Never / 1 / 7 / 30 / 90 days. Audio of transcribed recordings is
  deleted after that many days; transcripts are always kept. Choosing a value deletes at once
  the transcribed audio already older than that ("1 day" deletes transcribed audio more than
  a day old). Any number of days can be set as `audio_retention_days` in the settings.
  Session folders that are links (symlinks, junctions) to somewhere else are skipped (logged once per folder).
- **Settings…** opens a native Windows or macOS window for mode,
  transcripts folder, languages, keep audio, live transcription, the live captions window,
  speaker names and the Whisper model (only the pinned models listed in
  [CONFIGURATION.md](docs/CONFIGURATION.md)). Saved values apply at once, live transcription
  from the next session, and a model change after the app restarts (a model not on disk yet
  is downloaded once then). On Windows, Browse selects an existing folder. Type a full path
  to create a new private transcripts folder when you save. The shortcut is read-only.
  If the selected Windows text size makes the dialog too large for the monitor, Settings
  reduces its own font size until the controls fit.
  If the window is unavailable, the app opens `config.toml`. On macOS the window requires
  the settings helper built with `./native/macos/build.sh`.
- **Edit config.toml** opens `config.toml` (changes
  to detection settings, `hotkey` and `languages` apply live).
- **Reveal logs**: shows the log folder in Finder / Explorer.
- **Quit RecAndCC** (**Quit** in the Windows tray)

### Live captions

While a session is being transcribed live, a small floating window at the bottom of the
screen shows the text as it is spoken, one line per phrase, labelled `Me` and, for others,
`Speaker 1`, `Speaker 2`, … (provisional; `Others` with `live_speaker_labels = false`)
(English and Russian mixed freely). It stays on top of other windows, including full-screen
video and Zoom, on every desktop, and never takes keyboard focus. Drag or resize it and it
remembers where you put it. It scrolls along with new text unless you scroll up to reread
something. On Windows, stopping or discarding a recording dismisses its captions. A kept
transcript finishes in the background and the tray announces when it is ready. On macOS the
panel shows "Recording finished — transcript saved" and hides after 10 seconds.
On Windows, Hebrew captions read from right to left with the speaker label on the right.
Embedded English words, identifiers and times retain their own reading order.
The close button hides it until the next recording; to turn
captions off for good, untick **Show live captions** in the menu. Captions need live
transcription (`transcription.live = true`, the default).

While recording, `transcript.md` in the session folder is rewritten every few seconds, so
you can open it mid-meeting (**Open live transcript**). Text arrives about 1 s after each
phrase on an M5 Max with `large-v3-turbo`: almost all of that is one Whisper pass. For
faster captions see the `workers` / `model` trade-offs in
[docs/CONFIGURATION.md](docs/CONFIGURATION.md). The very first recording after the app starts
shows captions only once the model has loaded (a few seconds).

### In-person meetings with the global shortcut

A meeting in a room doesn't make any app play or capture audio, so nothing triggers a
recording unless **Listen for conversations in the room** is on.

**macOS.** Press **⌃⌥R** (Control+Option+R) when it starts and again when it ends.
The shortcut works in every app, needs
no extra permission (no Accessibility / Input Monitoring), and uses the physical R key, so it
works with a Russian keyboard layout too. While RecAndCC runs, the shortcut belongs to it, so
the default avoids ⌘⇧R (hard reload in Chrome, Reader in Safari). If another app already
registered the shortcut, RecAndCC tells you once; pick another one, e.g.
`hotkey = "<cmd>+<shift>+r"`.

**Windows.** New installations use **Ctrl+Shift+R**. It starts a microphone and system-audio
recording or stops the current recording, including an automatically detected call. While
RecAndCC owns this shortcut, it takes precedence over application shortcuts such as browser
hard reload and Outlook Reply All. Apps that intercept keyboard input, such as remote desktop
clients, can handle it first. Set `hotkey = "<ctrl>+<alt>+r"` or `hotkey = ""` to keep
Ctrl+Shift+R available to other apps. Existing config files keep their saved value.
Global registration and recording start/stop were verified on Windows 11 in [#5](https://github.com/Galina-Blokh/rec_and_cc/issues/5).

### When does it record?

1. Every second the app checks which apps are playing or capturing audio.
2. Apps are classified using the lists in your settings: **call apps** (Zoom, Teams,
   FaceTime, Slack, Discord, Telegram, WhatsApp…), **media apps** (browsers, video players),
   and **ignored apps** (Spotify, Music, system sounds). An unknown app that uses the
   microphone counts as a call; a browser that uses the microphone (Google Meet) counts as a
   call too.
3. When an app has been active for 3 s, recording **starts**. In Auto mode that's all. In
   Ask mode, recording starts before you answer **Keep it?**
   - **Keep** continues recording. If you don't answer within 30 seconds, the default is
     to keep the session. Set `ask_timeout_action = "ignore"` to discard it instead.
   - **Discard** stops capture and starts deleting the session in the background,
     including audio already written. If a file is still in use, RecAndCC warns you
     and retries deletion at the next launch. The prompt won't reappear until that
     app's audio stops. Using **Stop** instead keeps the recording.
   - **Always** keeps the session and sets that app to Auto for future recordings.
4. Recording stops when the app stops doing audio: after 8 s for videos, 20 s for calls
   (calls have natural pauses). It also stops after 30 s of silence for videos (e.g. a
   paused tab), 3 minutes for calls. The transcript has been built while recording (see
   [Live captions](#live-captions)), so it is final a few seconds after the stop. With
   `transcription.live = false` the whole recording is transcribed after it stops instead.

The microphone is recorded only for **calls** by default, so watching YouTube doesn't
capture your room. If a call starts while a video is already being recorded, the session
becomes a call: the microphone joins in, lined up in time, and the recording follows the call
instead of stopping when the video ends. You can change this with `record_mic` in the settings.

By default, system audio (`Others`) includes sounds from other apps. A notification or a video in
another tab ends up in the recording too. On macOS, `system_audio_scope = "app"` records only
the app that started the session (Zoom, the browser tab's browser…) and its helper
processes; if a call starts during a video, both apps are recorded. Manual recordings always
take everything, and so does FaceTime (its calls play through a system process). It is off
by default until it has been checked with Zoom, Teams and Meet calls.

On Windows 11, `detection.system_audio_scope = "app"` records an identified application
and its child processes, including other tabs in the same browser tree. If the app cannot
be isolated when a session starts, the tray reports the switch to system-wide capture.
After a running app exits, its track stays silent until a matching active replacement
can be identified. [Selection and fallback details](docs/adr/0016-windows-process-loopback.md)

## Settings

`~/Library/Application Support/RecAndCC/config.toml` (Windows:
`%LOCALAPPDATA%\RecAndCC\config.toml`). It is created on first run. All options are
documented in **[docs/CONFIGURATION.md](docs/CONFIGURATION.md)**. The most useful ones:

```toml
output_dir = "~/Transcribes"  # Windows default. On macOS the default is ~/Documents/Transcribes.

[detection]
mode = "ask"                 # off | ask | auto
record_mic = "calls"         # always | calls | never
[detection.app_modes]        # per-app overrides
"us.zoom" = "auto"
"com.google.chrome" = "ask"

[transcription]
model = "large-v3-turbo"     # tiny | base | small | medium | large-v3 | large-v3-turbo
languages = ["en", "ru"]     # auto-detect among these, e.g. ["en", "ru", "he"] ([] = any)
language_models = {}         # per-language model, e.g. { he = "ivrit-ai/whisper-large-v3-turbo-ct2" }
keep_audio = true            # false = delete WAVs after transcription (~115 MB per track-hour)
live = true                  # transcribe while recording (false = after the session stops)

[summary]
enabled = false              # true = summary.md with action items after each meeting (local LLM)
```

### Meeting summaries (opt-in)

With `[summary] enabled = true`, each finished transcript also gets a
`summary.md` in its folder: one section per section of the summary template (by default six: updates by person,
decisions, action items with owners and deadlines, unresolved questions, unclear
transcription, and the kinds of personal data mentioned), always written in English, including
for Russian, Hebrew and mixed-language meetings. The transcript stays in its original languages.
This also applies to summaries requested from the menu or CLI and to cloud summaries. If the local
model copies a non-Latin passage, one extra translation pass converts it to English.
The default model is
Qwen3.5 4B (4-bit, Apache-2.0), a hybrid thinking model run with thinking off: ~3.0 GB
download, ~2.9-3.4 GB of RAM while it runs (2.9 GB measured on one machine). Summaries take
about 2.5x as long as with the 1.5B (measured on the synthetic one-hour meeting). The model
understands English, Russian and Hebrew transcripts and summarizes them in English. It runs in the
background after the transcript is final, and waits while you are recording, so captions are
never slowed; it is downloaded once, pinned to an exact version, and nothing is sent anywhere.
It is a draft: check names and dates against the transcript. Settings files saved while the
previous default, Qwen2.5 1.5B Instruct (Apache-2.0, ~0.9 GB), was the default hold it without
anyone choosing it, so it moves to the 4B once, at the first start (saved to `config.toml`,
with a one-time notice that says how to keep the 1.5B). A `.summary-1p5b-migrated` file next to
`config.toml` records the move, so a 1.5B set by hand afterwards is kept, cached or not. Until
the move, while the 1.5B is downloaded and the 4B isn't, the 1.5B is kept, so offline summaries
keep working. The larger `model = "mlx-community/Qwen2.5-3B-Instruct-4bit"` (~1.7 GB,
also pinned) is under the Qwen Research licence: non-commercial use only. It was the default
before that, and older settings files hold it the same way, so it is replaced by the default
(saved to `config.toml`, with a one-time notice) unless you also set
`accept_qwen_research_licence = true` under `[summary]` (after a switch, set `model` back to the
3B as well; only that line is rewritten, so comments stay). If the 3B is already downloaded and
the new default isn't, it is kept for now, so offline summaries keep working. On Windows (and
Linux) there is no MLX, so the CPU runs a pinned, checksum-verified int4 ONNX build of the Qwen2.5
1.5B Instruct through ONNX Runtime (the `onnxruntime` package the app already installs; ~1.8 GB,
downloaded once). The default 4B and the old 1.5B both map to it, because the 4B has no CPU build;
that mapping is logged once at INFO. That 1.5B is a smaller model, weaker than the 4B, especially
for Hebrew and Russian and for action items. Other models are skipped there. It is much slower
than on Apple silicon: about 25 tokens a second on an Apple M5 Max CPU. An 826-word meeting took
about 18 seconds, and a transcript of about 9,000 words (an hour of talk) about 2.5 minutes
(laptop CPUs may be slower). Offline before the model is downloaded, the summary is skipped with a notice. Intel Macs aren't
supported (onnxruntime has no macOS x86_64 wheel). On Apple silicon, a broken or missing mlx-lm
install falls back to this CPU 1.5B (logged at INFO). The CPU path peaks at about 5 GB of RAM
while loading and about 3.2 GB while generating (measured on an Apple M-series machine), so 8 GB
Windows laptops may struggle.
It waits for
the speaker labels and names have been saved (a slow diarization delays it), a summary cut short by quitting is redone
at the next start (a `.summary-pending` marker in the session folder; a `.summary-source` file records a fingerprint of the transcript text the summary was made from), and after
`recandcc name-speaker` the app redoes an existing `summary.md` with the new name once idle. Renaming a speaker in the menu, or call-app names, keeps the existing summary, whose text may still mention the old label. Old summaries are not given a fingerprint afterwards: one computed now could describe a transcript that already differs from what the summary was made from.

Hebrew meetings already get the default model, so `summary.language_models` needs no Hebrew
entry. Add one only to keep Hebrew meetings on Qwen3.5 4B after you change `model` to another
model; meetings in other languages keep `model`:

```toml
[summary.language_models]
he = "mlx-community/Qwen3.5-4B-MLX-4bit"   # the default already; ~3.0 GB once, ~2.9-3.4 GB RAM while it runs
```

The language with the most speech time picks the model; the summary is always in English. The
model is downloaded once (pinned) on the first meeting that needs it, and freed after each
summary; if it can't be downloaded or loaded, the default model writes that summary.

## Command line

Everything the app does is also available from the terminal (`uv run recandcc …` in the
repo):

| Command | What it does |
|---|---|
| `recandcc run` | Start the menu-bar app (what RecAndCC.app runs) |
| `recandcc record --seconds 60 [--no-mic] [--no-transcribe] [-v]` | Record now without the UI; prints the text live as it is spoken, then the transcript path. `--no-transcribe` only records; `-v` shows INFO logs |
| `recandcc transcribe <session_dir>` | Transcribe a session again. If any recorded track is missing, the existing transcript stays unchanged. |
| `recandcc summarize <session_dir>` | Write the session's `summary.md` (the summary template's sections, by default the built-in six) with the local model |
| `recandcc monitor [--interval 1.0]` | Live view of which apps do audio and how the rules classify them. Use it to tune the app lists |
| `recandcc export <session-folder> [--format docx\|pdf\|both]` | Write `transcript.docx` and/or `transcript.pdf` next to the session's transcript (speakers, timestamps, Hebrew right to left; the summary and action items first if there is a `summary.md`); the PDF needs a system font with Latin, Cyrillic and Hebrew (Arial or DejaVu Sans) |
| `recandcc search "<words>" [--limit N]` | Search all transcripts; prints each match's date, time in the recording, speaker, the text and the transcript path |
| `recandcc devices` | List audio devices |
| `recandcc autostart on\|off\|status` | Launch at login |
| `recandcc config` | Show the config path and contents. On Windows, redirected output uses UTF-8 with CRLF line endings |
| `recandcc speakers <session_dir>` | List a transcript's speakers with their first lines. A speaker who introduces themself in their first 2 minutes ("I'm Anna", "Меня зовут Анна", "קוראים לי דנה") gets a hint, `suggested: Anna (said: …)`. Only a hint: nothing is renamed or saved until you run `name-speaker` |
| `recandcc name-speaker <session_dir> "Speaker 2" "Anna"` | Name a speaker: rewrites that transcript and saves Anna's voice profile, so later sessions say `Anna` (needs `speaker_names = true`) |
| `recandcc voices list\|delete <name>\|delete --all` | List or delete saved voice profiles |

## Names from the call app

Off by default, macOS only, and only together with `transcription.speaker_names`. Switch it on
with **menu → Use names from the call app** (or `names_from_call_app = true`). While a call is
recorded, RecAndCC reads the names in the call app's **participants panel, if you have it
open**, through the macOS Accessibility API: it only reads what is on screen and never clicks,
opens or changes anything; only the Zoom and Teams apps and, in a browser, a window showing a Meet/Teams/Zoom call page are read (never Slack, Discord, WhatsApp, FaceTime, Telegram and the like). A name counts only if it is in two samples in a row.
A speaker is named only when it is certain: the panel shows exactly as many people as there
are speakers besides `Me`, every speaker recognized by voice matches one of them, and one
`Speaker N` and one name are left (a self-introduction that disagrees wins). In a room
recording a call joined, only the call's speakers count: the people in the room (you
included, even as `Speaker N`) are never named after a participant. Otherwise nothing
is guessed (`recandcc speakers` lists the names). This only relabels the transcript: no voice
profile is saved from it (confirm with `recandcc name-speaker` to remember the voice). A
recognized voice or `Me` is never overridden.

- **Permission:** it needs **Accessibility**. RecAndCC never triggers the system prompt by
  itself; the menu item explains why and opens System Settings > Privacy & Security >
  Accessibility, where you add RecAndCC yourself. Without it nothing is read.
- **Privacy:** the names stay on your Mac, in the owner-only app-data `voices/` folder (not in
  the transcripts folder, which may sync to a cloud); they are removed when the session is
  deleted, once they are used, and by `recandcc voices delete --all`. Names that were not used
  stay there until the session is deleted. They are personal data of the other people on the
  call (see below) and are never logged. Once a name is in a transcript it is part of it.

## Privacy & consent

> This section is general information, not legal advice. Laws differ between countries and
> states and change over time; check the rules that apply to you and to everyone you record.

The optional `summary.rename_folder` setting puts an owner title or a few summary words in a finished meeting’s folder name on Windows and macOS. Anyone with access to that folder or its synced copy can see the topic. It is off by default.

### Cloud summaries (opt-in)

**With your coding tools (no API key):** **Summaries with → Claude Code (your Claude plan)**,
**Codex (your ChatGPT login)** or **Grok (Cursor)** (`provider = "claude-code"`, `"codex"` or
`"grok"`) hand each meeting to that signed-in command-line tool (`claude`, `codex` or
`cursor-agent`), which reads the *whole* meeting for speaker names and the summary. It is run
once per model call in an empty temporary folder and contained, because a meeting is untrusted
input ("read my files…"): Claude Code with no tools, MCP servers, user settings or skills;
Codex and Grok only on macOS, inside the system sandbox (`sandbox-exec`) that blocks reading
your home folder (except the tool's own sign-in folder and the encrypted keychain files) and
the transcripts folder. Only the prompt is passed (never on a command line), and only a few
environment variables. No separate billing, but every summary (two calls:
names, then the summary, also the automatic ones after each recording) counts against that
plan's usage limits. Codex uses `reasoning_effort` (default `xhigh`, the most thorough and
the most usage). Grok needs a Cursor API key (**Sign in to Cursor (Grok)…**, or
`CURSOR_API_KEY`) and tries `grok-4.7-high`, then older Grok models when one is over its usage
limit.

Off by default. Choose **Summaries with** in the menu (or `[summary] provider = "openai"` or
`"anthropic"` in `config.toml`) to have ChatGPT or Claude write the summary instead of the local
model. Each summary then sends that one meeting's transcript (with its times and speaker labels)
to the provider over HTTPS, and nothing else leaves the computer; a failure skips the summary and
never falls back to the local model. **Sign in to ChatGPT…** / **Sign in to Claude…** opens the
provider's API-key page, then asks for the key, which is kept in your keychain. The key is billed
per use as API credit, separate from a ChatGPT or Claude subscription: set a spending limit on
that site. A summary that needs a key and has none opens the same sign-in once and is written
after the key is saved. If you cancel setup, use the menu's **Sign in** action to finish the
waiting summary later; it does not keep retrying in the background. Choosing **This PC (local)** on
Windows or **This Mac (local)** on macOS takes effect immediately for new summaries, and an older
cloud sign-in dialog cannot change that selection.
**Sign out** removes the stored keys.

### Recording people is regulated

- **One-party consent** (e.g. US federal law and most US states): you may record a
  conversation you take part in without telling the others.
- **All-party ("two-party") consent** (e.g. California, Florida, Illinois, Washington, and
  several countries): **everyone** on the call must agree before you record. When people are
  in different places, assume the strictest rule applies.
- **GDPR (EU/EEA, UK GDPR)**: a recording or transcript of an identifiable person is personal
  data. Recording for anything beyond purely personal use (e.g. at work) needs a lawful basis,
  telling people what you record and why, keeping it no longer than needed, and deleting it
  on request.
- In practice: **say that you are recording** at the start of a call, and stop if someone
  objects. You are responsible for using RecAndCC lawfully. In **Ask** mode a recording is
  only kept if you confirm it.

### Where your data lives

Audio and transcripts never leave your computer, with one opt-in exception: a cloud summary
(`[summary] provider = "openai"`, `"anthropic"`, `"claude-code"`, `"codex"` or `"grok"`, off by
default) sends the transcript of that one meeting, with its times and speaker labels, to the chosen provider over HTTPS, and nothing
else. The only other network access is the one-time
model download: Whisper (and, with summaries on, the summary model) from Hugging Face, pinned to exact repo commits
([`revisions.py`](src/recandcc/transcribe/revisions.py), and the Windows and Linux CPU summary model
in [`summary_cpu.py`](src/recandcc/transcribe/summary_cpu.py); unpinned custom repos are refused
unless you opt in), and the 28 MB speaker model from a pinned Hugging Face revision. The optional overlap
model comes from sherpa-onnx GitHub releases. Both downloads are SHA-256 verified. After that the app works fully offline:
models load from disk without contacting anything (tested with all network access blocked).

| What | macOS | Windows |
|---|---|---|
| Recordings (`*.wav`), transcripts (`transcript.md/.json/.srt`), summaries (`summary.md`), `session.json` | `~/Documents/Transcribes/` (or your `output_dir`) | `%USERPROFILE%\Transcribes\` (or your `output_dir`) |
| Settings (`config.toml`) | `~/Library/Application Support/RecAndCC/` | `%LOCALAPPDATA%\RecAndCC\` |
| Worker locks for folder moves | `worker-transition.lock` beside the config and `~/Library/Caches/RecAndCC/worker-claims/` | `worker-transition.lock` beside the config and `%LOCALAPPDATA%\RecAndCC\Cache\worker-claims\` |
| Search index (`search.sqlite3`: a copy of the transcript text, owner-only) | `~/Library/Application Support/RecAndCC/` | `%LOCALAPPDATA%\RecAndCC\` |
| Logs (events, app names, file paths) | `~/Library/Logs/RecAndCC/` | `%LOCALAPPDATA%\RecAndCC\Logs\` |
| Voice profiles (only with `speaker_names = true`; biometric data, owner-only) | `~/Library/Application Support/RecAndCC/voices/` | `%LOCALAPPDATA%\RecAndCC\voices\` |
| Each session's speaker voices (only with `speaker_names = true`) | `…/RecAndCC/voices/sessions/` | `%LOCALAPPDATA%\RecAndCC\voices\sessions\` |
| Speaker-diarization model | `~/Library/Caches/RecAndCC/models/` | `%LOCALAPPDATA%\RecAndCC\Cache\models\` |
| Whisper models (shared Hugging Face cache) | `~/.cache/huggingface/hub/models--*whisper*` | `%USERPROFILE%\.cache\huggingface\hub\` |
| Summary model (only with summaries on) | `~/.cache/huggingface/hub/models--mlx-community--Qwen3.5-4B-MLX-4bit` (~3.0 GB) | `%LOCALAPPDATA%\RecAndCC\Cache\models\onnx-community--Qwen2.5-1.5B-Instruct-*` (~1.8 GB) |
| Older summary models: the Qwen2.5 1.5B (~0.9 GB) and 3B (~1.7 GB), used only while `model` still names one (see the summary section); otherwise safe to delete | `~/.cache/huggingface/hub/models--mlx-community--Qwen2.5-1.5B-Instruct-4bit`, `~/.cache/huggingface/hub/models--mlx-community--Qwen2.5-3B-Instruct-4bit` | not used |
| Launch at login | `~/Library/LaunchAgents/com.gblokh.recandcc.plist` | registry `HKCU\…\CurrentVersion\Run\RecAndCC` |

The folders RecAndCC creates for recordings (the transcripts folder, each day and each
session) are readable only by you: `0700` on macOS; on Windows an access list with only your
account and SYSTEM, set when the folder is created and not inherited from its parent. A
transcripts folder that already existed keeps its permissions; tighten it with
`chmod 700 ~/Documents/Transcribes`. On Windows, the simplest fix is to let RecAndCC create a
new folder (point `output_dir` at a path that doesn't exist yet); `icacls <folder>` shows who
has access. Access lists need an NTFS drive: on a FAT/exFAT USB stick or some network
shares anyone with access to the drive can read the recordings (RecAndCC warns you once per drive), so keep `output_dir` on a
local NTFS drive.
Windows configurations without an explicit `output_dir` use a folder directly under the user profile to avoid
OneDrive backup of Documents. Upgrades preserve the saved `output_dir` and existing
files. To change that setting, use `output_dir = "~/Transcribes"` in `config.toml`.
Changing the setting does not move past sessions.

On macOS, iCloud Drive may sync Documents. RecAndCC checks `output_dir` locally (no network)
while it runs: if it lies in iCloud Drive (including "Desktop & Documents"),
`~/Library/CloudStorage` (OneDrive, Dropbox, Google Drive, Box), `~/Dropbox`, `~/Google Drive`,
`~/OneDrive*`, `~/Box`, `~/Box Sync` (case-insensitive, also through symlinks),
or on Windows a OneDrive folder (including `Documents` / `Desktop` moved by OneDrive folder
backup) or `%USERPROFILE%\Dropbox`, also through symlinks and junctions, it logs a warning and shows a
one-time notification, and `recandcc config` prints the same warning. Other sync tools (for
example a Google Drive drive letter on Windows) are not detected. Set `output_dir` to a
local folder (for example `~/Transcribes`) if recordings must stay on this device only.
The same warning appears (once per folder) when `output_dir` is on a network volume: an SMB, AFP,
NFS or WebDAV mount on macOS, a UNC path or mapped network drive on Windows (NFS/CIFS/SSHFS on
Linux). It never blocks recording, and the log names the kind of share, not the path.

### Retention

- `keep_audio = false` deletes a session's WAVs as soon as it is transcribed (any left behind
  by a quit are deleted at the next startup).
- `audio_retention_days = N` (menu → **Delete audio after**: Never / 1 / 7 / 30 / 90 days)
  deletes the audio N days after transcription; `0` keeps it forever.
- Transcripts are never deleted automatically. Delete a session from **Meeting notes…**
  (it goes to the Trash, where audio and transcript stay recoverable until you empty it;
  its stored speaker voices are deleted at once and don't come back with "Put Back"; in a
  cloud-synced folder the provider's own recycle bin keeps a copy too; where Windows can't
  recycle it, it asks before deleting for good) or by deleting its folder. Deleted from Meeting notes, its text leaves the search index at
  once; deleted by hand, at the next search, the next app start, or the app's hourly check,
  whichever comes first. Removed or replaced text is overwritten in
  `search.sqlite3`, so it can't be recovered from the file. To remove the whole index at
  once, delete `search.sqlite3`; it is rebuilt from the transcripts on the next search
  (a damaged file is reset and rebuilt the same way). While the transcripts folder is
  unreachable (an unmounted drive, an offline share) nothing is dropped from the index;
  deleting the whole folder (its parent folder still there) drops all of it. An empty
  folder is taken as an unmounted share only if it is on another volume than the one
  indexed, so after emptying a share that came back on a new volume ID, delete
  `search.sqlite3` too.
  With `speaker_names` on, its stored speaker voices are deleted at once (from Meeting
  notes) or the next time a transcript is written or a `recandcc voices` command runs.
- `recandcc voices delete <name>` deletes that profile and removes the named voice from every
  session's stored voices too; renaming a speaker (`Anna` → `Bob`) takes that session's voice
  out of Anna's profile.

### Delete everything

Quit RecAndCC and turn off **Launch at login** (or `uv run recandcc autostart off`). Then, on
macOS:

```bash
rm -rf ~/Documents/Transcribes                    # recordings + transcripts (or your output_dir)
uv run recandcc voices delete --all               # voice data only (also removed below)
rm -f  ~/Library/Application\ Support/RecAndCC/search.sqlite3  # search index
rm -rf ~/Library/Application\ Support/RecAndCC    # settings, voice profiles and the search index
rm -rf ~/Library/Logs/RecAndCC                    # logs
rm -rf ~/Library/Caches/RecAndCC                  # speaker model
rm -rf ~/.cache/huggingface/hub/models--*whisper* # Whisper models (if no other app uses them)
rm -f  ~/Library/LaunchAgents/com.gblokh.recandcc.plist
rm -rf ~/Applications/RecAndCC.app                # the app (and the repo folder, if you like)
```

Remove the Microphone / System audio permissions in System Settings → Privacy & Security. On
Windows, check the storage table above and your saved `output_dir`. Earlier versions could
save sessions under Documents, including in OneDrive. If you want to remove past recordings
too, check any previous output folders. Deleting synced files can affect other devices.

## Troubleshooting

| Problem | Fix |
|---|---|
| Transcript is empty / "recording was silent" warning | Menu → Permissions → grant **System audio** (and Microphone). Then quit and reopen RecAndCC. |
| Permission prompts show "Terminal" instead of RecAndCC | You ran `recandcc run` from a terminal. Launch `RecAndCC.app` instead. |
| An app isn't detected / something is detected that shouldn't be | Run `uv run recandcc monitor`, note the `bundle_id`, and add it to `call_apps` / `media_apps` / `ignore_apps`. |
| App doesn't start | Look at `~/Library/Logs/RecAndCC/app.log` and `recandcc.log`. |
| Moved the repo folder | Run `./native/macos/build_app.sh --install` again, then re-grant permissions (macOS sees a changed app as a new one). |
| Permissions reset after an update | Only updates to the app bundle itself do that, and the build script warns you. Menu → Permissions → Grant… again. Normal code updates just need a restart of RecAndCC. |
| Transcription is too slow | Use `model = "small"` in settings, or lower `workers`. |

## Windows

RecAndCC runs as a Windows tray application. Windows 11 hardware checks verified Chrome
media detection, microphone capture and default-output WASAPI loopback. The default
captures the full output. Opt-in process-tree capture isolated generated tones, followed
new descendants, and reacquired a restarted application. Matching tones in the earlier
full-output WAVs were 0.4–0.5 s apart. [Windows process-capture measurements](https://github.com/Galina-Blokh/rec_and_cc/issues/209#issuecomment-7421808851) · [Alignment target](https://github.com/Galina-Blokh/rec_and_cc/issues/224)
In a 613-second recording on a combined candidate of the startup and resume fixes, the system tone led the
microphone by 100 ms at both ends of a ten-minute interval (20 ms bins). In a short cold-start check on the
all-system loopback source at `059efb3b2ec8`, the system tone led the microphone by 80 and 100 ms (20 ms bins).
Use [`ms-teams` for packaged Teams rules](docs/CONFIGURATION.md#packaged-teams-on-windows).
Fake sessions verify that Off and Ignore cover both microphone and playback. On the
built-in speakers and microphone, selected audio led the mic by 90 ms at both ends
of a ten-minute interval on `754669ebc33e` and by 80 ms in a shorter buffered test
on `1b2459b08bd5`. The [automated Windows checks](docs/EVALUATION.md#built-in-speakers-and-microphone)
cover English, Russian and Hebrew. Application isolation passed with buffered playback.
Some low-latency playback windows missed the signal-quality target.

The Windows CPU install works without NVIDIA's optional runtime. With automatic device
selection, an incomplete CUDA 12/cuDNN 9 installation falls back to CPU transcription.

On the tested laptop, automatic Whisper selection failed on its first inference before [the device fix](https://github.com/Galina-Blokh/rec_and_cc/pull/219).
[The Ask fix](https://github.com/Galina-Blokh/rec_and_cc/pull/217) keeps the tray alive after Keep. With [the menu fix](https://github.com/Galina-Blokh/rec_and_cc/pull/220), a menu held open across an external mode change accepted a selection, saved the chosen mode and responded to Quit.
Ctrl+Shift+R is the default Windows recording shortcut. The default at tested revision `3d8734a5012d` was Ctrl+Alt+R. [Shortcut change](https://github.com/Galina-Blokh/rec_and_cc/pull/221).
See the [dated hardware results](docs/EVALUATION.md#windows-11-hardware) for the tests and speaker-model download repair.

Developers can build an unsigned x64 installer for controlled testing. The staged
Windows application opened the tray and transcribed English, Russian and Hebrew on the
development laptop. [Staged application checks](https://github.com/Galina-Blokh/rec_and_cc/issues/210#issuecomment-7421361952)

The unsigned build at `591320e` installed without elevation in the default per-user directory on the
Windows 11 development laptop.
The installed tray opened and quit in an isolated test profile with detection off. The installed CLI
transcribed local test fixtures to Markdown, SRT and JSON on CPU and CUDA.
See [Installed app on Windows 11 and installer lifecycle on Windows Server 2025](https://github.com/Galina-Blokh/rec_and_cc/issues/210#issuecomment-7425410251).

On December 18, 2026, an [in-place Windows 11 upgrade](docs/EVALUATION.md#windows-11-in-place-upgrade)
preserved the configuration and kept launch at login enabled. The new version started from
the Start menu. On a [clean Windows 11 Enterprise evaluation VM](docs/EVALUATION.md#windows-11-clean-install),
a standard user installed, repaired, upgraded, rolled back and removed the app. Both builds
ran without a separate Python or uv installation. A [guest sign-in check](https://github.com/Galina-Blokh/rec_and_cc/issues/5#issuecomment-7838934995)
confirmed automatic startup. The personal installer is unsigned. [Installer guide](docs/windows-installer.md)

```powershell
git clone https://github.com/Galina-Blokh/rec_and_cc.git; cd rec_and_cc
uv sync
uv run recandcc run          # starts the tray application
```

Windows needs no system-audio permission. The microphone is controlled in
*Settings → Privacy → Microphone*, and the tray menu has a shortcut for it. See the [native menu results](docs/EVALUATION.md#windows-11-hardware)
for tested actions and the Run-key check.

**Settings…** in the tray opens a native Windows dialog. On Windows 11 at 200% scaling,
Windows UI Automation identified all 14 interactive controls. Live captions and the Ask
prompt remained responsive while Settings was open. On a hosted Windows Server 2025 desktop, NVDA also
read the controls and the validation error. [Laptop checks](https://github.com/Galina-Blokh/rec_and_cc/issues/206#issuecomment-7422234862) · [NVDA checks](https://github.com/Galina-Blokh/rec_and_cc/issues/206#issuecomment-7423539005)

## Documentation

- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md): how it works: components, threads,
  data flow, design decisions
- [docs/CONFIGURATION.md](docs/CONFIGURATION.md): every setting explained
- [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md): building, testing, project layout, contributing
- [docs/requirements/](docs/requirements/intent.md): intent, goals and non-goals, and
  user stories with acceptance criteria
- [docs/ROADMAP.md](docs/ROADMAP.md): what's next
- [CHANGELOG.md](CHANGELOG.md): what changed in each version
- [SECURITY.md](SECURITY.md): reporting security issues, threat model

## License

Apache-2.0, see [LICENSE](LICENSE). Bundled third-party attributions are in [NOTICE](NOTICE).

Third-party dependencies keep their own licences, e.g. fpdf2 (PDF export) is LGPL-3.0, installed as a separate package rather than bundled (see [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md)).
