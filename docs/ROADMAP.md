# Roadmap

## Done: v0.1 (MVP)
- [x] Menu-bar app with Off / Ask / Auto modes, per-app rules, manual start/stop
- [x] macOS system-audio capture via Core Audio process taps + mic capture, as separate tracks
- [x] Audio-activity detection per app (Core Audio process objects / Windows audio sessions)
- [x] Local parallel transcription (faster-whisper large-v3-turbo), en/ru auto-detected per speech region
- [x] Speaker labels `Me` / `Others` with echo removal
- [x] Offline speaker diarization of "Others" → `Speaker 1/2/…` in the final transcript
      (3D-Speaker CAM++ via sherpa-onnx, ~8.5 s per hour of audio)
- [x] Markdown / SRT / JSON transcripts in `~/Transcribes` on Windows and `~/Documents/Transcribes` on macOS
- [x] RecAndCC.app with in-app permission requests and first-run setup
- [x] Launch at login; Windows backends ([hardware results](EVALUATION.md#windows-11-hardware))
- [x] Live transcription while recording + floating live captions window (~1 s behind speech on the GPU)
- [x] MLX Whisper on the Apple-silicon GPU: live captions ~1.2 s behind speech, 1-hour meeting in ~2.5 min
- [x] Audio retention: delete audio N days after transcription (menu + config)
- [x] Global start/stop shortcut ⌃⌥R (`hotkey`), for in-person meetings; no extra permissions
- [x] Ask mode records immediately and asks whether to keep it; calls during media recordings add the mic

## Future work

Each item is tracked as a GitHub issue (label `future work`) with a design proposal and
acceptance criteria.

- [ ] **Delete rejected recordings immediately** ([#299](https://github.com/Galina-Blokh/rec_and_cc/issues/299), US-03).
      When you click **Discard**, remove files already written as soon as the recorder
      releases them. If another process locks a file, retry while RecAndCC is running
      so cleanup can finish without a restart. Use synthetic sessions to verify that
      late writes cannot recreate deleted files and retries leave newer recordings intact.
- [ ] **Speaker names & many speakers** ([#1](https://github.com/Galina-Blokh/rec_and_cc/issues/1)): Shipped: naming
      `Speaker N` and recognising the voice later (local voice profiles, "Name speakers" and
      "Forget voices" in the macOS menu, #62, #76, #81), names from Zoom/Teams participant lists
      (#80), overlap-aware segmentation (`diarize_overlap`, #96), adaptive speaker counting
      (`min_speakers` / `max_speakers`, #89), splitting a segment at a mid-segment speaker
      change (#97), MLX word timestamps (#116). Left: live speaker labels (PR #88), per-track
      labels, an audio sample in "Name speakers", and measuring DER on real meetings.
- [ ] **Semantic search at scale**: shipped in #87 as opt-in; a query scores the stored vectors
      in chunks of 2,048 rows (`SCAN_CHUNK`). Left: an approximate index only if archives grow
      far past what a linear scan handles quickly (memory use: see `[search]` in
      CONFIGURATION.md).
- [x] **Semantic search cache**: every query re-read all stored vectors from SQLite (about 150 MB at 100k
      segments); now repeated queries reuse an in-process, token-invalidated vector cache
      (capped at 100k segments, ~190 MB; larger archives stream as before).
- [x] **Room listening** ([#2](https://github.com/Galina-Blokh/rec_and_cc/issues/2)): auto-record conversations near the laptop, also with
      the screen locked: always-on mic VAD, pre-roll buffer, mic-track diarization; opt-in
      (the orange mic indicator stays on). Shipped in #64 (opt-in, off by default); locked-screen
      behaviour, idle CPU and battery still to verify on hardware.
- [ ] **Architecture review** ([#3](https://github.com/Galina-Blokh/rec_and_cc/issues/3)): languages and packaging: self-contained,
      Developer-ID-signed app now; benchmark whisper.cpp / WhisperKit vs MLX; possible Rust +
      Tauri or native-UI rewrite. Review and staged plan: [ADR 0011](adr/0011-stack-and-packaging-after-v0-1.md)
      (keep the Python core, package it properly, switch engines only past a benchmark gate).
- [ ] **Summaries, action items, search, export** ([#4](https://github.com/Galina-Blokh/rec_and_cc/issues/4)): local LLM (e.g. Qwen via
      MLX / llama.cpp), SQLite FTS search, DOCX/PDF export. Done: search, summaries (Apple
      silicon; Windows/Linux on the CPU through ONNX Runtime), the meeting notes view and
      DOCX/PDF export (#75; CLI, macOS menu and Windows tray).
- [x] **Windows 11 on the built-in laptop audio route** ([#5](https://github.com/Galina-Blokh/rec_and_cc/issues/5)).
  [Automated results on 18 December 2026](EVALUATION.md#built-in-speakers-and-microphone)
  - **Two-track timing.** The baseline missed the [alignment target](https://github.com/Galina-Blokh/rec_and_cc/issues/224).
    With the startup and resume fixes together, the system tone led the mic by 100 ms at two markers ten
    minutes apart (20 ms bins). A short check on the all-system loopback source at `059efb3b2ec8`
    measured leads of 80 and 100 ms. [Windows 11 measurements](EVALUATION.md#windows-11-hardware)
  - **Capture scope.** By default, Others records all apps playing on the default output device.
    On Windows 11 build 22000 or later, `detection.system_audio_scope = "app"` requests the triggering
    app's process tree. If startup cannot confirm it, the tray reports full-output capture or missing
    system audio. If the confirmed app exits, its track stays silent until a unique active replacement
    is verified. [Configuration and call transitions](CONFIGURATION.md#windows-application-audio)
  - **Per-app checks.** On build 26200, isolated Chrome and Edge profiles recorded in Auto and after a
    scripted Ask response. The first Edge launch timed out and the rerun passed. Synthetic tones verified
    unrelated-process exclusion and capture of descendants. With the mic off and a silent substitute for
    full output, direct recorder tests widened a media session for an independent call app and narrowed
    a room session to the call app.
    [Browser and isolation checks](https://github.com/Galina-Blokh/rec_and_cc/issues/209#issuecomment-7424094040) ·
    [Recorder transitions](https://github.com/Galina-Blokh/rec_and_cc/issues/209#issuecomment-7423431379)
  - **Settings.** Windows 11 UI Automation identified all 14 controls at 200% scaling. On a hosted
    Windows Server 2025 desktop, NVDA 2026.1 read the controls and validation error during keyboard tests.
    This automated run used one display configuration and did not assess screen-reader usability.
    [Laptop and NVDA results](https://github.com/Galina-Blokh/rec_and_cc/issues/206#issuecomment-7423539005)
  - **Packaging.** Developers can build an [unsigned per-user x64 installer](https://github.com/Galina-Blokh/rec_and_cc/pull/260)
    and generate an [inventory of binaries and notices](https://github.com/Galina-Blokh/rec_and_cc/pull/258).
    - **Clean Windows 11 client.** A standard user in an [Enterprise evaluation VM](EVALUATION.md#windows-11-clean-install)
      passed all 50 installer checks, including repair, upgrade, rollback and uninstall.
      The test checked the native tray message window with detection off.
    - **Windows 11 test installation.** Install, same-version repair, reinstall and uninstall worked
      with a [separate test app ID](https://github.com/Galina-Blokh/rec_and_cc/issues/210#issuecomment-7422652206).
    - **Windows Server 2025 CI.** A fresh standard user upgraded from `591320e` to the #267 test merge
      (`d325fbd`) and rolled back. The installed CLI and native tray ran on both revisions.
      [Hosted job](https://github.com/Galina-Blokh/rec_and_cc/actions/runs/47430436280/job/145381975643) ·
      [Installed app on Windows 11 and installer lifecycle on Windows Server 2025](https://github.com/Galina-Blokh/rec_and_cc/issues/210#issuecomment-7425410251)
    - **Windows 11 development laptop.** The [in-place upgrade](EVALUATION.md#windows-11-in-place-upgrade)
      from `2b8e673` to `1b0c729` preserved settings. The Start menu launched the new version.
      This run did not exercise rollback.
  - **Personal installation.** The installer is unsigned. The [public signing proposal](https://github.com/Galina-Blokh/rec_and_cc/issues/207)
    closed without a publisher certificate. Windows can display a warning.
  - **Built-in audio.** Local playback and microphone checks covered English, Russian and Hebrew.
    Both process streams met the signal target in all 32 buffered windows on one output.
    The [low-latency and virtual device results](EVALUATION.md#built-in-speakers-and-microphone)
    limit what this establishes for other playback configurations. Packaged Teams attribution used simulations.
    [Per-app results](https://github.com/Galina-Blokh/rec_and_cc/issues/209)
- [ ] **Hebrew transcripts and captions** ([#6](https://github.com/Galina-Blokh/rec_and_cc/issues/6)).
      Language detection supports English, Russian and Hebrew. Optional `language_models` routing uses
      a pinned ivrit.ai Whisper (#85). Windows wraps Hebrew captions before bidirectional layout.
      [Caption checks](windows-caption-check.md) cover speaker placement and wrapping.
      One microphone clip had four word edits in eleven words. The optional model was outside this test.
- [x] **Sensitivity slider** ([#7](https://github.com/Galina-Blokh/rec_and_cc/issues/7)): balance outside (room/mic) vs inside (system
      audio) and trigger recording on whichever side passes its threshold; live level meters.
      Shipped in #102 as menu presets plus `outside_sensitivity` / `inside_sensitivity`; no
      live level meters.
- [x] Per-app (instead of global) system-audio tap on macOS, so only the call app is recorded
      (opt-in: `system_audio_scope = "app"`, [ADR 0012](adr/0012-per-app-system-audio-tap.md)).
