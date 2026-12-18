# Evaluation

The slow tests check transcription with macOS `say` voices, which are clean and
easy to recognise, so passing them overstates accuracy. `scripts/eval.py` measures the real
pipeline on a small set of real, consented speech, so that model, VAD and diarization changes
(#1, #6, #7) can be compared with numbers.

## Metrics

| Metric | What it measures |
|---|---|
| **WER** per language | word edits / reference words, after lowercasing, removing punctuation and mapping ё → е. A hypothesis segment spanning several utterances has its words split between them by overlap; one overlapping none counts toward the nearest. |
| **Language-ID accuracy** | share of reference utterances whose overlapping speech was mostly (by overlap time) tagged with the right language |
| **DER** | missed + false-alarm + wrong-speaker time / reference speech time; 10 ms frames, no collar, best one-to-one speaker mapping (exact up to 12 speakers on the smaller side, greedy above) |
| **RTF** | total transcription time / total audio duration (batch pipeline) |
| **Diarization time** | seconds per clip |
| **Wall time, peak memory** | seconds for the whole run (model loading included) and the process's peak resident memory (`getrusage` on macOS/Linux, `psutil` on Windows; n/a if neither works). On the MLX path, MLX's own peak GPU allocation is reported too, since Metal buffers may not show in the RSS |
| **Live latency** (`--live`) | per live caption: seconds from the nominal capture time of the 100 ms block holding the segment's end (the moment that audio ended) to the moment the caption was emitted; p50, p90 (linear interpolation) and max per clip and over all captions |

## The eval set

The set never goes into git. The reference text in `manifest.json` is as private as the audio.
Keep the folder outside the repo (for example `~/RecAndCC-eval`). If a copy has to live in
the clone, name its folder `eval` or `RecAndCC-eval`: folders with those names are ignored at
any depth, like `*.wav` and `eval-results.json`. Under any other name, git would pick up the
manifest text.
Audio paths in the manifest must stay inside the set's folder. Back the set up privately, for
example on an encrypted disk.

```
~/RecAndCC-eval/
  manifest.json
  call-en-ru-01.wav        any rate / channels; resampled to 16 kHz mono
  ...
```

```json
{
  "clips": [
    {
      "id": "call-en-ru-01",
      "audio": "call-en-ru-01.wav",
      "track": "others",
      "utterances": [
        {"start": 0.4, "end": 3.1, "speaker": "A", "language": "en", "text": "..."},
        {"start": 3.5, "end": 6.0, "speaker": "B", "language": "ru", "text": "..."}
      ]
    }
  ]
}
```

- `track` is `others` (system audio; diarized and scored for DER) or `me` (microphone; no DER).
- `speaker` names are any strings; only their grouping matters.
- Times are seconds from the start of the clip, within the audio. Overlapping utterances are
  allowed. Without word timestamps, though, a segment over simultaneous speech is split between
  the utterances in start-time order, so WER on crosstalk is approximate. DER handles overlap
  exactly.

Aim for 10–20 minutes overall: en and ru, code-switching within a call, a few accents, 2–6
speakers, and speaker-phone echo. Hebrew goes in later (#6).

**Synthetic interim set.** Until the consented set exists, `scripts/make_synthetic_evalset.py`
(macOS only) renders 7 clips (~2.7 min) of fixed, neutral sentences with `say` voices: en, ru
and he alone, en+ru, en+he and ru+he code-switching, and a 3-speaker English dialogue. It
writes the WAVs and `manifest.json` to the system temp folder (never into a git checkout,
~/Documents or a non-empty folder that holds no earlier set). The baseline below was measured
with the voices Samantha, Reed (English (US)) and Flo (English (US)) for en, Milena for ru and
Carmit for he. Some macOS versions need Milena or Carmit downloaded first (System Settings >
Accessibility > Spoken Content > System voice > Manage Voices); a clip whose voice is missing
is skipped with a message, so a set without it is not comparable with the baseline. Clips with
one voice are `me` tracks (no DER); clips with two or three voices, including the
code-switching ones, are `others` tracks and scored for DER. Studio TTS is far cleaner than a call, so these
scores overstate real-world accuracy; use them to catch regressions, not to choose models.

**Consent.** Only record people who agreed to the recording being used to test this app.
Note who agreed and when, next to the set (not in the repo). Don't use clips from real calls
without everyone's consent.

## Running

```bash
uv run python scripts/eval.py ~/RecAndCC-eval                       # config's model
uv run python scripts/eval.py ~/RecAndCC-eval --model small --json small.json
uv run python scripts/eval.py ~/RecAndCC-eval --no-diarize          # skip DER
uv run python scripts/eval.py ~/RecAndCC-eval --diarize-overlap     # DER with the segmentation model
uv run python scripts/eval.py ~/RecAndCC-eval --live                # + live caption latency
uv run python scripts/eval.py ~/RecAndCC-eval --backend mlx         # force MLX on the GPU
uv run python scripts/eval.py ~/RecAndCC-eval --backend cpu         # force faster-whisper, CPU
uv run python scripts/eval.py ~/RecAndCC-eval --languages en,ru,he  # detect among these
uv run python scripts/eval.py ~/RecAndCC-eval --hypotheses ~/RecAndCC-eval/whisper-cpp
```

`--backend` and `--languages` change the transcription settings in memory for that run only;
the config on disk is never written. The languages used are stored as `languages`; an unknown
or empty `--languages` is an error. `mlx` fails at once if MLX is not available (not Apple
silicon, or mlx-whisper not installed). `auto` (the default) uses the config's `backend` and `device`.
The chosen backend is printed and stored in `eval-results.json` as `backend`, with
`wall_s`, `peak_memory_mb` and, on MLX, `gpu_peak_memory_mb`. Run one backend per process,
so that the peak memory belongs to that backend alone. Peak memory is this process's high-water
mark, so it includes the diarizer (add `--no-diarize` to leave it out). Wall time includes
model loading and, with `--live`, the live replay, so compare backends' wall times without
`--live`.

With `--live`, each clip is also replayed through the live transcriber (`LiveTranscriber`,
the same one that drives captions in the app) after the batch run, on the same models. The
audio is fed in 100 ms blocks. Latency counts from each block's nominal capture time, so a
step that runs late is counted, not hidden. While a region is being transcribed, the replay
runs in real time, so the model's speed counts in full. While nothing is in flight, idle time
is skipped, so a clip usually takes much less than its own length. The models and the VAD are
loaded before the replay starts, as in the running app. A region still open when the clip ends
is cut and emitted without waiting for the trailing silence, like captions when a recording
stops. End clips with a second or two of silence, or that last caption looks faster than the
rest. A clip whose replay fails is counted in `clips_without_live` and left out of the latency.

Each clip is copied to a temporary session folder and run through the session pipeline
(`Transcriber.transcribe_session`), and the diarizer runs on the same copy. The copies go in
a new owner-only `rcc-eval-*` folder in the system temp directory, created for that run alone and
deleted when it ends. A run killed with SIGKILL can leave that folder behind; delete it by hand. The script prints scores only, never transcript text. It writes the full
results, including the counts for each clip, to `eval-results.json`. Like the app, it runs
offline once the models are downloaded.

## Scoring other engines (`--hypotheses`)

To compare engines that don't run inside RecAndCC (whisper.cpp, WhisperKit, …), run them by
hand on the same clips (same model size, beam 5, language restricted to en/ru) and put one
file per clip in a folder, named after the clip's `id`. That folder holds transcript text,
so keep it inside the eval set's folder (or another git-ignored eval path), never in the repo.
`eval.py --hypotheses DIR` then scores those files with the same code as a pipeline run;
it loads no models and can't be combined with `--model`, `--backend` or `--live`.

`<clip-id>.json`, segments in seconds from the start of the clip:

```json
{
  "elapsed_s": 41.2,
  "segments": [
    {"start": 0.4, "end": 3.1, "text": "...", "language": "en", "speaker": "0"},
    {"start": 3.5, "end": 6.0, "text": "...", "language": "ru", "speaker": "1"}
  ]
}
```

- A bare list of segments works too. `start`, `end` and `text` are required; segments must
  end within the audio (0.5 s of slack). A UTF-8 BOM is accepted.
- `language` (optional): language-ID accuracy is scored only if every segment has one; it
  is the engine's own language ID, not RecAndCC's (`language_id` in the results says so).
- `speaker` (optional, string or number): DER is scored only on `others` clips where every
  segment has one, and not with `--no-diarize`.
- `elapsed_s` (optional): the engine's wall time for the clip, used for RTF. Clips without
  it are left out of RTF, with a warning.

`<clip-id>.txt`: plain text, no times. Scored for WER only, over the whole clip: listed
under the clip's language, or `mixed` for a code-switched clip. Language ID and DER are n/a.
If both files exist, the `.json` is used.

The report's `wall_s` and `peak_memory_mb` are n/a here: this script's own time and memory
say nothing about the engine. Measure the engine's run yourself, e.g. with `/usr/bin/time -l`
(macOS: "maximum resident set size"), and put those numbers in the table below. Error
messages name the clip and segment, never a value from the file.

## Backend comparison

One machine, same set, models cached, network blocked, on AC power (ADR 0011, follow-up 1;
the switching gate is in [ADR 0011](adr/0011-stack-and-packaging-after-v0-1.md)). Scores only.

**The filled rows (†) are synthetic TTS (macOS say), not the consented set: interim,
overstates real-world accuracy.** 2026-10-27, `large-v3-turbo`, languages en,ru,he, Apple M5
Max (36 GB, macOS 26.7.1, AC power), models cached, `HF_HUB_OFFLINE=1`, diarizer on. Wall
and peak memory come from the runs without `--live`; the MLX run went first, with a cold
model load. Peak MB is the process RSS; MLX's own GPU peak was 2449 MB. Live p90 is from a
separate `--live` MLX run; live was not run on the CPU backend.

| Engine | How | WER en | WER ru | WER he | LID | RTF | Live p90 | Wall s | Peak MB |
|---|---|---|---|---|---|---|---|---|---|
| MLX (GPU) † | `--backend mlx` | 0.000 | 0.025 | 0.030 | 1.00 | 0.040 | 1.24 s | 24.3 | 2747 |
| faster-whisper (CPU) † | `--backend cpu` | 0.000 | 0.025 | 0.030 | 1.00 | 0.263 | not run | 43.4 | 5468 |
| whisper.cpp (Metal) | `--hypotheses` | | | | | | n/a | | |
| WhisperKit | `--hypotheses` | | | | | | n/a | | |

## Baseline

Re-run after changing the model, VAD or diarization settings, and add a row here (results only,
never audio or text):

| Date | Model | Set | WER en | WER ru | WER he | LID | DER | RTF | Live p50 / p90 |
|---|---|---|---|---|---|---|---|---|---|
| 2026-10-27 | large-v3-turbo, MLX, M5 Max | **synthetic TTS (macOS say), not the consented set: interim, overstates real-world accuracy** (7 clips, 331 words) | 0.000 | 0.025 | 0.030 | 1.00 | 0.240 | 0.040 | 1.12 / 1.24 s |
| (consented set: none yet) | | | | | | | | | |

On the synthetic set, all DER is false alarm (~2.2–2.7 s per clip, the pauses between
sentences counted as speech) except on ru+he: Milena and Carmit, two female voices, merge
into one speaker (DER 0.64 there; 0.13 on the other three `others` clips). Diarization takes
~0.08 s per clip. Both backends give the same WER and language ID on this set.

### Language-ID tuning for he/en/ru (#6)

Interim, **synthetic TTS (macOS say), not the consented set**: per-region language ID by the
small `base` model among `en,ru,he`, on the 7-clip set (40 speech regions, 2.0-4.6 s).
Whole regions: 40/40 correct, lowest confidence 0.96 (Hebrew 0.97-1.00; no he-vs-en/ru
confusion). Truncation runs (one-off, local, not committed): each utterance's audio was cut
to its first 1.0 s, 0.6 s or 1.5 s, and each crop was classified by the `base` model over
`en,ru,he` (the same detection call as the slow test). Results: 1.0 s: 40/40, 4 below the
0.75 re-check threshold (all correct); 0.6 s: 36/40 (the 4 errors are Hebrew, 2 of them below
0.75 and so re-checked by the main model); 1.5 s: 39/40 (one Hebrew, at 0.68, re-checked).
These crops are not regenerated by the suite; the reproducible check is the whole-region
test below, which prints its accuracy, lowest confidence and any errors.
Caveats: at 0.6 s two of the Hebrew errors score at least 0.75, so neither the main-model
re-check nor the smoothing catches them (about 5% of very short regions would be mislabelled);
and 1.5 s (39/40) scoring below 1.0 s (40/40) shows that 40 regions is too few to separate
these crop lengths, so treat the crop numbers as noisy. The engine's main-model re-check is
not exercised here (the test measures the language-ID model alone).
Conclusion: `MIN_LANGUAGE_CONFIDENCE = 0.75` and the short-region smoothing (< 2 s, gap <=
2 s) stay as they are; no code change, and en/ru behaviour is untouched. Checked by
`tests/test_language_id_he.py` (slow, whole clips, >= 95% on the mixed set; it loads only the
pinned `base` model and never downloads). Re-measure on real Hebrew speech once the consented
set has it; until then the #6 accuracy criterion stays open.

To regenerate: `uv run python scripts/make_synthetic_evalset.py "$TMPDIR/rcc-synth"`, then
`uv run python scripts/eval.py "$TMPDIR/rcc-synth" --languages en,ru,he --backend mlx --json
"$TMPDIR/mlx.json"` (and `--backend cpu`, and `--backend mlx --live`).

## Summary timing (synthetic 1-hour transcript)

Acceptance check of issue #4: "a 1-hour meeting summary in 1-2 minutes". Input: the transcript
from `scripts/make_synthetic_meeting_transcript.py` at its default seed 0 (232 segments, 8551
words, four speakers, English; fixed templates, not real data). The default `[summary]` config
(`mlx-community/Qwen2.5-3B-Instruct-4bit`, 4-bit MLX, `max_tokens = 400`) ran through
`summarize_session` -> `summarize` (the `recandcc summarize` path; timed by calling `summarize`
with `MlxGenerator` directly) with `HF_HUB_OFFLINE=1` and the model from the local cache. Only
timings are recorded here, never text.

| Date | Machine | Model | Load (1st in process) | Load (reload) | Generation | Total |
|---|---|---|---|---|---|---|
| 2026-10-27 | Mac17,6 (Apple M5 Max, 36 GB), macOS 26.7.1 | Qwen2.5-3B-Instruct-4bit | 1.70 / 1.93 / 1.64 s | 0.75 / 0.59 / 0.52 s | 30.1 / 26.2 / 27.2 s | ~28-32 s |

Three runs, each in a fresh process. Map-reduce made 10 model calls (8 chunk notes, one
summary, one action list): 14,866 prompt tokens prefilled and 2,947 tokens generated. That is
about 100 generated tokens/s counting the prefill time in the denominator (2,947 tokens in
~28 s); generation-only throughput is higher. The result had a 606-character summary and 8
action items.

Verdict: **meets the 1-2 minute target on an M5 Max** at roughly 30 s, about 4x inside the 2
minute limit; slower Macs are untested. Generation (prefill plus decoding) dominates; loading is
under 2 s. The load times have the model files in the OS page cache; a cold-disk load was not
measured (needs `sudo purge`). Timings are without a recording running: the summary thread
waits while recording, and shares the GPU lock with Whisper.

Cross-check: an independent run by another session on the same machine class (M5 Max,
Qwen2.5-3B-Instruct-4bit, 8 chunks, about 9,000 en/ru words) took 30.7 s, in line with the
numbers above. That run is `tests/test_summary_timing.py` (`uv run pytest -m slow -k
summary_timing -s`, offline, fails above 120 s, the upper end of the target). Real meetings have more varied text and longer answers; re-measure on the consented set when it exists (#4).

To regenerate: `uv run python scripts/make_synthetic_meeting_transcript.py "$TMPDIR/rcc-meeting"`,
then time `summarize` on that folder.

## Interim synthetic speaker baseline

For issue #1 ("6-speaker test meeting: DER measurably better than v0.1; no regression on 2–3
speakers").
**Synthetic TTS (macOS `say`), not the consented set: interim, overstates real-world accuracy.**
Real calls have room noise, codecs, crosstalk and voices that differ far less than six distinct
TTS voices do, so treat the numbers as a regression check, not as the acceptance result.

DER here is scored with 10 ms frames and no collar.

Set: `scripts/make_synthetic_evalset.py --meetings` (en only; voices Samantha, Reed, Daniel,
Karen, Moira, Rishi). Three `others` clips of turn-taking meetings with turns of 1 to ~15
words, varied pauses (0.15-1.0 s) and quick replies: 2 speakers (71 s, 24 turns), 3 speakers
(83 s, 26 turns), 6 speakers (224 s, 77 turns). No overlapping speech. 2026-10-27, Apple M5 Max,
macOS 26.7.1, offline (`HF_HUB_OFFLINE=1`), diarizer models `3dspeaker_speech_campplus_sv_zh_en_16k`
(embedding) and, where noted, `pyannote-segmentation-3.0` (ONNX), both from the local cache.
Transcription (large-v3-turbo, MLX, `--languages en`) gives WER 0.003 on the 997 words.

| Diarizer | Clip | Speakers (found / true) | DER | Missed s | False alarm s | Confusion s |
|---|---|---|---|---|---|---|
| v0.1.0 | 2 speakers | 3 / 2 | 0.257 | 0.0 | 7.6 | 7.4 |
| v0.1.0 | 3 speakers | 3 / 3 | 0.210 | 0.0 | 8.6 | 5.9 |
| v0.1.0 | 6 speakers | 6 / 6 | 0.357 | 0.0 | 25.3 | 41.4 |
| 281bd90, `diarize_overlap` off | 2 speakers | 2 / 2 | 0.231 | 0.0 | 7.6 | 5.9 |
| 281bd90, `diarize_overlap` off | 3 speakers | 3 / 3 | 0.210 | 0.0 | 8.6 | 5.9 |
| 281bd90, `diarize_overlap` off | 6 speakers | 6 / 6 | 0.357 | 0.0 | 25.3 | 41.4 |
| 281bd90, `diarize_overlap` on | 2 speakers | 2 / 2 | 0.130 | 0.0 | 7.6 | 0.0 |
| 281bd90, `diarize_overlap` on | 3 speakers | 3 / 3 | 0.169 | 0.0 | 8.6 | 3.1 |
| 281bd90, `diarize_overlap` on | 6 speakers | 5 / 6 | 0.309 | 0.0 | 25.3 | 32.3 |

These numbers are not comparable with the 7-clip baseline above (DER 0.240): the clip set
differs (long meetings with 2, 3 and 6 distinct voices, shorter pauses).

Reading it:

- Missed speech is 0 everywhere. False alarm is the same in every row because every
  diarizer fills the pauses between turns (about 72-75% of the pause time in the three clips).
  Confusion is the part that differs.
- 281bd90 with `diarize_overlap` off matches v0.1.0 at 3 and 6 speakers (consistent with
  the same windows and clustering) and is slightly better at 2 (v0.1.0 found a third speaker;
  the cause was not investigated).
  So: no regression at 2-3 speakers, but **no gain at 6 speakers either**.
- With `diarize_overlap` on, DER improves on all three clips (6 speakers: 0.357 to 0.309), but it
  merged two of the six voices (5 found). The "better than v0.1" criterion is met only in that
  mode and only by 5 points on TTS; it stays open until measured on a real, consented
  6-speaker meeting.
- The 6 / 6 with `diarize_overlap` off is a coincidence, not better separation: it merges the
  same two voices, and its sixth "speaker" is a ~4 s cluster of two stray windows. See
  [Why two of the six voices merge](#why-two-of-the-six-voices-merge).

How the rows were made: the diarizer at commit 281bd90 (the commit measured, pinned here; not
the current main), scored with `scripts/eval.py` from #111, with and without its
`--diarize-overlap` flag (which builds `Diarizer(segmentation=True)`, like config
`diarize_overlap`); `eval.py` also stores `speakers` and `ref_speakers` per clip. v0.1.0 has
no `eval.py` and no segmentation, so its rows come from a throwaway driver that put a
`git worktree` of the `v0.1.0` tag (commit 5126a7c) first on `sys.path`, ran its
`Diarizer().diarize_file` on each clip and scored the turns with the current `eval.py`'s `der`
(same references, same 10 ms frames, no collar), with the same cached embedding model
(`3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx`) as 281bd90. Each clip was run
once, so there is no variance estimate. `--diarize-overlap` exits with an error if the
segmentation model is not on disk (it never downloads or silently falls back). The audio was
generated into a temp folder and is not committed.

To regenerate: `uv run python scripts/make_synthetic_evalset.py --meetings "$TMPDIR/rcc-meetings"`,
then `uv run python scripts/eval.py "$TMPDIR/rcc-meetings" --languages en [--diarize-overlap]
--json "$TMPDIR/out.json"`.

### Why two of the six voices merge

Investigated on main at 8097620, which reproduces the rows above: the same speaker counts, and
DER 0.357 off and 0.309 on, as in the table (a rerun at 8097620 gave 0.308 on). The diarizer
is unchanged since 281bd90. The figures below (cosines, leave-one-out counts, the k splits,
the forced-count DER and the variants table) come from an uncommitted scratch analysis on the
regenerated meetings, not from a committed script.

- **The merged voices are Samantha (`en1`) and Karen (`en5`), in both modes.** The cosine
  similarity of their voice centroids (the unit mean of a speaker's clean windows) is 0.74.
  Every other pair is 0.25-0.58. Within one voice, windows average 0.83-0.87 to their own
  centroid. To CAM++ these two TTS voices are much closer than any other pair, but they are not
  the same: a leave-one-out nearest-centroid test with the true labels separates their windows
  perfectly (31 of 31 off, 33 of 33 on).
- **Average linkage merges them before it absorbs outliers.** Their windows' average
  cross-similarity is about 0.55. A few stray windows (a short reply, the end of a turn) are
  less similar than that to everything. So the dendrogram keeps 1-2-window outlier clusters
  as separate "speakers" longer than it keeps en1 and en5 apart. They first split at k = 12
  clusters off and k = 9 on. Both are well past the silhouette's pick (k = 6 off, 5 on), and
  the extra clusters at that point are 1-3-window outliers.
- **The speaker count is a near tie either way.** Silhouette off: k = 4: 0.470, 5: 0.439,
  6: 0.478. On: k = 4: 0.507, 5: 0.515, 6: 0.478. Off picks k = 6 over k = 4 by 0.008, and its sixth
  cluster is two stray windows (one en5, one en2), about 4 s, just above `MIN_SPEAKER_S`
  (2 s). On, segmentation turns those strays into cleaner pieces, so k = 5 wins, and the
  segmentation's own gain shows as lower confusion (32 s vs 41 s). Segmentation is not
  what merges the voices. The embedding windows are about as long with it as without it
  (mean clustered window 1.90 s vs 2.05 s).
- **Forcing the right count does not fix it either.** With `min_speakers = max_speakers = 6`,
  DER is 0.357 off and 0.313 on, because the sixth cluster is still an outlier, not en5.

**No principled fix found, so the clustering is unchanged.** Changes that were tried on the
saved embeddings:

| Change | 6 speakers, off / on | 2-3 speakers |
|---|---|---|
| Silhouette over cuts whose clusters of ≥ N windows count as speakers (smaller ones are outliers) | N = 2: 7 / 6; N = 3-4: 5 / 7; N = 5: 6 / 6 | unchanged |
| Spectral clustering, pruned cosine affinity, eigengap count | p = 0.1: 6 / 6; p = 0.15: 6 / 6; p = 0.2: 5 / 6; p = 0.3: 5 / 5 | p = 0.1: 16-18 speakers found with segmentation on; else unchanged |

Each fixes the 6-speaker clip only at one setting of its own parameter, and moving the
parameter one step breaks it again (or breaks the 2-3-speaker clips). One synthetic clip
can't justify that choice; it would be tuning to two TTS voices. Even with 6 / 6, DER stays
at 0.19-0.25 (false alarm in the pauses plus window-boundary confusion). Revisit with the
consented set. The options in order: a minimum cluster size from real meetings, so outliers
don't count as speakers; re-assigning outlier windows after the cut; a stronger embedding
model.

## Interim synthetic voice-profile recall

For issue #1 ("A person named once is recognized by name in later sessions (≥ 90% of their
segments on a test set)"), story US-21. **Synthetic TTS (macOS `say`), not the consented set:
interim, overstates real-world recall.** Real consented recordings of the same people across
calls (other microphones, rooms, codecs, moods) are still needed to close the criterion.

Method (`scripts/voice_recall_eval.py`, slow test `tests/test_voice_recall.py`): four voices
talk in session 1, Samantha ("Anna"), Milena (Russian, "Boris"), Daniel ("Carl") and Rishi
("Dev"), three turns each. Each is named once with `voices.name_speaker` (what
`recandcc name-speaker` runs). Three later sessions (10 turns each) use sentences that were
not used before, other speaker mixes and orders, and two voices that were never named, Karen
and Moira. Each named voice is in two later sessions and so is each unnamed one. Every session's
`Others` track goes through the real `Diarizer` (`diarize_overlap` off, the default) and the
transcriber's own labelling (`match_profiles` against the stored profiles,
`MATCH_MARGIN` 0.1; `MATCH_SIMILARITY` 0.6 before this measurement, 0.75 after). Transcript segments are the true sentences, one per
turn, instead of Whisper's, so only diarization and matching are measured. 2026-10-27, Apple
M5 Max, offline, cached `3dspeaker_speech_campplus_sv_zh_en_16k` embedding model. Everything
(audio, transcripts, profiles) goes to a temp dir. One data set (4 named voices with 21 segments, 2 strangers with 9),
run twice with identical numbers.

Before and after raising `MATCH_SIMILARITY` from 0.6 to 0.75 (the margin is unchanged):

| Voice | Named | Right name, 0.6 | Right name, 0.75 | Seconds (both) |
|---|---|---|---|---|
| Samantha | Anna | 5 / 5 | 5 / 5 | 19.1 / 19.1 |
| Milena (ru) | Boris | 5 / 5 | 5 / 5 | 15.7 / 15.7 |
| Daniel | Carl | 5 / 5 | 5 / 5 | 19.4 / 19.4 |
| Rishi | Dev | 6 / 6 | 6 / 6 | 17.7 / 17.7 |
| **Named voices** | | **21 / 21 (100%)** | **21 / 21 (100%)** | **71.9 / 71.9 (100%)** |

| Unnamed voice | Wrongly named, 0.6 | Seconds | Wrongly named, 0.75 | Seconds |
|---|---|---|---|---|
| Karen | 5 / 5 (all "Anna") | 10.0 / 10.0 | 3 / 5 ("Anna", merged cluster) | 3.6 / 10.0 |
| Moira | 0 / 4 (stays `Speaker 1`) | 0.0 / 10.6 | 0 / 4 | 0.0 / 10.6 |
| **Unnamed voices** | **5 / 9 (56%)** | **10.0 / 20.6 (49%)** | **3 / 9 (33%)** | **3.6 / 20.6 (17%)** |

What the clusters scored against the profiles (cosine of centroid to profile, all later
sessions): the named voice's own cluster 0.92-0.96, with the next profile at least 0.36
behind; clusters of the never-named voices 0.51-0.68 (Karen 0.68 to Anna, Moira 0.56 and 0.51
to Boris). Sweeping `MATCH_SIMILARITY` over the same run: 0.6 and 0.65 give 5 / 9 false names;
0.7 to 0.9 all give 21 / 21 and 3 / 9; 0.95 drops recall to 6 / 21.
(Same small data set as above.)

Reading it:

- **Chosen rule: cosine ≥ 0.75 and 0.1 ahead of the next profile.** 0.75 sits in the lower
  part of the clean plateau (0.7-0.9) and 0.07 above the highest stranger. Tuned and checked
  on the same small synthetic set, so it is not validated: a real microphone, codec or room
  scores lower than studio TTS, and a real voice may fall below 0.75 and stay `Speaker N`.
  #1's real-audio criterion stays open until the consented set (#13). The other
  ideas did not separate the cases on this data. A larger margin: Karen's was 0.16 and the
  named voices' at least 0.36, so it would need about 0.2, a looser hold on the stranger than
  the threshold, which already has a 0.24 gap. A minimum of speech: Karen's cluster had 6.4 s,
  the named ones 6.7-11 s, so no cut-off divides them. A per-profile threshold from the
  enrollment spread: every profile here is one session's centroid, and the store keeps no
  enrollment windows, so it would need a new stored field for no measured gain. Revisit all
  three with the consented set.
- The recall criterion is still met on this synthetic set (100% ≥ 90%). The test asserts
  ≥ 90%.
- **The 3 remaining false names are not a matching error.** In session 2 (Samantha present)
  the diarizer put Karen (3.6 s) into Samantha's cluster, which scored 0.92 to Anna and rightly
  took the name. That is the same Samantha/Karen merge as in "Why two of the six voices
  merge" above (centroid cosine 0.74, the closest pair by far). No threshold on the cluster
  can split it; the fix belongs to the clustering. The match that was wrong, Karen's own
  cluster at 0.68 in session 3, is gone. The test's false-name ceiling is 40% (3 / 9 plus a
  little margin: one more wrong segment fails it).
- Small set (21 + 9 segments, one run per configuration), clean studio voices, no overlap and
  no Whisper segmentation: treat it as a regression check, not the acceptance result.

To regenerate: `uv run python scripts/voice_recall_eval.py` (or
`uv run pytest -m slow tests/test_voice_recall.py -s`). Both skip when not on macOS, when a
`say` voice is missing or when the speaker model is not cached. Nothing is downloaded.

## Windows 11 hardware

On December 4, 2026, a Windows 11 Pro laptop (build 26200.9278, uv-managed CPython 3.12.13, Tk 8.6.12) exercised
default 48 kHz stereo loopback and an MME input stream opened at 16 kHz mono. The laptop had an AMD Ryzen AI 9 HX 370
(12 cores, 24 logical processors), about 31 GiB RAM and an RTX 5070 Ti (driver 591.84).
The baseline was `3d8734a5012d`.
The verification used the repository's uv lockfile. Individual fixes are proposed in
separate PRs. Check the linked PR before relying on its result in another checkout. The
0.25 s target for matching Me/Others onsets and their end-minus-start offset change comes from the [Windows verification checklist](https://github.com/Galina-Blokh/rec_and_cc/issues/5).

| Path | Hardware result | Evidence |
|---|---|---|
| Detection | `recandcc monitor` went from idle to playing to idle. Chrome playback triggered media recording. A local WebRTC call with Chrome microphone access upgraded one active media recording to a call. | [Monitor run](https://github.com/Galina-Blokh/rec_and_cc/issues/5#issuecomment-7408015397), [local call](https://github.com/Galina-Blokh/rec_and_cc/issues/5#issuecomment-7409522411) |
| System audio | `recandcc record --no-mic --no-transcribe --seconds 30` wrote mono 16 kHz audio. An independent loopback stream confirmed five packet-free intervals. The largest scheduled onset error was 338 ms in one run and 105 ms in the next. Against the checklist's separate 250 ms single-track schedule target, the first run missed and the repeat passed. | [Loopback runs](https://github.com/Galina-Blokh/rec_and_cc/issues/5#issuecomment-7408015913) |
| Microphone and system audio | On the baseline, a 13-second manual recording contained both calibration tones in each WAV. The loopback tones started 0.4 and 0.5 s later than the microphone tones (100 ms bins), exceeding the [0.25 s alignment target](https://github.com/Galina-Blokh/rec_and_cc/issues/224). A separate baseline 601.25-second check fed the production capture sources directly into feature queues. The Others-minus-Me offset grew from 0.609 to 0.912 s (+0.303 s, 20 ms analysis blocks, zero queue drops). In a 613-second recording on a combined candidate of the [startup](https://github.com/Galina-Blokh/rec_and_cc/pull/228) and [resume](https://github.com/Galina-Blokh/rec_and_cc/pull/234) fixes, matching 784 Hz markers 600 seconds apart appeared at 3.140 and 603.140 s in Me and 3.040 and 603.040 s in Others. The Others-minus-Me offset was −100 ms at both markers, with 0 ms growth in the final WAVs at 20 ms resolution. A short idle, cold-start check on the final capture source `059efb3b2ec8` measured Others-minus-Me offsets of −80 and −100 ms (20 ms bins). | [Baseline and ten-minute measurements](https://github.com/Galina-Blokh/rec_and_cc/issues/5#issuecomment-7408016392), [short final-source check](https://github.com/Galina-Blokh/rec_and_cc/issues/5#issuecomment-7408014942) |
| Transcription and captions | Local CPU transcription of Chrome playback produced English, Russian and Hebrew segments, speaker labels, Markdown, SRT and JSON. The Tk window changed during recording. The desktop SAPI English integration passed. The Russian SAPI voice was unavailable. | [CPU outputs](https://github.com/Galina-Blokh/rec_and_cc/issues/5#issuecomment-7408151027), [captions](https://github.com/Galina-Blokh/rec_and_cc/issues/5#issuecomment-7408151463), [CPU regression test](https://github.com/Galina-Blokh/rec_and_cc/pull/214) |
| Device and model loading | On this RTX 5070 Ti, CUDA initialization appeared to succeed until the first inference. The automatic-device change selected CPU. A separate fix restored the checksum-verified speaker-model download. | [Device selection](https://github.com/Galina-Blokh/rec_and_cc/pull/219), [speaker model](https://github.com/Galina-Blokh/rec_and_cc/pull/212) |
| CPU and CUDA transcription after installing cuBLAS | On 4 December, at `b98d606`, installing verified cuBLAS separately enabled automatic CUDA selection. With four workers and six clips repeated six times, median elapsed time was 8.844 s on CPU and 0.5435 s on CUDA. Median paired speedup was 15.91×. These timings exclude model load, warmup and language identification. | [Paired benchmark](https://github.com/Galina-Blokh/rec_and_cc/issues/5#issuecomment-7418026859), [packaged CPU and CUDA check](https://github.com/Galina-Blokh/rec_and_cc/issues/210#issuecomment-7421361952) |
| Ask and native menu | Keep previously terminated the process. With the fixes, Keep completed the recording and the tray stayed alive. A held popup accepted mode changes and Quit. | [Ask fix](https://github.com/Galina-Blokh/rec_and_cc/pull/217), [menu fix](https://github.com/Galina-Blokh/rec_and_cc/pull/220), [desktop evidence](https://github.com/Galina-Blokh/rec_and_cc/issues/5#issuecomment-7409819834) |
| Search, notes and permissions | The native search window returned one matching synthetic fixture. The Meeting notes window opened, renamed the fixture and retained its new title after Refresh. The microphone privacy shortcut opened the Microphone page in Windows Settings. | [Native actions](https://github.com/Galina-Blokh/rec_and_cc/issues/5#issuecomment-7409819834) |
| Warm offline run | The network audit covered Python socket and DNS calls in the real transcriber and its probe child. Across 263 Windows connection samples there were zero observed connections, zero Python network attempts and all three transcript outputs. A separate loopback positive control triggered both instruments. Short native connections can fall between samples. | [Process-level audit](https://github.com/Galina-Blokh/rec_and_cc/issues/5#issuecomment-7410555816) |
| Shortcut | On clean `d1d54c3bc80a`, Ctrl+Shift+R registered, appeared in the native menu, and started and stopped exactly one manual session. A second launch registered it again. Input was synthesized through Win32. | [Shortcut fix](https://github.com/Galina-Blokh/rec_and_cc/pull/221), [shortcut run](https://github.com/Galina-Blokh/rec_and_cc/issues/5#issuecomment-7409521836) |
| Local summaries, export and startup | Native menu actions produced a local summary and valid DOCX/PDF files. Explorer opened the intended folder. The login toggle created and removed the expected Run value. A [separate Windows guest](https://github.com/Galina-Blokh/rec_and_cc/issues/5#issuecomment-7838934995) covered sign-out and sign-in. | [Native actions](https://github.com/Galina-Blokh/rec_and_cc/issues/5#issuecomment-7409819834), [summary](https://github.com/Galina-Blokh/rec_and_cc/issues/5#issuecomment-7408574068), [export](https://github.com/Galina-Blokh/rec_and_cc/issues/5#issuecomment-7408575146) |

### Windows 11 in-place upgrade

On December 18, 2026, the unsigned installer upgraded an existing installation on Windows 11
build 26300 from `2b8e673514d2` to `1b0c729ca81d` without elevation. SHA-256 hashes matched
for all 8,943 staged files and their installed copies, including both launchers and `current.txt`.
The previous version directory remained present. The check did not verify that directory's
contents or look for extra files. This run did not test rollback.

The configuration hash and the launch-at-login command stayed unchanged.
`rcc.exe autostart status` reported enabled. The Start menu shortcut launched one runtime
from the new version directory. Startup logs confirmed Ask mode, room listening and Ctrl+Shift+R
registration. This in-place upgrade run did not include signing out and back in.

The installed Python ran the repository's `scripts/check_windows_ask.py` at `1b0c729ca81d`
on a separate Windows desktop without user input. The Tk Ask dialog and caption window passed
30 prompt outcomes and four visibility checks. The harness used a stub engine and scripted
responses. It did not test physical clicks, keyboard focus, display scaling, detection or audio.
A separate import check resolved `recandcc.ui.tray` inside the installed version directory.
[Windows 11 in-place upgrade, 2026-12-18](https://github.com/Galina-Blokh/rec_and_cc/issues/210#issuecomment-7425410251)

### Windows 11 clean install

On December 18, 2026, a new standard user on Windows 11 Enterprise Evaluation x64 (build 26200)
passed all 50 installer checks. The offline QEMU/KVM guest ran the unsigned builds
`2b8e673514d2` and `1b0c729ca81d`. The installed CLI ran on both builds. With detection off,
each native tray created its message window and exited on a stop message. This check did not confirm icon visibility
or startup after signing in.

| Operation | Result |
|---|---|
| Install and repair | A simulated busy mutex blocked upgrade. Repair restored a damaged CLI and kept login disabled after opt-out. |
| Upgrade and rollback | The enabled Run command survived upgrade. The new runtime found a pending session in a Unicode path. Rollback selected the previous revision. |
| Removal | Uninstall removed the owned Run command. After reinstall, removal with a damaged interpreter preserved a foreign Run command. A synthetic WAV and six test files survived. The configuration hash matched across every setup and uninstall. |

The temporary test adapted the [Windows Server harness](https://github.com/Galina-Blokh/rec_and_cc/blob/8ad0211/scripts/windows/test_installed_runtime.ps1).
It retained the profile's process PATH and checked it before and after installation. Neither
Python nor uv resolved outside allowed WindowsApps aliases. It also disabled room listening
and reported failed checks by label and line number. The host matched all 50 results and
three wrapper records against the expected sequence.

The session contained one second of silence. The test marked it transcribed after discovery,
so it did not test inference after a graceful upgrade. It used silent setup and an ASCII
installation path. The [test receipt](https://github.com/Galina-Blokh/rec_and_cc/issues/210#issuecomment-7833765398)
records the input hashes and limits. These builds predate #278. A comparison with `a39640e0c068`
found only five `notimestamp` additions in the installer recipe and no changes in `ui/common.py`.
For the packaging design and release constraints, see [ADR 0015](adr/0015-windows-runtime.md).

### Built-in speakers and microphone

The automated Windows 11 check uses one built-in output and the laptop microphone.
Start with a disposable local profile, detection Off, room listening disabled, Local
processing, zero retention and no competing tray. Use local reference speech and
known tones. Keep only measurements. Restore the tray and compare the configuration,
active installation and startup values including their types or absence.

Schedule the clips from a shared monotonic origin. Extract `rate`, `stream_rate` and
`default_host_api` from the same run's verbose mic-start diagnostic. Omit endpoint names.
The API is PortAudio's default. The reported stream rate can differ from the hardware
rate. Leave missing fields unknown. If a microphone match is missing, omit both its
offset and the inter-track offset.

On 18 December 2026, `754669ebc33e` captured two markers ten minutes apart.
The mic requested and reported 16,000 Hz with MME as the default host API.
The players used 48,000 Hz. An in-memory meter compared speech envelopes in 10 ms
bins. The inter-track offset changed by 0 ms at that resolution.

| Scheduled start | Mic minus schedule | Selected playback minus schedule | Playback minus mic |
| --- | --- | --- | --- |
| 4 s | +160 ms | +70 ms | −90 ms |
| 604 s | +150 ms | +60 ms | −90 ms |

A separate 62-second run on `1b2459b08bd5` used two WASAPI players reporting
360 ms latency. At 4, 26 and 46 seconds, the selected output was 430 ms behind
schedule and the microphone was 510 ms behind. The 80 ms gap met the 250 ms
inter-track limit. Both offsets exceeded the separate 250 ms schedule target.
They include player buffering.

Live and final recognition on the selected stream returned the expected language
and Others label for each clip. The local CPU recognizer separately scored only
reference-matched microphone intervals in memory. Each returned the expected
language and Me label. These are individual examples, too few to estimate accuracy.

| Language | Microphone word edits | Reference words |
| --- | --- | --- |
| English | 2 | 19 |
| Russian | 0 | 17 |
| Hebrew | 4 | 11 |

Both process readers confirmed application scope. During CPU recognition, all
32 one-second windows passed the tone check. With a Hann window and ±3 Hz bands,
the lowest intended share was 99.998994% (target above 98%). The largest other
test band was 0.000001% (target below 0.5%). Neither source reported a restart,
interruption, discontinuity or conversion failure. The writers reported no drops.
The Python guard observed no network attempts. No test audio files remained.

Earlier paired diagnostics on one output passed 15 of 40 windows at 22 ms player
latency and 40 of 40 at 360 ms. All 640,000 normalized samples per run matched
across conversion. The [two-output guest](adr/0016-windows-process-loopback.md#timing-evidence)
also missed the threshold before switching. The buffered result applies to one
output. The 27 mode and attribution cases used simulated desktop, browser and
packaged Teams clients. Separate browser playback tests used native processes.
The default shortcut
Ctrl+Shift+R was available. The existing configuration used Ctrl+Alt+R, which was
occupied (error 1409), so its delivery on this laptop is unverified.

This profile excludes external calls, headset changes and live packaged client
attribution. The display checks measure geometry on a single desktop configuration.
They do not assess reading comfort, punctuation during live updates, high-contrast
switching or mixed-DPI movement.
The personal installer is unsigned. Its SmartScreen and Smart App Control outcomes
were outside the test.

[Windows measurements](https://github.com/Galina-Blokh/rec_and_cc/issues/5#issuecomment-7845193227) ·
[Process audio measurements](https://github.com/Galina-Blokh/rec_and_cc/issues/209#issuecomment-7845192164) ·
[Caption layout](windows-caption-check.md)
