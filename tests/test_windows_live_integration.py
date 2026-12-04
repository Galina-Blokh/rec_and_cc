"""Windows CPU live captions and final outputs, using local desktop SAPI voices.

Stories: US-11, US-18.
"""

from __future__ import annotations

import logging
import os
import re
import sys
import threading
import time
from datetime import datetime, timedelta

import numpy as np
import pytest
import soundfile as sf
from test_offline_e2e import _cached
from test_offline_e2e import net as net
from test_transcribe_integration import EN_ME, EN_OTHERS, RU_OTHERS, place

from recandcc.config import TranscriptionConfig
from recandcc.models import SAMPLE_RATE, SessionInfo, Track, TriggerKind
from recandcc.transcribe import Transcriber
from recandcc.transcribe.live import LiveTranscriber
from recandcc.transcribe.merge import similarity
from recandcc.transcribe.output import fmt_srt_time
from recandcc.transcribe.revisions import FASTER_WHISPER_REPOS, revision

pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(sys.platform != "win32", reason="requires Windows desktop SAPI"),
]


_SAFE_ENUMS = {
    "fixture_status": {"missing_desktop_english", "missing_desktop_russian"},
    "cache_state": {"warm", "cold"},
    "device": {"cpu"},
}
_NUMERIC_KEYS = re.compile(
    r"workers|cpu_threads|logical_cores|network_attempts|failed_regions|errors|"
    r"slot_[123]_samples|callback_s|(?:before|final)_(?:early_me|(?:Me|Others)_(?:en|ru)_score)"
)


def record_metric(sink, key, value):
    if key in _SAFE_ENUMS:
        if value not in _SAFE_ENUMS[key]:
            raise ValueError("unexpected evidence enum")
    elif not _NUMERIC_KEYS.fullmatch(key) or type(value) not in (float, int, bool):
        raise ValueError("unexpected evidence property")
    sink(key, value)


def pick_voices(tokens):
    english = tokens.get(0x409)
    if english is None:
        english = next((tokens[k] for k in sorted(tokens) if k & 1023 == 9), None)
    return english, tokens.get(0x419)


def _clips(tmp_path, bilingual, record_property):
    import comtypes
    from comtypes.client import CreateObject

    def synthesize():
        voice = CreateObject("SAPI.SpVoice", dynamic=True)
        voices = voice.GetVoices()
        tokens = {}
        for i in range(voices.Count):
            token = voices.Item(i)
            if token.GetAttribute("Vendor").casefold() != "microsoft":
                continue
            for value in token.GetAttribute("Language").split(";"):
                tokens.setdefault(int(value, 16), token)
        english, russian = pick_voices(tokens)
        if english is None or (bilingual and russian is None):
            reason = "missing_desktop_english" if english is None else "missing_desktop_russian"
            record_property("fixture_status", reason)
            return reason

        def say(token, text, slot):
            stream = CreateObject("SAPI.SpFileStream", dynamic=True)
            stream.Format.Type = 18  # SAFT16kHz16BitMono
            path = tmp_path / f"slot-{slot}.wav"
            stream.Open(str(path), 3, False)  # SSFMCreateForWrite
            try:
                voice.Voice = token
                voice.AudioOutputStream = stream
                voice.Speak(text, 0)
            finally:
                stream.Close()
            audio, rate = sf.read(path, dtype="float32")
            assert rate == SAMPLE_RATE and audio.ndim == 1
            above = np.flatnonzero(np.abs(audio) > 0.008)
            assert len(above) > 0
            trimmed = audio[above[0] : above[-1] + 1]
            assert 0 < len(trimmed) < 10 * SAMPLE_RATE
            record_property(f"slot_{slot}_samples", len(trimmed))
            return trimmed

        system = [(1.0, say(english, EN_OTHERS, 1))]
        if bilingual:
            system.append((12.0, say(russian, RU_OTHERS, 2)))
        own = say(english, EN_ME, 3)
        return system, [(1.15, 0.3 * system[0][1]), (24.0, own)]

    comtypes.CoInitialize()
    try:
        result = synthesize()
    finally:
        comtypes.CoUninitialize()
    if isinstance(result, str):
        pytest.skip(result)
    return result


@pytest.mark.parametrize("bilingual", [False, True], ids=["english", "english-russian"])
def test_windows_live_cpu(tmp_path, bilingual, request, record_property, caplog):
    import json

    caplog.set_level(logging.ERROR, logger="recandcc")

    def record(key, value):
        record_metric(record_property, key, value)

    system, mic = _clips(tmp_path, bilingual, record)
    duration = 38
    tracks = {Track.OTHERS: place(duration, system), Track.ME: place(duration, mic)}
    session = SessionInfo(
        id="windows-live",
        directory=tmp_path / "session",
        started_at=datetime.now().astimezone(),
        trigger_kind=TriggerKind.CALL,
        tracks={k: f"{k.value}.wav" for k in tracks},
    )
    session.directory.mkdir()
    for track, pcm in tracks.items():
        sf.write(session.directory / session.tracks[track], pcm, SAMPLE_RATE, subtype="FLOAT")
    session.save()
    cfg = TranscriptionConfig(
        backend="faster-whisper",
        device="cpu",
        compute_type="int8",
        languages=["en", "ru"],
        diarize=False,
        live_speaker_labels=False,
        names_from_transcript=False,
    )
    tr = Transcriber(cfg)
    models = [FASTER_WHISPER_REPOS[n] for n in (cfg.model, tr.language_model) if n]
    warm = all(_cached(n, revision(n), True) for n in models)
    record("cache_state", "warm" if warm else "cold")
    record("workers", tr.num_workers)
    record("cpu_threads", tr.cpu_threads)
    record("logical_cores", os.cpu_count() or 0)
    guard = request.getfixturevalue("net") if warm else None
    lock, got = threading.Lock(), []

    def callback(segments):
        with lock:
            got.extend((s, time.monotonic()) for s in segments)

    live = None
    try:
        model = tr._ensure_loaded()
        effective = str(model.model.device)
        assert effective == "cpu"
        record("device", effective)
        live = LiveTranscriber(tr, session, callback)
        clock0 = time.monotonic()
        block = SAMPLE_RATE // 10
        quiet = np.zeros(block, dtype=np.float32)
        offset = 0
        while offset < 120 * SAMPLE_RATE:
            for track, pcm in tracks.items():
                live.feed(
                    track, offset, pcm[offset : offset + block] if offset < len(pcm) else quiet
                )
            offset += block
            time.sleep(max(0.0, clock0 + offset / SAMPLE_RATE - time.monotonic()))
            if offset >= duration * SAMPLE_RATE:
                with lock:
                    before = list(got)
                if any(s.speaker == "Me" and s.start > 20 for s, _ in before):
                    break
        session.ended_at = session.started_at + timedelta(seconds=offset / SAMPLE_RATE)
        final = live.finish(session, timeout=120)
    finally:
        if live is not None and not live.finished:
            live.cancel()
            deadline = time.monotonic() + 120
            while not live.finished and time.monotonic() < deadline:
                time.sleep(0.1)
        tr.close()
    if guard:
        attempts = len(guard.attempts)
        record("network_attempts", attempts)
        assert attempts == 0

    def assert_segments(stage, segments):
        expected = [("Others", "en", 1.0, EN_OTHERS), ("Me", "en", 24.0, EN_ME)]
        if bilingual:
            expected.append(("Others", "ru", 12.0, RU_OTHERS))
        early = sum(s.speaker == "Me" and s.start <= 20 for s in segments)
        record(stage + "_early_me", early)
        assert early == 0
        correct = {(s.speaker, s.language) for s in segments} == {(a, b) for a, b, _, _ in expected}
        assert correct
        for speaker, lang, start, ref in expected:
            subset = [s for s in segments if s.speaker == speaker and s.language == lang]
            score = similarity(ref, " ".join(s.text for s in subset))
            onset = abs(subset[0].start - start)
            record(f"{stage}_{speaker}_{lang}_score", round(score, 3))
            assert score >= (0.6 if lang == "ru" else 0.7)
            assert onset <= 0.5

    assert_segments("before", [s for s, _ in before])
    assert_segments("final", final)
    for seg, arrival in before:
        slot, clip = mic[-1] if seg.speaker == "Me" else system[-1 if seg.language == "ru" else 0]
        record("callback_s", round(arrival - clock0 - slot - len(clip) / SAMPLE_RATE, 3))
    stored = SessionInfo.load(session.directory)
    assert stored.transcribed
    failures = stored.metrics["live"]["failed_regions"]
    record("failed_regions", failures)
    assert failures == 0
    formats = json.loads((session.directory / "transcript.json").read_text("utf-8"))
    document = (session.directory / "transcript.md").read_text("utf-8")
    subtitles = (session.directory / "transcript.srt").read_text("utf-8")
    valid_md = "in progress" not in document and "Me:**" in document and "Others:**" in document
    valid_json = len(formats["segments"]) == len(final) and all(
        a["speaker"] == b.speaker and abs(a["start"] - b.start) < 0.01
        for a, b in zip(formats["segments"], final, strict=True)
    )
    cue_times = re.findall(r"(?m)^(\d\d:\d\d:\d\d,\d{3}) --> (\d\d:\d\d:\d\d,\d{3})", subtitles)
    valid_srt = cue_times == [(fmt_srt_time(s.start), fmt_srt_time(s.end)) for s in final]
    assert valid_md and valid_json and valid_srt
    errors = sum(
        r.name.startswith("recandcc") and r.levelno >= logging.ERROR for r in caplog.records
    )
    record("errors", errors)
    assert errors == 0
