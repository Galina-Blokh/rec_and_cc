"""User configuration, stored as TOML in the platform config dir."""

from __future__ import annotations

import contextlib
import errno
import json
import logging
import math
import os
import re
import sys
import tempfile
import time
import tomllib
from collections.abc import Collection, Iterator
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

import platformdirs
import tomli_w

from .models import Mode

APP_NAME = "RecAndCC"
CONFIG_DIR = Path(platformdirs.user_config_dir(APP_NAME, appauthor=False))
CONFIG_PATH = CONFIG_DIR / "config.toml"
LOG_DIR = Path(platformdirs.user_log_dir(APP_NAME, appauthor=False))
WORKER_CACHE_DIR = Path(platformdirs.user_cache_dir(APP_NAME, appauthor=False)) / "worker-claims"


def _default_output_dir(platform: str) -> Path:
    """Windows can redirect Documents into OneDrive during folder backup."""
    base = Path.home() if platform == "win32" else Path(platformdirs.user_documents_dir())
    return base / "Transcribes"


DEFAULT_OUTPUT_DIR = _default_output_dir(sys.platform)

log = logging.getLogger("recandcc.config")


def read_setting_file(setting: str | Path, max_bytes: int) -> tuple[Path, str]:
    """The resolved path and the UTF-8 text of the local file a setting names. ``~``, ``..`` and
    absolute paths are fine; a relative one is taken from the config folder. ValueError ("not a
    file", "too large") for anything but a regular file of at most ``max_bytes``. The caller
    handles OSError, RuntimeError (an unknown ``~user``) and UnicodeDecodeError."""
    path = Path(str(setting).strip()).expanduser()
    if not path.is_absolute():
        path = CONFIG_DIR / path
    path = path.resolve()
    if not path.is_file():  # a directory or a FIFO must not be opened (it could block)
        raise ValueError("not a file")
    with path.open("rb") as f:
        blob = f.read(max_bytes + 1)
    if len(blob) > max_bytes:
        raise ValueError("too large")
    return path, blob.decode("utf-8-sig")


# Language codes Whisper knows (faster_whisper.tokenizer._LANGUAGE_CODES), for validating
# `transcription.languages` without importing a model library here.
_WHISPER_CODES = (
    "af am ar as az ba be bg bn bo br bs ca cs cy da de el en es et eu fa fi fo fr gl gu ha "
    "haw he hi hr ht hu hy id is it ja jw ka kk km kn ko la lb ln lo lt lv mg mi mk ml mn mr "
    "ms mt my ne nl nn no oc pa pl ps pt ro ru sa sd si sk sl sn so sq sr su sv sw ta te tg th "
    "tk tl tr tt uk ur uz vi yi yo zh yue"
)
WHISPER_LANGUAGES = frozenset(_WHISPER_CODES.split())
# Common spellings that are not Whisper codes ("iw" is the old ISO code for Hebrew).
LANGUAGE_ALIASES = {"iw": "he", "hebrew": "he", "english": "en", "russian": "ru"}

# Patterns are case-insensitive substrings matched against AudioProcess.bundle_id and .name.
DEFAULT_CALL_APPS = [
    "us.zoom",
    "zoom.exe",
    "com.microsoft.teams",
    "ms-teams",
    "teams.exe",
    "com.apple.facetime",
    "com.tinyspeck.slackmacgap",
    "slack.exe",
    "com.hnc.discord",
    "discord.exe",
    "ru.keepcoder.telegram",
    "telegram",
    "net.whatsapp",
    "whatsapp",
    "com.skype",
    "skype",
    "com.webex",
    "webex",
]
DEFAULT_MEDIA_APPS = [
    "com.google.chrome",
    "chrome.exe",
    "com.apple.safari",
    "com.apple.webkit",
    "org.mozilla.firefox",
    "firefox.exe",
    "company.thebrowser",
    "arc.exe",
    "com.microsoft.edgemac",
    "msedge.exe",
    "com.brave.browser",
    "brave.exe",
    "com.apple.quicktimeplayerx",
    "org.videolan.vlc",
    "vlc.exe",
    "com.apple.podcasts",
    "com.apple.tv",
]
DEFAULT_IGNORE_APPS = [
    "com.spotify.client",
    "spotify.exe",
    "com.apple.music",
    "music.ui",
    "com.apple.systemsound",
    "systemsoundserverd",  # alert sounds, e.g. the keep-recording dialog's
    "coreaudiod",
    "com.apple.notificationcenter",
    "com.apple.siri",
    "com.apple.voicememos",
    "recandcc",
    "afplay",  # command-line player (scripts, tests), not something you watch
    "rcc-audiotap",
]


@dataclass
class DetectionConfig:
    mode: Mode = Mode.ASK
    poll_interval_s: float = 1.0
    min_active_s: float = 3.0  # audio must be active this long before we trigger
    stop_after_inactive_s: float = 20.0  # stop when the trigger app stopped doing audio I/O
    stop_after_silence_s: float = 180.0  # stop when everything has been silent this long
    # Videos/podcasts end crisply (no conversational pauses), so media sessions stop sooner.
    media_stop_after_inactive_s: float = 8.0
    media_stop_after_silence_s: float = 30.0
    silence_dbfs: float = -50.0  # below this level a frame counts as silence
    ask_timeout_s: float = 30.0  # "keep recording?" prompt auto-dismisses after this
    # In ask mode recording starts right away and the prompt asks whether to keep it, so
    # nothing is lost while you decide. Unanswered prompt: "record" keeps it, "ignore" discards.
    ask_timeout_action: str = "record"
    record_mic: str = "calls"  # "always" | "calls" | "never"
    # Request all system audio or the triggering application's processes. Manual and
    # unidentified sources use all output. Windows process capture requires Windows 11.
    system_audio_scope: str = "all"
    # Room listening (opt-in): while idle, keep the mic open and start a "room" session when
    # people talk near the laptop: room_speech_s of speech within room_window_s.
    room_listening: bool = False
    room_speech_s: float = 6.0
    room_window_s: float = 15.0
    room_preroll_s: float = 15.0  # audio before the trigger kept at the session's start
    room_stop_after_silence_s: float = 90.0  # no speech this long ends a room session
    room_vad_threshold: float = 0.5  # Silero speech probability that counts as speech
    # Sensitivity 0-100 (higher = less needed to start), unset = the plain thresholds above.
    # Outside = room/mic (room_speech_s + a noise-floor margin), inside = app audio
    # (min_active_s). See recandcc.sensitivity and the "Sensitivity" menu presets.
    outside_sensitivity: float | None = None
    inside_sensitivity: float | None = None
    call_apps: list[str] = field(default_factory=lambda: list(DEFAULT_CALL_APPS))
    media_apps: list[str] = field(default_factory=lambda: list(DEFAULT_MEDIA_APPS))
    ignore_apps: list[str] = field(default_factory=lambda: list(DEFAULT_IGNORE_APPS))
    # Per-app override of `mode`, keyed by pattern, e.g. {"us.zoom" = "auto"}.
    app_modes: dict[str, Mode] = field(default_factory=dict)


DEFAULT_LANGUAGES = ("en", "ru")


@dataclass
class TranscriptionConfig:
    model: str = "large-v3-turbo"  # any faster-whisper model name or local path
    # "auto" = MLX on the Apple-silicon GPU when available (~20x faster per pass than the CPU),
    # else faster-whisper. "faster-whisper" | "mlx" force one.
    backend: str = "auto"
    device: str = "auto"  # "auto" | "cpu" | "cuda"
    # "float32" uses Apple Accelerate and benchmarked ~20% faster than "int8" on Apple silicon
    # (at ~3 GB RAM instead of ~1 GB); int8 is the better trade-off on typical Windows laptops.
    compute_type: str = "float32" if sys.platform == "darwin" else "int8"
    # Auto-detect among these Whisper codes, e.g. ["en", "ru", "he"]; [] = any language.
    languages: list[str] = field(default_factory=lambda: list(DEFAULT_LANGUAGES))
    workers: int = 0  # parallel transcription workers, 0 = auto
    dedupe_echo: bool = True  # drop mic segments that are just speaker echo of "Others"
    keep_audio: bool = True  # False = delete WAVs after a successful transcription
    # Delete a recording's audio this many days after it was transcribed (0 = keep forever).
    # Transcripts are never deleted. Also settable from the menu: "Delete audio after".
    audio_retention_days: int = 0
    # Split "Others" into "Speaker 1", "Speaker 2", ... in the final transcript (offline
    # speaker diarization).
    diarize: bool = True
    # Live captions show "Speaker N" instead of "Others" (display only: the final
    # transcript keeps the offline diarization). Needs the speaker model on disk and
    # never downloads it.
    live_speaker_labels: bool = True
    # Split an "Others" segment at the word where the diarized speaker changes. Opt-in: it needs
    # word timestamps (extra time), so it applies to batch transcription only, not to live
    # sessions (on MLX: with mlx-whisper 0.4.3, whose word aligner RecAndCC ports to numpy).
    split_on_speaker_change: bool = False
    # Hints for diarization when you know how many other people are on the call: the number of
    # speakers is picked automatically within [min_speakers, max_speakers]. 0 = no hint.
    min_speakers: int = 0
    max_speakers: int = 0
    # Opt-in: find speaker changes without a pause and overlapped speech with a segmentation
    # model (6 MB, downloaded once when on); off or without the model: fixed ~2 s windows.
    # Off by default until it is measured on real meetings (#13). ADR 0014.
    diarize_overlap: bool = False
    # Remember speakers' voices so that a speaker named once (`recandcc name-speaker`) is named
    # in later sessions. Off by default: voice profiles are biometric data. See voices.py.
    speaker_names: bool = False
    # Use unambiguous self-introductions for this transcript only; never learn voice profiles.
    names_from_transcript: bool = True
    # macOS, opt-in, only with speaker_names: read the other participants' names from the call
    # app's visible participant list (Accessibility permission) and use them for `Speaker N`
    # when that is unambiguous. See participants.py.
    names_from_call_app: bool = False
    # Transcribe while recording: text appears ~1-2 s after each phrase, and the final
    # transcript is ready right when the session stops (no post-session pass).
    live: bool = True
    # Per-language model routing, e.g. {he = "ivrit-ai/whisper-large-v3-turbo-ct2"}: speech
    # regions detected in a listed language are transcribed by its model (loaded on first
    # use), all others by `model`. {} = `model` for every language.
    language_models: dict[str, str] = field(default_factory=dict)
    # Allow downloading Whisper repos without a pinned revision (custom HF repo ids). Off by
    # default: upstream could swap their weights. Already-downloaded copies load either way.
    allow_unpinned_models: bool = False


# Apache-2.0 (commercial use allowed), a ~3.0 GB download (vision weights included, which mlx-lm
# doesn't load) and ~2.9-3.4 GB peak RAM while it runs (2.9 GB measured on one machine). A hybrid
# thinking model: summaries run with thinking off (transcribe/summary.py).
DEFAULT_SUMMARY_MODEL = "mlx-community/Qwen3.5-4B-MLX-4bit"
# The previous default (Apache-2.0, ~0.9 GB). Config.save wrote it into every config.toml, so an
# unchosen one moves to the default like the 3B below, with the same offline guard.
PREVIOUS_DEFAULT_SUMMARY_MODEL = "mlx-community/Qwen2.5-1.5B-Instruct-4bit"
# The default before that, still pinned and selectable: a larger model (~1.7 GB), but under the
# Qwen Research licence, which allows non-commercial use only.
QWEN_RESEARCH_SUMMARY_MODEL = "mlx-community/Qwen2.5-3B-Instruct-4bit"
# Their pinned commits, part of transcribe/revisions.py's HF_REVISIONS. Kept here so the
# load-time migration below can check the cache without config.py importing transcribe/.
SUMMARY_MODEL_REVISIONS = {
    # model.safetensors sha256 5fb9acd0246866381cf8c5c354c6db1019f6498eec4ccb4f5edcc71ffeacb2db
    # (the LFS oid per the HF API, 3,034,300,695 B; for reference, the commit pins the content)
    DEFAULT_SUMMARY_MODEL: "32f3e8ecf65426fc3306969496342d504bfa13f3",
    # model.safetensors sha256 0979f33d1bc58afcf696d13f57977644e7b11a6f0eec3e631d8e9463d18c0717
    PREVIOUS_DEFAULT_SUMMARY_MODEL: "8b403126fc14f14cfc99bb4cfa72ecbc129ea677",
    # model.safetensors sha256 f212cf6fb9923281a09c135e05d43a052ee5ef7121f5b1dc0b0fb2de80f97cfd
    QWEN_RESEARCH_SUMMARY_MODEL: "4f83f8f146fdf28b512a06562b671d7af4fab457",
}
# Hugging Face hub cache that summary_model_on_disk() looks in; None = huggingface_hub's own
# (HF_HUB_CACHE / HF_HOME). Tests point it at a tmp folder.
HF_CACHE_DIR: Path | None = None
SUMMARY_MODEL_SWITCHED = (
    "Summary model switched to Qwen3.5 4B (Apache-2.0); to keep the 3B, set summary.model "
    f'= "{QWEN_RESEARCH_SUMMARY_MODEL}" and summary.accept_qwen_research_licence = true '
    "in config.toml"
)
# The move from the 1.5B: the notice says what download follows, and how to keep the 1.5B.
SUMMARY_MODEL_SWITCHED_PREVIOUS = (
    "Summary model switched to Qwen3.5 4B (Apache-2.0); a one-time ~3 GB download follows "
    "unless it is cached; to keep the smaller 1.5B model, set summary.model back to "
    f"{PREVIOUS_DEFAULT_SUMMARY_MODEL} in config.toml"
)
SUMMARY_LICENCE_NOT_BOOL = "accept_qwen_research_licence must be a TOML boolean true, not {kind}"
# Next to config.toml: a one-time "kept the cached ..." notice (one marker per model), and the
# record that the 1.5B was moved to the default. It is written after the move, so the move
# happens once; a 1.5B set by hand after that is kept.
SUMMARY_KEPT_MARKER = ".summary-3b-kept-noticed"
PREVIOUS_KEPT_MARKER = ".summary-1p5b-kept-noticed"
PREVIOUS_MIGRATED_MARKER = ".summary-1p5b-migrated"
SUMMARY_MODEL_KEPT = (
    "Keeping the cached Qwen2.5 3B summary model, which is non-commercial; set summary.model "
    f'= "{DEFAULT_SUMMARY_MODEL}" in config.toml to switch to the Apache-2.0 Qwen3.5 4B'
)
SUMMARY_MODEL_KEPT_PREVIOUS = (
    "Keeping the cached Qwen2.5 1.5B summary model; set summary.model "
    f'= "{DEFAULT_SUMMARY_MODEL}" in config.toml to switch to the Apache-2.0 Qwen3.5 4B '
    "(~3.0 GB, downloaded once)"
)


def summary_model_on_disk(repo: str) -> bool:
    """Whether the snapshot of ``repo`` that would be loaded, with its weights, is in the
    local Hugging Face cache: the pinned commit's (SUMMARY_MODEL_REVISIONS), or any snapshot
    for another repo. Only looks at the disk (never the network), and never raises."""
    cache = HF_CACHE_DIR
    if cache is None:
        try:
            from huggingface_hub.constants import HF_HUB_CACHE
        except ImportError:  # huggingface_hub's default, as in transcribe/gpu.hf_cache_folder
            HF_HUB_CACHE = Path.home() / ".cache" / "huggingface" / "hub"
        cache = Path(HF_HUB_CACHE)
    snapshots = Path(cache).expanduser() / ("models--" + repo.replace("/", "--")) / "snapshots"
    rev = SUMMARY_MODEL_REVISIONS.get(repo)
    try:
        # .exists() follows the symlink to the blob, so an interrupted download doesn't count
        # The pinned summary models ship their weights as one model.safetensors (no
        # sharded *.safetensors index). HF links a file into the snapshot only once its blob is
        # complete, and config.json is the other file a load needs first.
        if rev is not None:
            return _snapshot_complete(snapshots / rev)
        return any(_snapshot_complete(snap) for snap in snapshots.iterdir())
    except OSError:
        return False


def _snapshot_complete(snap: Path) -> bool:
    return (snap / "model.safetensors").exists() and (snap / "config.json").exists()


# Summaries (transcribe/summary.py): the prompt every summary asks for, local and cloud alike. It
# names the six sections of the built-in template (transcribe/default_summary_template.md) in the
# same order; tests/test_summary_template.py keeps the two in step. Cloud summaries (opt-in,
# transcribe/summary_cloud.py) also need each provider's default model and the reasoning effort
# levels (OpenAI takes none..xhigh, Claude low..max).
SUMMARY_PROVIDERS = ("local", "openai", "anthropic", "claude-code", "codex", "grok")
# The last three run a signed-in coding CLI (transcribe/summary_cli.py) instead of an API key;
# these need one (in the keychain, see summary_cloud.get_key): Grok's is a Cursor key
KEY_PROVIDERS = ("openai", "anthropic", "grok")
DEFAULT_CLOUD_MODELS = {
    "openai": "gpt-6.1",
    "anthropic": "claude-opus-5-5",
    "claude-code": "opus",
    "codex": "gpt-6.1-sol",
    "grok": "grok-4.7-high",
}
REASONING_EFFORTS = ("none", "minimal", "low", "medium", "high", "xhigh", "max")
DEFAULT_REASONING_EFFORT = "xhigh"
DEFAULT_SUMMARY_PROMPT = (
    "Summarize this meeting using only the transcript. Include updates by person, explicit "
    "decisions, action items with owners and deadlines, unresolved questions, unclear "
    "transcription, and the kinds of personal data mentioned (never the details). Attach "
    "timestamps to decisions and actions. Preserve uncertainty. Never invent names, "
    "assignments, commitments, or explanations. Flag unclear transcription."
)


def resolve_cloud_model(provider: str, model: str = "") -> str:
    """The model a cloud summary uses: ``model``, or the provider's default when it is empty."""
    return model.strip() or DEFAULT_CLOUD_MODELS[provider]


@dataclass
class SummaryConfig:
    # Write summary.md (the template's sections: by default six, action items among them) after
    # each final transcript, with a local LLM (mlx-lm on Apple silicon, ONNX on the CPU elsewhere).
    # Off by default: it costs ~2.9-3.4 GB of peak RAM (2.9 GB measured on one machine) and a
    # one-time ~3.0 GB model download.
    enabled: bool = False
    rename_folder: bool = False  # include the meeting topic in its folder after summarizing
    model: str = DEFAULT_SUMMARY_MODEL  # pinned in transcribe/revisions.py, or a local path
    # Keep `model = QWEN_RESEARCH_SUMMARY_MODEL` (non-commercial licence). Without it, that
    # model is read as the old default that save() wrote to every config.toml, and replaced.
    accept_qwen_research_licence: bool = False
    max_tokens: int = 400  # longest generated answer (one section, one chunk's notes)
    # Per-language summary model, e.g. {he = "mlx-community/Qwen3.5-4B-MLX-4bit"}: a transcript
    # whose main language (most speech time) is listed is summarised by that model, all others
    # by `model`. {} = `model` for every language.
    language_models: dict[str, str] = field(default_factory=dict)
    # Local Markdown file that sets summary.md's sections (see transcribe/summary_template.py).
    # "" = the built-in six sections (transcribe/default_summary_template.md), for local and cloud.
    template: str = ""
    # Who writes the summary: "local" (the model above, on this computer) or a cloud provider,
    # "openai" (ChatGPT's API) or "anthropic" (Claude's API). A cloud summary sends the transcript
    # of its session to that provider; it never falls back to the local model.
    provider: str = "local"
    cloud_model: str = ""  # "" = DEFAULT_CLOUD_MODELS[provider]
    reasoning_effort: str = DEFAULT_REASONING_EFFORT  # cloud only, one of REASONING_EFFORTS
    prompt: str = DEFAULT_SUMMARY_PROMPT  # what every summary asks for, local and cloud
    # Set by load_config(migrate=True) for a one-time notice about the summary model (shown
    # by ui.common.Controller). Runtime only: not read from or saved to config.toml.
    notice: str | None = field(default=None, init=False, repr=False, compare=False)


@dataclass
class SearchConfig:
    # Rank transcript search by meaning as well as by words (a small local multilingual
    # model, downloaded once when switched on). Off by default; see semantic.py.
    semantic: bool = False


@dataclass
class ExportConfig:
    # Optional local TOML file that sets the DOCX/PDF title, sections, headings and a
    # header/footer line (see transcribe/export_template.py). "" = the default layout.
    template: str = ""


@dataclass
class Config:
    output_dir: Path = field(default_factory=lambda: DEFAULT_OUTPUT_DIR)
    autostart: bool = False
    # Keep ⌘⇧R available on macOS. Windows uses the owner's requested Ctrl+Shift+R (#5).
    hotkey: str = "<ctrl>+<shift>+r" if sys.platform == "win32" else "<ctrl>+<alt>+r"
    # Floating captions window while recording (needs transcription.live).
    live_captions: bool = True
    detection: DetectionConfig = field(default_factory=DetectionConfig)
    transcription: TranscriptionConfig = field(default_factory=TranscriptionConfig)
    summary: SummaryConfig = field(default_factory=SummaryConfig)
    search: SearchConfig = field(default_factory=SearchConfig)
    export: ExportConfig = field(default_factory=ExportConfig)

    def save(self, path: Path | None = None) -> None:
        # Resolve first: os.replace on a symlinked config.toml (dotfiles) would swap the link
        # for a regular file and leave the real one stale.
        path = (CONFIG_PATH if path is None else path).resolve()
        # A dir we create is private (0700); an existing one keeps its mode. The file itself
        # is 0600 on first write (mkstemp) and keeps the user's mode after that.
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        data = asdict(self)
        data["output_dir"] = str(self.output_dir)
        # Keep the user's own spelling of `languages` ("iw", unknown codes) unless the list
        # was changed since loading: load_config only normalises the in-memory copy.
        tr = self.transcription
        raw = getattr(tr, "_raw_languages", None)
        if raw is not None and normalize_languages(raw) == tr.languages:
            data["transcription"]["languages"] = raw
        # TOML has no null: unset (None) values are omitted. Only these sections have Optional
        # fields today; add any new section with an Optional field here.
        for section in ("detection", "transcription"):
            data[section] = {k: v for k, v in data[section].items() if v is not None}
        data["summary"].pop("notice", None)  # runtime only
        if data["summary"].get("prompt") == DEFAULT_SUMMARY_PROMPT:  # the default is not written
            data["summary"].pop("prompt")
        with _file_lock(path.with_name(f".{path.name}.lock")):  # shared with save_keys / CLI
            _write_atomic(path, tomli_w.dumps(data).encode())


def _build(cls, data: dict):
    known = {f.name for f in fields(cls) if f.init}
    return cls(**{k: v for k, v in data.items() if k in known})


def language_code(item) -> str:
    """One `languages` entry as written by the user, lowercased and alias-mapped ("iw" ->
    "he"). The result may still be an unknown code."""
    code = str(item).strip().lower()
    return LANGUAGE_ALIASES.get(code, code)


def normalize_languages(value) -> list[str]:
    """`transcription.languages` as clean Whisper codes: lowercased, aliases mapped
    ("iw" -> "he"), duplicates and unknown codes dropped (with a warning). A single string is
    accepted as a one-item list. `[]` stays `[]` (= any language)."""
    if isinstance(value, str):
        items = [value]
    elif isinstance(value, list | tuple):
        items = list(value)
    elif value is None:
        items = []
    else:
        log.warning("transcription.languages must be a list; using the defaults")
        return list(DEFAULT_LANGUAGES)
    out: list[str] = []
    for item in items:
        code = language_code(item)
        if code not in WHISPER_LANGUAGES:
            log.warning("ignoring unknown language %r in transcription.languages", item)
        elif code not in out:
            out.append(code)
    if items and not out:
        log.warning("no valid transcription.languages; using %s", ", ".join(DEFAULT_LANGUAGES))
        return list(DEFAULT_LANGUAGES)
    return out


def normalize_language_models(value, key: str = "transcription.language_models") -> dict[str, str]:
    """`transcription.language_models` (or `summary.language_models`, named by ``key``) with
    clean Whisper codes as keys ("iw" -> "he"). Unknown language codes and empty or non-string
    model names are dropped with a warning."""
    if not isinstance(value, dict):
        log.warning("%s must be a table; ignoring it", key)
        return {}
    out: dict[str, str] = {}
    for lang, model in value.items():
        code = language_code(lang)
        if code not in WHISPER_LANGUAGES:
            log.warning("ignoring unknown language %r in %s", lang, key)
        elif not isinstance(model, str) or not model.strip():
            log.warning("ignoring %s.%s: not a model name", key, lang)
        else:
            out[code] = model.strip()
    return out


def save_keys(path: Path | None, updates: dict[str, Any]) -> float:
    """Write only the dotted keys in ``updates`` ("transcription.languages": [...]) into
    config.toml, leaving every other key's value exactly as it is on disk (it may have been
    edited by hand since the app loaded it). A value of None removes the key (TOML has no
    null); a table left empty by that is removed too, and removing a key that isn't there
    changes nothing. Like every save, it drops TOML comments and rewrites the file in
    tomli_w's key order. ``path=None`` means CONFIG_PATH, read at call time. Returns the new
    file's mtime. Writers in this process and the CLI are serialized by a lock file; an
    editor saving in the same millisecond is not (it doesn't take it). Raises
    FileNotFoundError if there is no file yet, ValueError if it is not valid TOML or a key's
    parent is not a table."""
    path = (
        CONFIG_PATH if path is None else path
    ).resolve()  # a symlinked config.toml stays a symlink
    if not path.exists():  # don't create the lock file (or the dir) for a missing config
        raise FileNotFoundError(path)
    with _file_lock(path.with_name(f".{path.name}.lock")):  # the CLI is another process
        data = tomllib.loads(path.read_text(encoding="utf-8"))
        changed = False
        for dotted, value in updates.items():
            *parents, leaf = dotted.split(".")
            if value is None:
                changed |= _remove_key(data, parents, leaf)
                continue
            table = data
            for name in parents:
                table = table.setdefault(name, {})
                if not isinstance(table, dict):
                    raise ValueError(f"{name} in {path} is not a table")
            table[leaf] = value
            changed = True
        if not changed:  # only absent keys were removed: leave the file as it is
            return path.stat().st_mtime
        return _write_atomic(path, tomli_w.dumps(data).encode())


_TABLE_RE = re.compile(r"^\s*\[\[?\s*([^\]]+?)\s*\]\]?\s*(#.*)?$")


def set_string_line(path: Path | None, table: str, key: str, value: str) -> float:
    """Set ``key = "value"`` in ``[table]`` by rewriting only that one line, so a hand-edited
    config.toml keeps its comments and layout. Falls back to save_keys (which drops comments)
    when the line isn't a plain one-line string (or is missing). Returns the new mtime."""
    path = (CONFIG_PATH if path is None else path).resolve()
    if not path.exists():
        raise FileNotFoundError(path)
    line_re = re.compile(
        rf"^(\s*{re.escape(key)}\s*=\s*)(\"(?:[^\"\\]|\\.)*\"|'[^']*')(\s*(?:#.*)?)$"
    )
    with _file_lock(path.with_name(f".{path.name}.lock")):
        text = path.read_text(encoding="utf-8")
        lines = text.splitlines(keepends=True)
        current = None
        for i, line in enumerate(lines):
            body = line.rstrip("\r\n")
            if m := _TABLE_RE.match(body):
                current = m.group(1)
                continue
            if current == table and (m := line_re.match(body)):
                lines[i] = f"{m.group(1)}{json.dumps(value)}{m.group(3)}{line[len(body) :]}"
                new = "".join(lines)
                if tomllib.loads(new).get(table, {}).get(key) == value:  # it parsed as meant
                    return _write_atomic(path, new.encode())
                break
    return save_keys(path, {f"{table}.{key}": value})


LOCK_TIMEOUT = 10.0  # seconds a writer waits for the config lock before giving up
_LOCK_POLL = 0.05


class ConfigLockTimeout(OSError):
    """The config lock stayed held (a hung ``recandcc`` process?) past ``LOCK_TIMEOUT``.
    An OSError, so callers' "could not be written" handlers cover it."""


@contextlib.contextmanager
def _file_lock(lock_path: Path) -> Iterator[None]:
    """Hold an exclusive advisory lock on ``lock_path`` (a sidecar file that is never
    replaced), so read-modify-writes from the app and the CLI don't lose each other's keys.
    Waits at most ``LOCK_TIMEOUT``, then raises ConfigLockTimeout: a hung holder must not
    freeze the UI's settings saves forever."""
    with open(lock_path, "a+b") as f:
        deadline = time.monotonic() + LOCK_TIMEOUT
        if sys.platform == "win32":
            import msvcrt

            while True:
                try:
                    f.seek(0)
                    msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except OSError as e:
                    # A held lock is EACCES (or EDEADLK); anything else is a real error.
                    if e.errno not in (errno.EACCES, errno.EDEADLK):
                        raise
                    if time.monotonic() >= deadline:
                        raise ConfigLockTimeout(
                            f"{lock_path.name} is held by another process"
                        ) from e
                    time.sleep(_LOCK_POLL)
            try:
                yield
            finally:
                f.seek(0)
                msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            while True:
                try:
                    fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError as e:
                    if time.monotonic() >= deadline:
                        raise ConfigLockTimeout(
                            f"{lock_path.name} is held by another process"
                        ) from e
                    time.sleep(_LOCK_POLL)
            try:
                yield
            finally:
                fcntl.flock(f.fileno(), fcntl.LOCK_UN)


def _remove_key(data: dict, parents: list[str], leaf: str) -> bool:
    """Remove ``parents...leaf`` without creating tables; drop tables it leaves empty.
    Returns whether anything was removed."""
    chain = [data]
    for name in parents:
        table = chain[-1].get(name)
        if not isinstance(table, dict):
            return False  # no such table: nothing to remove
        chain.append(table)
    if leaf not in chain[-1]:
        return False
    del chain[-1][leaf]
    for i in reversed(range(len(parents))):  # innermost first
        if chain[i + 1]:
            break
        del chain[i][parents[i]]
    return True


def _write_atomic(path: Path, payload: bytes) -> float:
    """Replace ``path`` in one step, so a crash mid-write never leaves half a config. Returns
    the new file's mtime."""
    # A unique temp name per write: a fixed one let one writer's os.replace consume another's.
    fd, name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    tmp = Path(name)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
        try:
            os.chmod(tmp, path.stat().st_mode & 0o777)  # keep the user's file mode
        except OSError as e:
            log.debug("could not keep the file mode of %s (errno %s)", path.name, e.errno)
        mtime = tmp.stat().st_mtime  # os.replace keeps it
        _replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return mtime


def _replace(src: Path, dst: Path) -> None:
    """os.replace, retried briefly on Windows, where a reader that has the file open (an
    editor, antivirus, the app's own reload) makes it fail with PermissionError."""
    for delay in (0.05, 0.1, 0.2, 0.4):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if sys.platform != "win32":
                raise
            time.sleep(delay)
    os.replace(src, dst)


def save_languages(languages: list, path: Path | None = None) -> None:
    """Write only `transcription.languages` (see `save_keys`)."""
    save_keys(path, {"transcription.languages": list(languages)})


# Keys the native settings window may change: flat name -> dotted config key.
SETTINGS_KEYS = {
    "mode": "detection.mode",
    "output_dir": "output_dir",
    "languages": "transcription.languages",
    "keep_audio": "transcription.keep_audio",
    "speaker_names": "transcription.speaker_names",
    "live": "transcription.live",
    "live_captions": "live_captions",
    "model": "transcription.model",
}


def validate_settings(values, models: Collection[str] = ()) -> dict:
    """Check values sent by the settings window (untrusted JSON) and return them cleaned:
    ``mode`` as a Mode, ``output_dir`` as an expanded Path, ``languages`` normalised
    ([] = any language), ``model`` one of ``models`` (the pinned names the app offers), the
    rest as bools. Unknown names are ignored. Raises ValueError on a bad value."""
    if not isinstance(values, dict):
        raise ValueError("settings must be an object")
    out: dict = {}
    for name, value in values.items():
        if name not in SETTINGS_KEYS:
            continue
        if name == "mode":
            out[name] = Mode(value)
        elif name == "output_dir":
            if not isinstance(value, str) or not value.strip():
                raise ValueError("output_dir must be a folder path")
            out[name] = Path(value).expanduser()
            if not out[name].is_absolute():
                raise ValueError("output_dir must be an absolute path")
        elif name == "languages":
            if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
                raise ValueError("languages must be a list of codes")
            langs = list(dict.fromkeys(language_code(v) for v in value))  # [] = any language
            clean = normalize_languages(langs)
            if any(c not in WHISPER_LANGUAGES for c in langs) or len(clean) != len(langs):
                raise ValueError("languages: unknown language code")
            out[name] = clean
        elif name == "model":
            if not isinstance(value, str) or value not in models:
                raise ValueError("model: not one of the offered models")
            out[name] = value
        elif isinstance(value, bool):
            out[name] = value
        else:
            raise ValueError(f"{name} must be true or false")
    return out


def save_settings(updates: dict, path: Path | None = None) -> float:
    """Write validated settings (see validate_settings) into config.toml, keeping every other
    key as it is on disk (see `save_keys`). Returns the new file's mtime."""
    return save_keys(
        path,
        {
            SETTINGS_KEYS[name]: (
                value.value
                if isinstance(value, Mode)
                else (str(value) if isinstance(value, Path) else value)
            )
            for name, value in updates.items()
        },
    )


def _positive(v: object) -> bool:
    """A finite number above zero (not a bool)."""
    return not isinstance(v, bool) and isinstance(v, int | float) and math.isfinite(v) and v > 0


def load_config(path: Path | None = None, *, migrate: bool = False) -> Config:
    """Load config, creating a default file on first run. Unknown keys are ignored.

    ``migrate=True`` (only the app's startup load) also saves one-time setting migrations
    to the file and flags them for a notice; other loads (CLI commands, config reloads)
    apply them in memory only, so the app still shows the notice when it next starts."""
    path = CONFIG_PATH if path is None else path
    if not path.exists():
        cfg = Config()
        cfg.save(path)
        return cfg
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    det = _build(DetectionConfig, data.pop("detection", {}))
    det.mode = Mode(det.mode)
    det.app_modes = {k: Mode(v) for k, v in det.app_modes.items()}
    for key in ("outside_sensitivity", "inside_sensitivity"):
        v = getattr(det, key)
        if v is not None and (isinstance(v, bool) or not isinstance(v, int | float)):
            log.warning("config: [detection] %s must be a number 0-100; ignoring it", key)
            setattr(det, key, None)
    # Zero would start a room session the moment the mic opens: fall back to the defaults.
    bad = [key for key in ("room_speech_s", "room_window_s") if not _positive(getattr(det, key))]
    if bad:
        defaults = DetectionConfig()
        log.warning(
            "config: [detection] %s must be positive; using the default%s",
            " and ".join(f"{k} ({getattr(det, k)!r})" for k in bad),
            "s" if len(bad) > 1 else "",
        )
        for key in bad:
            setattr(det, key, getattr(defaults, key))
    # Could never trigger: say so. Clamped where it is used (the file keeps the value); with
    # an outside sensitivity the window widens instead.
    if det.outside_sensitivity is None and det.room_speech_s > det.room_window_s:
        log.warning(
            "room_speech_s (%s) is longer than room_window_s (%s); using %s",
            det.room_speech_s,
            det.room_window_s,
            det.room_window_s,
        )
    tr = _build(TranscriptionConfig, data.pop("transcription", {}))
    if not isinstance(tr.names_from_transcript, bool):
        log.warning("transcription.names_from_transcript must be true or false; using false")
        tr.names_from_transcript = False
    raw = tr.languages
    tr.languages = normalize_languages(raw)
    if tr.languages != raw:
        tr._raw_languages = raw  # type: ignore[attr-defined]  # written back by save()
    tr.language_models = normalize_language_models(tr.language_models)
    for code in tr.language_models:
        if tr.languages and code not in tr.languages:
            log.warning(
                "transcription.language_models.%s is unused: %s is not in transcription.languages",
                code,
                code,
            )
    summary = _build(SummaryConfig, data.pop("summary", {}))
    if not isinstance(summary.rename_folder, bool):
        log.warning("summary.rename_folder must be true or false; using false")
        summary.rename_folder = False
    summary.language_models = normalize_language_models(
        summary.language_models, "summary.language_models"
    )
    if not isinstance(summary.template, str):
        log.warning("summary.template must be a path string; ignoring it")
        summary.template = ""
    if summary.provider not in SUMMARY_PROVIDERS:
        log.warning("summary.provider must be one of %s; using local", ", ".join(SUMMARY_PROVIDERS))
        summary.provider = "local"
    if summary.reasoning_effort not in REASONING_EFFORTS:
        log.warning(
            "summary.reasoning_effort must be one of %s; using %s",
            ", ".join(REASONING_EFFORTS),
            DEFAULT_REASONING_EFFORT,
        )
        summary.reasoning_effort = DEFAULT_REASONING_EFFORT
    if not isinstance(summary.cloud_model, str):
        log.warning("summary.cloud_model must be a model name; using the default")
        summary.cloud_model = ""
    if not isinstance(summary.prompt, str) or not summary.prompt.strip():
        log.warning("summary.prompt must be non-empty text; using the default")
        summary.prompt = DEFAULT_SUMMARY_PROMPT
    _migrate_summary_model(summary, path, persist=migrate)
    search = _build(SearchConfig, data.pop("search", {}))
    if not isinstance(search.semantic, bool):  # "false" is a truthy string: never download on it
        log.warning("config: [search] semantic must be true or false; using false")
        search.semantic = False
    export = _build(ExportConfig, data.pop("export", {}))
    if not isinstance(export.template, str):
        log.warning("export.template must be a path string; ignoring it")
        export.template = ""
    cfg = _build(Config, data)
    cfg.search = search
    cfg.export = export
    cfg.output_dir = Path(cfg.output_dir).expanduser()
    cfg.detection, cfg.transcription, cfg.summary = det, tr, summary
    return cfg


def _migrate_summary_model(summary: SummaryConfig, path: Path, *, persist: bool) -> None:
    """Replace the older defaults with the current one. Config.save wrote whichever was the
    default into every config.toml, so an unchosen one reads as set: the 3B (non-commercial,
    unless its licence was accepted) and the Apache-2.0 1.5B. The 1.5B moves once: the move is
    recorded by a marker next to config.toml, and a 1.5B set by hand after that is kept, cached
    or not. Each older model is kept while it is on disk and the new default isn't, so an
    offline user's summaries keep working and nothing downloads the new default by surprise
    (a kept 1.5B writes no marker, so the move waits). Otherwise the switch applies in memory;
    with ``persist`` (the app's startup load) it is also written to config.toml (that key only),
    and with summaries on ``summary.notice`` is set for a one-time notice (ui.common.Controller):
    after the switch, or the first time a model is kept (remembered by a marker file next to
    config.toml)."""
    accepted = summary.accept_qwen_research_licence
    invalid = None
    if not isinstance(accepted, bool):  # e.g. "true" or 1: not consent, and say so
        invalid = SUMMARY_LICENCE_NOT_BOOL.format(kind=_toml_kind(accepted))
        log.warning("config: [summary] %s; using false", invalid)
        summary.accept_qwen_research_licence = False
    old = summary.model
    moved = path.with_name(PREVIOUS_MIGRATED_MARKER)
    if old == QWEN_RESEARCH_SUMMARY_MODEL:
        if summary.accept_qwen_research_licence:
            return
        kept_notice, marker_name = SUMMARY_MODEL_KEPT, SUMMARY_KEPT_MARKER
    elif old == PREVIOUS_DEFAULT_SUMMARY_MODEL:
        if moved.exists():  # moved once already: a 1.5B set by hand since then is the choice
            return
        kept_notice, marker_name = SUMMARY_MODEL_KEPT_PREVIOUS, PREVIOUS_KEPT_MARKER
    else:
        return
    if summary_model_on_disk(old) and not summary_model_on_disk(DEFAULT_SUMMARY_MODEL):
        log.info(
            "summary.model %s kept: it is on disk and %s is not; set summary.model to switch",
            old,
            DEFAULT_SUMMARY_MODEL,
        )
        marker = path.with_name(marker_name)
        if persist and summary.enabled and not marker.exists():
            try:
                marker.touch()
            except OSError as e:
                log.warning("could not write %s: %s", marker, type(e).__name__)
            summary.notice = kept_notice
        return
    log.info("summary.model %s (an older default) -> %s", old, DEFAULT_SUMMARY_MODEL)
    summary.model = DEFAULT_SUMMARY_MODEL
    if not persist:
        return
    if old == QWEN_RESEARCH_SUMMARY_MODEL and invalid is not None:  # they meant to keep the 3B
        summary.notice = f"{invalid}; {SUMMARY_MODEL_SWITCHED}"
    elif summary.enabled:
        summary.notice = (
            SUMMARY_MODEL_SWITCHED_PREVIOUS
            if old == PREVIOUS_DEFAULT_SUMMARY_MODEL
            else SUMMARY_MODEL_SWITCHED
        )
    try:
        set_string_line(path, "summary", "model", DEFAULT_SUMMARY_MODEL)  # keeps comments
    except (OSError, ValueError) as e:
        log.warning("could not write summary.model to %s: %s", path, type(e).__name__)
        return
    if old == PREVIOUS_DEFAULT_SUMMARY_MODEL:  # after the rewrite, so a failed one is retried
        try:
            moved.touch()
        except OSError as e:
            log.warning("could not write %s: %s", moved, type(e).__name__)


def _toml_kind(value: Any) -> str:
    if isinstance(value, str):
        return f"a string ({value!r})"
    if isinstance(value, int | float):
        return f"a number ({value!r})"
    return f"a {type(value).__name__}"
