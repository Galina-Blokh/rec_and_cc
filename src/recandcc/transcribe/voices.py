"""Voice profiles: speaker names remembered across sessions (opt-in, issue #1).

Voice data is biometric, so nothing here is stored unless
``transcription.speaker_names = true``, and all of it lives in the owner-only ``VOICES_DIR``
(app data, never inside ``output_dir``, which may be synced to a cloud drive):

- ``<VOICES_DIR>/<hash>.json``: one profile per name: the sum of the voice centroids it was
  named from (so a wrong one can be taken out again), their count and the embedding model.
- ``<VOICES_DIR>/sessions/<hash>.json``: each diarized session's speaker centroids (label ->
  unit vector) and its folder, so a speaker can be named after the fact without re-running
  diarization. ``prune_session_voices`` deletes them once that folder is gone.

``match_profiles`` names a new session's speakers: a cluster centroid takes a profile's name
if their cosine similarity is >= ``MATCH_SIMILARITY`` and beats the second-best profile by
``MATCH_MARGIN``; each name is used at most once per session. ``Me`` is never relabelled.
"""

from __future__ import annotations

import contextlib
import functools
import hashlib
import json
import logging
import os
import re
import threading
import time
import unicodedata
from collections.abc import Mapping
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path

import numpy as np
import platformdirs

from ..config import APP_NAME
from ..models import Segment, SessionInfo
from .diarize import EMBEDDING_MODEL
from .merge import ME, OTHERS
from .output import JSON_NAME, write_outputs

log = logging.getLogger("recandcc.transcribe.voices")

VOICES_DIR = Path(platformdirs.user_data_dir(APP_NAME, appauthor=False)) / "voices"
MODEL = EMBEDDING_MODEL.name  # centroids of another embedding model are not comparable
# Cosine similarity of a session's speaker centroid to a profile. Deliberately strict: a wrong
# name is worse than "Speaker N", and a match also needs a clear margin over the next profile.
# Synthetic eval (docs/EVALUATION.md): the same voice in a later session scores 0.92-0.96, a
# never-named one up to 0.68 (it took a name at 0.6). 0.75 is tuned on that one small
# synthetic run only (4 named voices, 2 strangers, studio TTS); a real microphone or codec
# scores lower, so re-tune it on the consented set (#1, #13).
MATCH_SIMILARITY = 0.75
MATCH_MARGIN = 0.1
REPLACE_TRIES = 5
NUMBERED = re.compile(r"speaker\s*\d+")  # labels the diarizer hands out itself


@dataclass(frozen=True)
class Profile:
    name: str
    centroid: np.ndarray  # unit vector
    count: int  # how many sessions' speakers it is the mean of
    updated_at: str = ""
    total: np.ndarray | None = None  # sum of those centroids, so one can be taken out again


def _unit(v) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64).ravel()
    return v / max(float(np.linalg.norm(v)), 1e-9)


def _norm(text: str) -> str:
    return unicodedata.normalize("NFC", text).strip()


def _key(text: str) -> str:
    return _norm(text).casefold()


def check_name(name: str) -> str:
    """The normalised name, or ValueError if it can't be a speaker name."""
    name = _norm(name)
    if not name or any(unicodedata.category(ch).startswith("C") for ch in name):
        raise ValueError("a name must be non-empty text without control characters or newlines")
    if "**" in name or _key(name) in {_key(ME), _key(OTHERS)} or NUMBERED.fullmatch(_key(name)):
        raise ValueError(f"{name!r} is reserved (Me, Others, Speaker N) or breaks the markdown")
    return name


# Every change of the voice store holds LOCK (re-entrant: name_speaker calls the others), so
# "Forget all voices" can't interleave with a naming or a diarization. `delete_all_profiles`
# also bumps the generation: a write that began before it (`since=`) is dropped.
LOCK = threading.RLock()
# Held by name_speaker for its whole run, before LOCK; "forget all" never takes it, so a slow
# transcript folder (cloud sync) can't stall a forget or the diarizer's voice writes.
NAMING_LOCK = threading.Lock()
GENERATION_FILE = "generation"  # in the voices folder: shared with the CLI and other processes
LOCK_FILE = "lock"


def forget_generation(voices_dir: Path | None = None) -> int:
    """Changes every time all voices are deleted, by this process or another (the CLI);
    see ``write_session_voices(since=)``."""
    try:
        return int(json.loads((_dir(voices_dir) / GENERATION_FILE).read_text("utf-8"))["n"])
    except (OSError, ValueError, KeyError, TypeError):
        return 0


_held = threading.local()  # per thread: voices folder -> lock depth (re-entrant)
LOCK_WAIT_S = 60.0  # Windows: how long to wait for another process before giving up


def _depth(d: Path) -> int:
    return getattr(_held, "depths", {}).get(str(d), 0)


def _set_depth(d: Path, n: int) -> None:
    if not hasattr(_held, "depths"):
        _held.depths = {}
    _held.depths[str(d)] = n


def _lock_windows(f) -> None:
    """msvcrt.LK_LOCK gives up after ~10 s: poll LK_NBLCK with a backoff up to LOCK_WAIT_S."""
    import msvcrt

    deadline, pause = time.monotonic() + LOCK_WAIT_S, 0.02
    while True:
        try:
            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)  # pyright: ignore[reportAttributeAccessIssue] - Windows only
            return
        except OSError:
            if time.monotonic() >= deadline:
                raise OSError("the voice data is in use by another process; try again") from None
            time.sleep(pause)
            pause = min(pause * 2, 0.5)


def _lock_posix(f) -> None:
    """flock with a deadline (LOCK_WAIT_S), like Windows: a stuck CLI must not wedge the app."""
    if os.name == "nt":
        raise RuntimeError("POSIX file locking is unavailable on Windows")
    import fcntl

    deadline, pause = time.monotonic() + LOCK_WAIT_S, 0.02
    while True:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return
        except OSError:
            if time.monotonic() >= deadline:
                raise OSError("the voice data is in use by another process; try again") from None
            time.sleep(pause)
            pause = min(pause * 2, 0.5)


def _gave_up(d: Path) -> bool:
    return str(d) in getattr(_held, "gave_up", set())


def _open_lock(path: Path):
    """The lock file, owner-only (an existing one is tightened where fchmod exists)."""
    fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
    try:
        fchmod = getattr(os, "fchmod", None)
        if fchmod is not None:
            with contextlib.suppress(OSError):
                fchmod(fd, 0o600)
        return os.fdopen(fd, "a+b")
    except BaseException:
        os.close(fd)
        raise


@contextlib.contextmanager
def _file_lock(voices_dir: Path | None = None):
    """Exclusive lock on the voices folder across processes and threads, taken by every
    change of the voice store. Re-entrant per thread and folder: a second handle on the same
    file would block this very thread. The OS lock (one handle per holder, so it excludes the
    other threads of this process too) is polled *before* LOCK is taken: a thread waiting
    for another process never blocks this process's other voice operations."""
    d = _dir(voices_dir)
    if _depth(d):  # this thread holds it already
        _set_depth(d, _depth(d) + 1)
        try:
            yield
        finally:
            _set_depth(d, _depth(d) - 1)
        return
    if _gave_up(d):  # inside store_lock_best_effort that already waited: never wait twice
        raise OSError("the voice data is in use by another process; try again")
    d.mkdir(parents=True, exist_ok=True, mode=0o700)
    with _open_lock(d / LOCK_FILE) as f:
        if os.name == "nt":
            _lock_windows(f)
        else:
            _lock_posix(f)
        try:
            with LOCK:
                _set_depth(d, 1)
                try:
                    yield
                finally:
                    _set_depth(d, 0)
        finally:
            if os.name == "nt":
                import msvcrt

                f.seek(0)
                msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
            # POSIX: closing the file releases the flock


store_lock = _file_lock  # for callers that must act on the store atomically


@contextlib.contextmanager
def store_lock_best_effort(voices_dir: Path | None = None):
    """``store_lock``, but when another process holds it for longer than ``LOCK_WAIT_S``,
    carry on without it (finalizing a transcript must not hang): yields whether it is held.
    Without it, every voice operation inside fails at once with OSError instead of waiting
    again, so the whole block never waits longer than one ``LOCK_WAIT_S``."""
    d = _dir(voices_dir)
    with contextlib.ExitStack() as stack:
        try:
            stack.enter_context(_file_lock(voices_dir))
        except OSError:
            log.warning("the voice store is busy; continuing without voice data")
            if not hasattr(_held, "gave_up"):
                _held.gave_up = set()
            _held.gave_up.add(str(d))
            stack.callback(_held.gave_up.discard, str(d))
            yield False
            return
        yield True


def profiles_if_current(since: int | None, voices_dir: Path | None = None) -> list[Profile]:
    """The profiles, or none when all voices were deleted since generation `since`."""
    with _file_lock(voices_dir):
        if since is not None and since != forget_generation(voices_dir):
            return []
        return load_profiles(voices_dir)


def _locked(fn):
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        with _file_lock():
            return fn(*args, **kwargs)

    return wrapper


def _dir(voices_dir: Path | None) -> Path:
    return Path(voices_dir) if voices_dir is not None else VOICES_DIR


def _hashed(folder: Path, text: str) -> Path:
    return folder / f"{hashlib.sha256(text.encode()).hexdigest()[:16]}.json"  # any text is safe


def _write_private(path: Path, data: dict) -> None:
    """Atomic write of an owner-only (0600) JSON file in an owner-only (0700) folder."""
    nested = path.parent.name == "sessions"
    for d in [path.parent.parent, path.parent] if nested else [path.parent]:
        d.mkdir(parents=True, exist_ok=True, mode=0o700)
        if os.name != "nt":
            d.chmod(0o700)  # mkdir's mode is filtered by the umask
    # unique per process and thread (the app and the CLI may both write), like SessionInfo
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    _retry(lambda: tmp.unlink(missing_ok=True))  # a stale one may have other permissions
    try:
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False)
            f.flush()
            os.fsync(f.fileno())  # the new file is complete before it replaces the old one
        _retry(lambda: os.replace(tmp, path))
    finally:
        tmp.unlink(missing_ok=True)


def _retry(op) -> None:
    """Run `op`, retrying a PermissionError (Windows: antivirus or a reader holds the file)."""
    for attempt in range(REPLACE_TRIES):
        try:
            op()
            return
        except PermissionError:
            if attempt + 1 == REPLACE_TRIES:
                raise
            time.sleep(0.05 * (attempt + 1))


def _vector(c) -> list[float]:
    return [round(float(x), 6) for x in _unit(c)]


# --------------------------------------------------------------------------- profiles store
def load_profiles(voices_dir: Path | None = None) -> list[Profile]:
    """Profiles of the current embedding model and forget generation, sorted by name;
    unreadable files are skipped (logged by file name)."""
    d = _dir(voices_dir)
    out = []
    gen = forget_generation(voices_dir) if d.is_dir() else 0
    for f in sorted(d.glob("*.json")) if d.is_dir() else []:
        try:
            data = json.loads(f.read_text(encoding="utf-8"))
            # a profile from before a "forget all" that could not be deleted never matches
            if data.get("model") == MODEL and data.get("generation", 0) == gen:
                count = int(data["count"])
                if "sum" in data:
                    total = np.asarray(data["sum"], dtype=np.float64)
                else:  # written before sums were stored: its mean stands for every session
                    total = _unit(data["centroid"]) * count
                out.append(Profile(data["name"], _unit(total), count, data["updated"], total))
        except (OSError, ValueError, KeyError, TypeError):
            log.warning("skipping unreadable voice profile %s", f.name)
    return sorted(out, key=lambda p: _key(p.name))


@_locked
def save_profile(name: str, centroid, voices_dir: Path | None = None) -> Profile:
    """Fold `centroid` into the profile of `name` (created if new): the mean of all of them."""
    profile = _fold(name, centroid, +1, voices_dir)
    if profile is None:  # unreachable: adding never empties a profile
        raise RuntimeError("voice profile vanished")
    return profile


def _fold(name: str, centroid, sign: int, voices_dir: Path | None) -> Profile | None:
    """Add (+1) or take out (-1) one centroid; deletes the profile when nothing is left."""
    name = check_name(name)
    path = _hashed(_dir(voices_dir), _key(name))
    old = next((p for p in load_profiles(voices_dir) if _key(p.name) == _key(name)), None)
    c = _unit(centroid)
    total, count = np.zeros_like(c), 0
    if old is not None and old.total is not None:
        if old.total.shape != c.shape:  # another kind of vector: never mix or reset them
            raise ValueError(f"the voice doesn't fit the profile of {name!r}")
        total, count = old.total, old.count
    elif sign < 0:
        return None  # nothing to take out of
    total, count = total + sign * c, count + sign
    if count <= 0:
        path.unlink(missing_ok=True)
        return None
    now = datetime.now().isoformat(timespec="seconds")
    data = {
        "name": name,
        "model": MODEL,
        "count": count,
        "updated": now,
        "generation": forget_generation(voices_dir),
    }
    _write_private(path, {**data, "sum": [round(float(x), 6) for x in total]})
    return Profile(name, _unit(total), count, now, total)


@_locked
def delete_profile(name: str, voices_dir: Path | None = None) -> bool:
    """Delete the profile of `name` and every session's centroid labelled `name` or folded
    into it, so the voice can't come back from a session."""
    path = _hashed(_dir(voices_dir), _key(name))
    existed = path.exists()
    path.unlink(missing_ok=True)
    for f in _session_files(voices_dir):
        try:
            data = json.loads(f.read_text(encoding="utf-8"))
            speakers = data.get("speakers", {})
            keep = {
                lbl: v
                for lbl, v in speakers.items()
                if _key(name) not in (_key(lbl), _key(v.get("profile") or ""))
            }
            if len(keep) != len(speakers):
                existed = True
                _write_private(f, {**data, "speakers": keep})
        except (OSError, ValueError, AttributeError):
            log.warning("could not clean session voices %s", f.name)
    return existed


def delete_all_profiles(voices_dir: Path | None = None) -> int:
    """Every profile, every session's speaker voices and any temp file left by a crash
    (they hold voice data too); returns the number of profiles. Keeps deleting after a
    failure and raises OSError at the end if something is left."""
    d = _dir(voices_dir)
    with _file_lock(voices_dir):
        _write_private(d / GENERATION_FILE, {"n": forget_generation(voices_dir) + 1})
        profiles = list(d.glob("*.json"))
        stale = [*d.glob(".*.tmp"), *d.glob("sessions/.*.tmp")]
        left = 0
        for f in [*profiles, *_session_files(voices_dir), *stale]:
            try:
                _retry(lambda f=f: f.unlink(missing_ok=True))
            except OSError:
                left += 1
        if left:
            raise OSError(f"{left} voice file(s) could not be deleted")
        return len(profiles)


def forget_all(voices_dir: Path | None = None) -> int:
    """``delete_all_profiles`` after any naming or finalize of this process has finished
    (``NAMING_LOCK``): the forget comes last, so no remembered name lands in a transcript
    after it. Other processes are covered by the generation checks before every write."""
    with NAMING_LOCK:
        return delete_all_profiles(voices_dir)


# --------------------------------------------------------------------------- matching
def match_profiles(
    centroids: Mapping[int, np.ndarray],
    profiles: list[Profile],
    min_similarity: float = MATCH_SIMILARITY,
    margin: float = MATCH_MARGIN,
) -> dict[int, str]:
    """Speaker id -> profile name for the clusters that match one profile clearly."""
    candidates = []
    for k, c in centroids.items():
        c = _unit(c)
        sims = sorted(
            ((float(c @ p.centroid), p.name) for p in profiles if p.centroid.shape == c.shape),
            reverse=True,
        )
        if not sims:
            continue
        second = sims[1][0] if len(sims) > 1 else -1.0
        if sims[0][0] >= min_similarity and sims[0][0] - second >= margin:
            candidates.append((sims[0][0], k, sims[0][1]))
    names: dict[int, str] = {}
    for _, k, name in sorted(candidates, reverse=True):  # the closest cluster gets the name
        if _key(name) not in {_key(n) for n in names.values()}:
            names[k] = name
    return names


# --------------------------------------------------------------------------- sessions
def _session_path(session_id: str, voices_dir: Path | None) -> Path:
    return _hashed(_dir(voices_dir) / "sessions", session_id)


def _session_files(voices_dir: Path | None) -> list[Path]:
    d = _dir(voices_dir) / "sessions"
    return sorted(d.glob("*.json")) if d.is_dir() else []


def _deleted(directory: Path, session_id: str | None = None) -> bool:
    """True only if `directory` is surely deleted: its parent (the day folder) or, when that
    is gone too, the parent's parent (output_dir) can be listed and lacks it. An unmounted
    drive, an offline share or a permission error is never taken for a deletion."""
    for parent, child in ((directory.parent, directory.name), (directory.parent.parent, None)):
        try:
            names = os.listdir(parent)
        except OSError:
            continue
        if (child or directory.parent.name) in names:
            return False
        if child and isinstance(session_id, str):
            try:
                SessionInfo.locate(directory, session_id)
            except FileNotFoundError:
                pass
            except (OSError, ValueError, KeyError, TypeError):
                return False  # an ambiguous or unavailable folder may contain this session
            else:
                return False
        return True
    return False


def prune_session_voices(voices_dir: Path | None = None) -> int:
    """Delete the voices of sessions whose folder was deleted; returns how many. Files that
    can't be read or name no folder (written before folders were stored) are kept."""
    n = 0
    for f in _session_files(voices_dir):
        try:
            data = json.loads(f.read_text(encoding="utf-8"))
            directory = data.get("directory")
            # the folder check may walk a slow (cloud) tree: no lock for it, only the unlink
            if (
                isinstance(directory, str)
                and directory
                and _deleted(Path(directory), data.get("session_id"))
            ):
                with _file_lock(voices_dir):
                    f.unlink(missing_ok=True)
                n += 1
        except (OSError, ValueError, AttributeError):
            log.warning("could not check session voices %s", f.name)
    if n:
        log.info("deleted the voices of %d deleted session(s)", n)
    return n


def write_session_voices(
    session: SessionInfo,
    speakers: Mapping[str, np.ndarray],
    folded: Mapping[str, str] | None = None,
    voices_dir: Path | None = None,
    since: int | None = None,
) -> None:
    """Save a session's label -> centroid. `folded`: label -> the profile it was already
    added to (so naming it again doesn't count the same session twice). `since`: the
    ``forget_generation()`` when the work began; if all voices were deleted since, nothing
    is written."""
    directory = _folder(session)  # outside the lock: it may touch a slow (cloud) folder
    with _file_lock(voices_dir):  # check and write together: a forget can't land between
        if since is None or since == forget_generation(voices_dir):
            _store_session_voices(session, directory, speakers, folded, voices_dir)


def _folder(session: SessionInfo) -> str:
    return str(Path(session.directory).resolve())  # to prune deleted sessions


def _store_session_voices(
    session: SessionInfo,
    directory: str,
    speakers: Mapping[str, np.ndarray],
    folded: Mapping[str, str] | None,
    voices_dir: Path | None,
) -> None:
    folded = folded or {}
    entries = {
        label: {"centroid": _vector(c), "profile": folded.get(label)}
        for label, c in speakers.items()
    }
    data = {
        "version": 1,
        "session_id": session.id,
        "directory": directory,
        "model": MODEL,
        "generation": forget_generation(voices_dir),
        "speakers": entries,
    }
    _write_private(_session_path(session.id, voices_dir), data)


def _names_path(session_id: str, voices_dir: Path | None) -> Path:
    h = hashlib.sha256(session_id.encode()).hexdigest()[:16]
    return _dir(voices_dir) / "sessions" / f"{h}.names.json"


def write_session_names(
    session: SessionInfo,
    names: list[str],
    voices_dir: Path | None = None,
    since: int | None = None,
) -> bool:
    """Keep the participant names a call app showed during `session` in the owner-only store
    (never in the session folder, which may sync to a cloud). Like the session's voices it is
    pruned when the folder is deleted and removed by `voices delete --all`. `since`: the
    ``forget_generation()`` when the session began; if all voices were deleted since, nothing
    is written. Returns whether the names were kept."""
    directory = _folder(session)  # outside the lock: it may touch a slow (cloud) folder
    with _file_lock(voices_dir):
        if since is not None and since != forget_generation(voices_dir):
            return False
        data = {
            "version": 1,
            "session_id": session.id,
            "directory": directory,
            "generation": forget_generation(voices_dir),
            "participants": [str(n) for n in names],
        }
        _write_private(_names_path(session.id, voices_dir), data)
        return True


def read_session_names(session_id: str, voices_dir: Path | None = None) -> list[str]:
    path = _names_path(session_id, voices_dir)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("generation", 0) != forget_generation(voices_dir):
            return []  # left over by a "forget all" that could not delete it
        return [str(n) for n in data.get("participants", [])]
    except (OSError, ValueError, AttributeError):
        return []


def delete_session_names(session_id: str, voices_dir: Path | None = None) -> None:
    _names_path(session_id, voices_dir).unlink(missing_ok=True)


def read_session_voices(session_id: str, voices_dir: Path | None = None) -> dict[str, dict]:
    """label -> {"centroid": unit vector, "profile": name | None}; {} if none are stored."""
    path = _session_path(session_id, voices_dir)
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("model") != MODEL or data.get("generation", 0) != forget_generation(voices_dir):
        return {}  # another model, or left over by a "forget all" that could not delete it
    return {
        label: {"centroid": _unit(v["centroid"]), "profile": v.get("profile")}
        for label, v in data.get("speakers", {}).items()
    }


@_locked
def delete_session_voices(session_id: str, voices_dir: Path | None = None) -> None:
    _session_path(session_id, voices_dir).unlink(missing_ok=True)


def has_user_names(directory: Path) -> bool:
    """True if the transcript on disk has a speaker that is not Me, Others or `Speaker N`:
    a name the user gave, which a late relabel must not overwrite."""
    try:
        data = json.loads((Path(directory) / JSON_NAME).read_text(encoding="utf-8"))
        labels = {s["speaker"] for s in data.get("segments", [])}
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return False
    return any(lbl not in (ME, OTHERS) and not re.fullmatch(r"Speaker \d+", lbl) for lbl in labels)


def session_speakers(directory: Path, lines: int = 2) -> list[tuple[str, list[str]]]:
    """Each label except Me with its first `lines` texts, in order of first appearance."""
    data = json.loads((Path(directory) / JSON_NAME).read_text(encoding="utf-8"))
    out: dict[str, list[str]] = {}
    for s in data.get("segments", []):
        if s["speaker"] != ME and len(texts := out.setdefault(s["speaker"], [])) < lines:
            texts.append(s["text"].strip())
    return list(out.items())


def name_speaker(directory: Path, label: str, name: str, voices_dir: Path | None = None) -> Profile:
    """Save `label`'s voice of the session in `directory` as `name` and rewrite its transcript
    files with the name. Labels and names compare case-insensitively. Raises ValueError when
    that is not possible."""
    with NAMING_LOCK:  # one renaming at a time: each rewrites the whole transcript
        return _name_speaker(SessionInfo.locate(directory), label, check_name(name), voices_dir)


def _name_speaker(directory: Path, label: str, name: str, voices_dir: Path | None) -> Profile:
    session = SessionInfo.load(directory)
    data = json.loads((directory / JSON_NAME).read_text(encoding="utf-8"))
    segments = [Segment(**s) for s in data["segments"]]
    session_id = session.id
    found = next((s.speaker for s in segments if _key(s.speaker) == _key(label)), None)
    done = False  # the transcript already says `name` (a kill hit between its two steps)
    if found is None:
        held = [k for k in read_session_voices(session_id, voices_dir) if _key(k) == _key(label)]
        if held and any(_key(s.speaker) == _key(name) for s in segments):
            found, done = held[0], True
        else:
            raise ValueError("no such speaker in this transcript; see `recandcc speakers`")
    label = found
    if label == ME:
        raise ValueError(f'"{ME}" is your microphone track and is never renamed')
    if not done and any(_key(s.speaker) == _key(name) and s.speaker != label for s in segments):
        raise ValueError(f"{name!r} is already another speaker of this session")

    def locate():  # the stored voice of `label` (or, on a retry, already of `name`)
        stored = read_session_voices(session_id, voices_dir)
        folded_as = {k: _key(v["profile"] or "") for k, v in stored.items()}
        found = [k for k in stored if _key(k) == _key(label)] or [
            k for k in stored if _key(k) == _key(name) == folded_as[k]
        ]
        if not found:
            raise ValueError(
                f"no voice data for {label!r} (speaker_names was off when this session was "
                "transcribed, or its voices were deleted)"
            )
        return stored, folded_as, found[0]

    since = forget_generation(voices_dir)
    with _file_lock(voices_dir):  # fail early, before touching the transcript
        before = locate()[0]
    # The transcript goes first: if it can't be written (cloud folder, Windows lock) nothing
    # in the voice store has changed and the speaker is still nameable.
    renamed = label != name and not done
    snapshot: dict[Path, dict | None] = {}  # profile files before the store step
    try:
        if renamed:  # inside the try: a partial write (md, json done, srt failed) is reverted too
            named = [replace(s, speaker=name) if s.speaker == label else s for s in segments]
            write_outputs(session, named, data["duration"], data["model"])
        with _file_lock(voices_dir):  # the voice store only
            stored, folded_as, key = locate()  # again: another process may have deleted it
            entry, previous = stored[key], folded_as[key]
            known = {_key(p.name): p for p in load_profiles(voices_dir)}
            voices = {name if k == key else k: v for k, v in stored.items()}
            # Mark this session as folded into `name` first: a failure below can then leave
            # the profile one session short, but never count this session twice.
            write_session_voices(
                session,
                {lbl: v["centroid"] for lbl, v in voices.items()},
                {lbl: v["profile"] for lbl, v in voices.items() if v["profile"]} | {name: name},
                voices_dir,
            )
            profile = known.get(_key(name))
            if previous != _key(name) or profile is None:
                for k in {previous, _key(name)} - {""}:
                    path = _hashed(_dir(voices_dir), k)
                    try:
                        snapshot[path] = json.loads(path.read_text(encoding="utf-8"))
                    except (OSError, ValueError):
                        snapshot[path] = None
                profile = save_profile(name, entry["centroid"], voices_dir)  # Bob first,
                if previous and previous != _key(name) and previous in known:
                    _fold(
                        known[previous].name, entry["centroid"], -1, voices_dir
                    )  # then out of Anna
    except Exception:
        # Keep transcript and store consistent: the old label back, the speaker nameable again.
        try:
            if renamed:
                write_outputs(session, segments, data["duration"], data["model"])
            with _file_lock(voices_dir):
                if since == forget_generation(voices_dir):  # else forget wins: restore nothing
                    for path, old in snapshot.items():
                        if old is None:
                            path.unlink(missing_ok=True)
                        else:
                            _write_private(path, old)
            write_session_voices(
                session,
                {lbl: v["centroid"] for lbl, v in before.items()},
                {lbl: v["profile"] for lbl, v in before.items() if v["profile"]},
                voices_dir,
                since,  # all voices forgotten meanwhile: forget wins, nothing is written
            )
        except Exception:
            log.warning("could not restore the state of session %s", session_id)
        raise
    log.info("named a speaker of session %s (profile of %d sessions)", session.id, profile.count)
    return profile


__all__ = [
    "LOCK",
    "forget_generation",
    "store_lock",
    "store_lock_best_effort",
    "has_user_names",
    "profiles_if_current",
    "MATCH_MARGIN",
    "NAMING_LOCK",
    "MATCH_SIMILARITY",
    "VOICES_DIR",
    "Profile",
    "check_name",
    "delete_all_profiles",
    "forget_all",
    "delete_profile",
    "delete_session_names",
    "delete_session_voices",
    "load_profiles",
    "match_profiles",
    "name_speaker",
    "prune_session_voices",
    "read_session_names",
    "read_session_voices",
    "save_profile",
    "session_speakers",
    "write_session_names",
    "write_session_voices",
]
