"""Opt-in, no-replace move of a finished recording. All work is on the summary worker."""

from __future__ import annotations

import contextlib
import ctypes
import logging
import os
import sys
import time
from pathlib import Path

from ..config import Config
from ..models import SessionInfo, recording_lock_held, still_writing
from .summary_topic import words

log = logging.getLogger(__name__)


def _move(source: Path, target: Path) -> None:
    if sys.platform == "win32":
        os.rename(source, target)  # Windows never replaces an existing destination
    else:
        import fcntl

        # A single exclusive rename on macOS; POSIX rename() could replace an empty folder.
        libc = ctypes.CDLL(None, use_errno=True)
        rename = libc.renameatx_np
        rename.argtypes = [ctypes.c_int, ctypes.c_char_p] * 2 + [ctypes.c_uint]
        rename.restype = ctypes.c_int
        fd = os.open(source.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)  # no other process rewriting its files
            if rename(fd, os.fsencode(source.name), fd, os.fsencode(target.name), 4):
                code = ctypes.get_errno()
                raise OSError(code, os.strerror(code))
        finally:
            os.close(fd)


def _target(directory: Path, info: SessionInfo, topic: str, number: int) -> Path | None:
    owner = bool(info.title and info.title.strip())
    tokens = words(info.title or "") if owner else topic.split("-") if topic else []
    name = f"{info.started_at:%Y-%m-%d_%H%M}_"
    suffix = "" if number == 1 else f"-{number}"
    while len(tokens) >= (1 if owner else 2):
        slug = "-".join(tokens)
        candidate = directory.with_name(name + slug + suffix)
        if len(slug.encode()) <= 64 and (
            sys.platform != "win32"
            or len(str(candidate.absolute()).encode("utf-16-le")) // 2 + 60 < 260
        ):
            return candidate
        tokens.pop()
    return None


def _eligible(d: Path, cfg: Config, info: SessionInfo) -> bool:
    day = d.parent
    if not cfg.summary.rename_folder or day.parent.resolve() != cfg.output_dir.resolve():
        return False
    if (
        info.id != f"{day.name}_{d.name}"
        or day.name != info.started_at.strftime("%Y-%m-%d")
        or not d.name.startswith(info.started_at.strftime("%H%M%S_"))
        or info.ended_at is None
        or not info.transcribed
    ):
        return False
    if still_writing(d) or recording_lock_held(d):
        return False
    # An on-disk writing marker may belong to a separate recording CLI process.
    if any((d / marker).exists() for marker in (info.DISCARD_MARKER, info.WRITING_MARKER)):
        return False
    try:
        return (
            time.time() - (d / info.LABELS_PENDING_MARKER).stat().st_mtime
            > info.LABELS_PENDING_MAX_S
        )
    except FileNotFoundError:
        return True


def after_summary(directory: Path, cfg: Config, topic: str) -> Path:
    if sys.platform not in ("darwin", "win32") or not cfg.summary.rename_folder:
        return directory
    from .voices import NAMING_LOCK

    number, busy = 1, 0
    reason = "collision limit"
    while number <= 100:
        try:
            with NAMING_LOCK, SessionInfo.metadata_lock:
                meta = directory / SessionInfo.FILENAME
                if any(
                    p.is_symlink() or p.is_junction() for p in (directory.parent, directory, meta)
                ):
                    return directory
                info = SessionInfo.load(directory)
                if not _eligible(directory, cfg, info):
                    return directory
                target = _target(directory, info, topic, number)
                if target is None:
                    return directory
                _move(directory, target)
            # The stable id still records the original folder if writing metadata fails.
            with contextlib.suppress(OSError, KeyError, TypeError, ValueError):
                SessionInfo.record_directory(target, info.id)
            return target
        except FileExistsError:
            number += 1
        except PermissionError:
            reason = "PermissionError"
            if sys.platform != "win32" or busy >= 4:
                break
            busy += 1
            time.sleep(0.05 * busy)
        except FileNotFoundError:
            try:
                return SessionInfo.locate(directory)
            except (OSError, ValueError):
                break
        except (OSError, KeyError, TypeError, ValueError, AttributeError) as e:
            reason = type(e).__name__
            break
    log.info("finished meeting kept its previous folder (%s)", reason)
    return directory
