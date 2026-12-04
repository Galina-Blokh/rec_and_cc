"""Local, crash-released proof of work in a recording folder. No meeting content is stored."""

from __future__ import annotations

import contextlib
import errno
import logging
import os
import stat
import sys
import threading
import time
import uuid
from collections.abc import Iterator
from pathlib import Path
from typing import BinaryIO

log = logging.getLogger(__name__)
WRITING, LABELS, TRANSCRIBING, RECORDING = (
    ".writing",
    ".labels-pending",
    ".transcribing",
    ".record-job",
)
KINDS = (WRITING, LABELS, TRANSCRIBING, RECORDING)
_PREFIXES = tuple(kind + "." for kind in KINDS)
_active: dict[Path, set[Claim]] = {}
_guard = threading.Lock()


def _regular(path: Path, flags: int) -> BinaryIO:
    fd = os.open(path, flags | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0), 0o600)
    stream = os.fdopen(fd, "r+b", buffering=0)
    try:
        seen = path.lstat()
        if not (
            stat.S_ISREG(seen.st_mode)
            and seen.st_ino
            and seen.st_nlink == 1
            and not getattr(seen, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
            and os.path.samestat(os.fstat(fd), seen)
        ):
            raise OSError("unverified worker file")
    except BaseException:
        stream.close()
        raise
    return stream


def _lock(stream: BinaryIO) -> bool:
    try:
        if sys.platform == "win32":
            import msvcrt

            stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except OSError as exc:
        if exc.errno not in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
            raise
        return False


def _private(folder: Path) -> Path:
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    if folder.is_symlink() or folder.is_junction():
        raise OSError("linked worker directory")
    return folder


@contextlib.contextmanager
def transition(*, wait: bool = False) -> Iterator[None]:
    """Serialize eligible producer registration with the short cross-process rename."""
    from .config import CONFIG_DIR

    path = _private(CONFIG_DIR) / "worker-transition.lock"
    with _regular(path, os.O_CREAT) as stream:
        deadline = time.monotonic() + (1.0 if wait else 0)
        while not _lock(stream):
            if time.monotonic() >= deadline:
                raise BlockingIOError("meeting transition in progress")
            time.sleep(0.025)
        if not os.path.samestat(os.fstat(stream.fileno()), path.lstat()):
            raise BlockingIOError("meeting transition changed")
        yield


def _receipt(token: str) -> Path:
    from .config import WORKER_CACHE_DIR

    return _private(WORKER_CACHE_DIR) / token


def _identity(directory: Path) -> bytes:
    info = directory.stat(follow_symlinks=False)
    if not info.st_ino:
        raise OSError("unverified meeting directory")
    return f"{info.st_dev} {info.st_ino}".encode("ascii")


class Claim:
    """One job's public marker and local receipt. Create and close off audio callbacks."""

    def __init__(self, directory: Path, kind: str):
        self.directory = Path(os.path.abspath(directory))
        self.marker = self.directory / (kind + "." + uuid.uuid4().hex)
        self.receipt: Path | None = None
        self.stream: BinaryIO | None = None
        self.published = False
        self._closed = False
        with _guard:
            _active.setdefault(self.directory, set()).add(self)
        try:
            receipt = _receipt(self.marker.suffix[1:])
            self.stream = _regular(receipt, os.O_CREAT | os.O_EXCL)
            self.receipt = receipt
            if not _lock(self.stream):
                raise OSError("new worker receipt is locked")
            self.stream.write(_identity(self.directory))
            self.marker.touch(exist_ok=False)
            self.published = True
        except OSError as exc:
            # No verifiable receipt: publish a different token, always treated as busy.
            self._release_receipt(True)
            self.marker = self.directory / (kind + "." + uuid.uuid4().hex)
            try:
                self.marker.touch(exist_ok=False)
                self.published = True
            except OSError:
                pass
            log.warning("could not register verifiable meeting work (%s)", type(exc).__name__)

    def _release_receipt(self, removed: bool) -> None:
        if self.stream is not None:
            with contextlib.suppress(OSError):
                self.stream.close()
            self.stream = None
        if self.receipt is not None and removed:
            with contextlib.suppress(OSError):
                self.receipt.unlink(missing_ok=True)
        self.receipt = None

    def close(self, attempts: int = 1, delay: float = 0) -> None:
        with _guard:
            if self._closed:
                return
            self._closed = True
        removed = not self.published
        for n in range(attempts):
            if removed:
                break
            try:
                self.marker.unlink(missing_ok=True)
                removed = True
            except OSError as exc:
                if n + 1 == attempts:
                    log.warning("could not clear meeting work (%s)", type(exc).__name__)
                else:
                    time.sleep(delay)
        self._release_receipt(removed)
        with _guard:
            _active[self.directory].remove(self)
            if not _active[self.directory]:
                del _active[self.directory]


def idle(directory: Path) -> bool:
    """Call under the transition lock. Every remaining claim must be provably abandoned."""
    with _guard:
        if Path(os.path.abspath(directory)) in _active:
            return False
    for marker in directory.iterdir():
        if not marker.name.casefold().startswith(KINDS):
            continue
        if not marker.name.startswith(_PREFIXES):
            return False
        token = marker.name.split(".", 2)[2]
        if len(token) != 32 or any(c not in "0123456789abcdef" for c in token):
            return False
        try:
            if marker.is_symlink() or marker.is_junction() or not marker.is_file():
                return False
            with _regular(_receipt(token), 0) as stream:
                if not _lock(stream) or stream.read(128) != _identity(directory):
                    return False
        except OSError:
            return False
    return True
