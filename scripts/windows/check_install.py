"""Preflight for Windows setup. Run with the staged interpreter."""

from __future__ import annotations

import argparse
import os
import re
import sys
import tomllib
from pathlib import Path


class LayoutError(ValueError):
    """A fixed, safe message to display to the user."""


def walk_error(error: OSError) -> None:
    raise error


def validate_layout(target: Path, fixed: Path, data: list[Path], registered: bool) -> None:
    target = target.absolute()
    if target != fixed.absolute():
        raise LayoutError("Use the default per-user installation directory.")
    for parent in (target, *target.parents):
        if parent.is_symlink() or parent.is_junction():
            raise LayoutError("The installation directory cannot pass through a link.")
    for root in data:
        root = root.expanduser().resolve()
        if target.is_relative_to(root) or root.is_relative_to(target):
            raise LayoutError("The installation directory overlaps RecAndCC user data.")
    if not target.exists():
        return
    if not registered:
        for entry in target.iterdir():
            if not (
                re.fullmatch("v-[0-9a-f]{40}", entry.name)
                and entry.is_dir()
                and not entry.is_junction()
                and not entry.is_symlink()
                and not any(entry.iterdir())
            ):
                raise LayoutError(
                    "The folder contains an unknown installation. "
                    "Move the existing App folder aside before reinstalling."
                )
    for directory, subdirs, files in os.walk(target, followlinks=False, onerror=walk_error):
        for name in (*subdirs, *files):
            entry = Path(directory, name)
            if entry.is_symlink() or entry.is_junction():
                raise LayoutError("An installed path is a link. Check the installation directory.")


def preflight(target: Path, fixed: Path, registered: bool) -> None:
    import msvcrt

    import platformdirs
    from huggingface_hub.constants import HF_HUB_CACHE

    from recandcc.config import CONFIG_DIR, CONFIG_PATH, DEFAULT_OUTPUT_DIR, LOG_DIR

    output = DEFAULT_OUTPUT_DIR
    if CONFIG_PATH.exists():
        with CONFIG_PATH.open("rb") as file:
            override = tomllib.load(file).get("output_dir")
        if override is not None:
            if not isinstance(override, str):
                raise LayoutError("Configure an absolute recordings folder before running setup.")
            output = Path(override).expanduser()
            if not output.is_absolute():
                raise LayoutError("An absolute recordings directory is required for setup.")
    data = [CONFIG_DIR, LOG_DIR, output, Path(HF_HUB_CACHE)]
    data.append(Path(platformdirs.user_cache_dir("RecAndCC", appauthor=False)))
    validate_layout(target, fixed, data, registered)

    # Older source installations predate the launcher's named runtime mutex.
    try:
        lock = (CONFIG_DIR / "run.lock").open("r+b")
    except FileNotFoundError:
        return
    with lock:
        try:
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)
        except OSError as error:
            raise LayoutError("Quit the running RecAndCC tray before continuing.") from error


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", type=Path)
    parser.add_argument("fixed", type=Path)
    parser.add_argument("--registered", action="store_true")
    args = parser.parse_args(argv)
    try:
        preflight(args.target, args.fixed, args.registered)
    except LayoutError as exc:
        sys.stdout.write(str(exc) + "\n")
        return 3
    except Exception:
        return 1  # Setup displays the generic failure without raw paths or config values.
    return 0


if __name__ == "__main__":
    sys.exit(main())
