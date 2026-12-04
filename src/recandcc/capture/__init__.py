"""Audio capture backends. Use the factories; platform modules are imported lazily."""

from __future__ import annotations

import sys

from ..models import AppTarget
from .base import AudioSource, FrameCallback

__all__ = ["AudioSource", "FrameCallback", "create_mic_source", "create_system_source"]


def create_mic_source() -> AudioSource:
    from .mic import MicSource

    return MicSource()


def create_system_source(target: AppTarget | None = None) -> AudioSource:
    """System audio. A target requests an application-scoped source."""
    if sys.platform == "darwin":
        from .system_mac import MacSystemAudioSource

        return MacSystemAudioSource(target=target)
    if sys.platform == "win32":
        if target is not None:
            from .system_win_app import WinProcessSource

            return WinProcessSource(target)
        from .system_win import WinLoopbackSource

        return WinLoopbackSource()
    raise NotImplementedError(f"System audio capture is not supported on {sys.platform}")
