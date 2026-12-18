"""Local transcription of recorded sessions with faster-whisper."""

from .engine import MissingSourceAudio, Transcriber, auto_parallelism, transcribe_directory
from .queue import TranscriptionQueue

__all__ = [
    "MissingSourceAudio",
    "Transcriber",
    "TranscriptionQueue",
    "auto_parallelism",
    "transcribe_directory",
]
