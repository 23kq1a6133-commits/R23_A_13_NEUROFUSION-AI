"""Validated audio capture settings."""
from __future__ import annotations

from dataclasses import dataclass

from neurofusion.exceptions import AudioConfigError

MIN_SAMPLE_RATE = 8_000
MAX_SAMPLE_RATE = 192_000
MAX_CHANNELS = 8
MIN_CHUNK_S = 0.05
MAX_CHUNK_S = 5.0


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


@dataclass(frozen=True)
class AudioConfig:
    """Settings for one microphone stream.

    ``device_index=None`` means "use the system default input device".
    Audio is always delivered as float32 in the range [-1, 1], shaped
    ``(frames, channels)``.
    """

    device_index: int | None = None
    sample_rate: int = 16_000  # 16 kHz mono is the usual input for speech/sound models
    channels: int = 1
    chunk_duration_s: float = 0.5
    queue_chunks: int = 16  # bounded buffer; the oldest chunk is dropped when full

    def __post_init__(self) -> None:
        if self.device_index is not None and (not _is_int(self.device_index) or self.device_index < 0):
            raise AudioConfigError("Audio device index must be a non-negative integer or empty.")
        if not _is_int(self.sample_rate) or not MIN_SAMPLE_RATE <= self.sample_rate <= MAX_SAMPLE_RATE:
            raise AudioConfigError(
                f"Sample rate must be a whole number between {MIN_SAMPLE_RATE} and {MAX_SAMPLE_RATE} Hz."
            )
        if not _is_int(self.channels) or not 1 <= self.channels <= MAX_CHANNELS:
            raise AudioConfigError(f"Channel count must be a whole number between 1 and {MAX_CHANNELS}.")
        if (
            isinstance(self.chunk_duration_s, bool)
            or not isinstance(self.chunk_duration_s, (int, float))
            or not MIN_CHUNK_S <= self.chunk_duration_s <= MAX_CHUNK_S
        ):
            raise AudioConfigError(
                f"Chunk duration must be between {MIN_CHUNK_S} and {MAX_CHUNK_S} seconds."
            )
        if not _is_int(self.queue_chunks) or not 1 <= self.queue_chunks <= 256:
            raise AudioConfigError("Audio queue size must be between 1 and 256 chunks.")

    @property
    def chunk_frames(self) -> int:
        """Samples per channel in one chunk."""
        return max(1, round(self.sample_rate * self.chunk_duration_s))
