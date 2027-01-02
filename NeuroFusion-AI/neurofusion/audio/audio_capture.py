"""Optional microphone capture delivered as small in-memory chunks.

Privacy: audio lives only in a short bounded queue in RAM. Nothing is written
to disk, and the queue is cleared when capture stops.
"""
from __future__ import annotations

import logging
import queue
import threading
import time
from dataclasses import dataclass
from enum import Enum
from typing import Any, Callable

import numpy as np

from neurofusion.exceptions import (
    AudioBackendError,
    AudioConfigError,
    AudioDeviceError,
    AudioUnavailableError,
)

from .audio_config import AudioConfig
from .audio_device_manager import AudioDeviceManager, classify_audio_error

logger = logging.getLogger(__name__)

StreamFactory = Callable[..., Any]


class AudioState(str, Enum):
    STOPPED = "stopped"
    RUNNING = "running"
    ERROR = "error"
    UNAVAILABLE = "unavailable"  # no backend / no microphone


@dataclass(frozen=True)
class AudioChunk:
    """``data`` is float32, shape ``(frames, channels)``, read-only."""

    data: np.ndarray
    sample_rate: int
    channels: int
    timestamp: float
    sequence: int
    device_index: int | None

    @property
    def frames(self) -> int:
        return int(self.data.shape[0])

    @property
    def duration_s(self) -> float:
        return self.frames / self.sample_rate

    @property
    def rms(self) -> float:
        return float(np.sqrt(np.mean(np.square(self.data)))) if self.data.size else 0.0

    @property
    def peak(self) -> float:
        return float(np.max(np.abs(self.data))) if self.data.size else 0.0


@dataclass(frozen=True)
class AudioStatus:
    state: AudioState
    device_index: int | None = None
    device_name: str | None = None
    sample_rate: int = 0
    channels: int = 0
    chunk_duration_s: float = 0.0
    chunk_frames: int = 0
    chunks_received: int = 0
    chunks_dropped: int = 0
    invalid_chunks: int = 0
    overflows: int = 0
    last_chunk_timestamp: float | None = None
    level_rms: float = 0.0
    level_peak: float = 0.0
    error: str | None = None

    @property
    def is_running(self) -> bool:
        return self.state is AudioState.RUNNING


def validate_audio_block(block: object, channels: int) -> np.ndarray:
    """Return ``block`` if it is a finite float32 ``(frames, channels)`` array."""
    if not isinstance(block, np.ndarray) or block.size == 0:
        raise ValueError("empty audio block")
    if block.ndim != 2 or block.shape[1] != channels:
        raise ValueError("unexpected audio block shape")
    if not np.all(np.isfinite(block)):
        raise ValueError("audio block contains NaN or infinity")
    return block


class AudioCapture:
    """Start/stop microphone capture and hand out chunks to other modules."""

    def __init__(
        self,
        config: AudioConfig | None = None,
        device_manager: AudioDeviceManager | None = None,
        stream_factory: StreamFactory | None = None,
    ):
        self.config = config or AudioConfig()
        self._devices = device_manager or AudioDeviceManager()
        self._stream_factory = stream_factory
        self._lock = threading.RLock()
        self._queue: queue.Queue[AudioChunk] = queue.Queue(maxsize=self.config.queue_chunks)
        self._stream: Any = None
        self._state = AudioState.STOPPED
        self._error: str | None = None
        self._device_index: int | None = None
        self._device_name: str | None = None
        self._latest: AudioChunk | None = None
        self._sequence = 0
        self._received = 0
        self._dropped = 0
        self._invalid = 0
        self._overflows = 0
        self._last_chunk_ts: float | None = None
        self._last_chunk_mono: float | None = None
        self._started_mono = 0.0
        self._stopping = False

    # ------------------------------------------------------------------ API
    def start(self) -> AudioStatus:
        """Open the microphone. Never raises: failures are returned in the status."""
        with self._lock:
            if self._state is AudioState.RUNNING:
                return self._status_locked()
            self._reset_counters()
            try:
                self._open_stream()
            except Exception as exc:  # noqa: BLE001
                err = classify_audio_error(exc)
                self._close_stream()
                missing = isinstance(err, (AudioBackendError, AudioUnavailableError))
                self._state = AudioState.UNAVAILABLE if missing else AudioState.ERROR
                self._error = str(err)
                logger.warning("Audio start failed: %s", err)
            return self._status_locked()

    def stop(self) -> AudioStatus:
        """Stop capture, close the stream and discard buffered audio."""
        with self._lock:
            self._stopping = True
            self._close_stream()
            self._drain_queue()
            self._latest = None
            was_running = self._state is AudioState.RUNNING
            self._state = AudioState.STOPPED
            self._error = None
            if was_running:
                logger.info("Audio capture stopped")
            return self._status_locked()

    close = stop

    def get_chunk(self, timeout: float = 0.0) -> AudioChunk | None:
        """Pop the oldest buffered chunk (FIFO). Returns None if none arrives in ``timeout``."""
        self._check_health()
        try:
            if timeout and timeout > 0:
                return self._queue.get(timeout=timeout)
            return self._queue.get_nowait()
        except queue.Empty:
            return None

    def get_latest_chunk(self) -> AudioChunk | None:
        """Peek at the newest chunk without consuming the queue."""
        with self._lock:
            return self._latest

    def get_status(self) -> AudioStatus:
        self._check_health()
        with self._lock:
            return self._status_locked()

    # ------------------------------------------------------------- internals
    def _reset_counters(self) -> None:
        self._drain_queue()
        self._latest = None
        self._sequence = self._received = self._dropped = self._invalid = self._overflows = 0
        self._last_chunk_ts = self._last_chunk_mono = None
        self._error = None
        self._stopping = False

    def _drain_queue(self) -> None:
        try:
            while True:
                self._queue.get_nowait()
        except queue.Empty:
            pass

    def _open_stream(self) -> None:
        cfg = self.config
        discovery = self._devices.discover()
        if not discovery.backend_available:
            raise AudioBackendError(discovery.error or "Audio backend unavailable.")
        if not discovery.devices:
            raise AudioUnavailableError("No usable microphone was found. Connect one and press Refresh.")

        index = cfg.device_index if cfg.device_index is not None else discovery.default_index
        by_index = {d.index: d for d in discovery.devices}
        if index is None:
            index = discovery.devices[0].index
        if index not in by_index:
            raise AudioDeviceError(f"Microphone {index} is not available. Choose another device.")
        info = by_index[index]
        if cfg.channels > info.max_input_channels:
            raise AudioConfigError(
                f"'{info.name}' has only {info.max_input_channels} input channel(s); "
                f"{cfg.channels} were requested."
            )
        self._device_index, self._device_name = index, info.name
        self._devices.validate_settings(index, cfg.sample_rate, cfg.channels)

        factory = self._stream_factory or self._default_stream_factory()
        stream = factory(
            device=index,
            samplerate=cfg.sample_rate,
            channels=cfg.channels,
            blocksize=cfg.chunk_frames,
            callback=self._on_audio,
            finished_callback=self._on_finished,
        )
        self._stream = stream
        stream.start()
        self._started_mono = time.monotonic()
        self._state = AudioState.RUNNING
        logger.info(
            "Audio capture started: device %d '%s', %d Hz, %d ch, %.2fs chunks",
            index, info.name, cfg.sample_rate, cfg.channels, cfg.chunk_duration_s,
        )

    def _default_stream_factory(self) -> StreamFactory:
        sd = self._devices.get_backend()
        return lambda **kwargs: sd.InputStream(dtype="float32", **kwargs)

    def _close_stream(self) -> None:
        stream, self._stream = self._stream, None
        if stream is None:
            return
        for action in ("stop", "close"):
            try:
                getattr(stream, action)()
            except Exception as exc:  # noqa: BLE001
                logger.debug("Audio stream %s() raised: %s", action, exc)

    def _on_audio(self, indata: np.ndarray, frames: int, time_info: Any, status: Any) -> None:
        """PortAudio callback. Must be fast and must never raise or log."""
        try:
            if status and getattr(status, "input_overflow", False):
                self._overflows += 1
            try:
                block = validate_audio_block(indata, self.config.channels)
            except ValueError:
                self._invalid += 1
                return
            data = np.array(block, dtype=np.float32, copy=True)
            data.flags.writeable = False
            self._sequence += 1
            chunk = AudioChunk(
                data, self.config.sample_rate, self.config.channels,
                time.time(), self._sequence, self._device_index,
            )
            try:
                self._queue.put_nowait(chunk)
            except queue.Full:
                try:
                    self._queue.get_nowait()
                    self._dropped += 1
                except queue.Empty:
                    pass
                try:
                    self._queue.put_nowait(chunk)
                except queue.Full:
                    self._dropped += 1
            self._latest = chunk
            self._received += 1
            self._last_chunk_ts = chunk.timestamp
            self._last_chunk_mono = time.monotonic()
        except Exception:  # noqa: BLE001
            self._invalid += 1

    def _on_finished(self) -> None:
        """Record an unexpected stream end without logging from the audio callback."""
        with self._lock:
            if self._state is AudioState.RUNNING and not self._stopping:
                self._state = AudioState.ERROR
                self._error = "The microphone stream ended unexpectedly (device unplugged?)."

    def _fail_running(self, message: str) -> None:
        self._state = AudioState.ERROR
        self._error = message
        logger.error("Audio capture failed: %s", message)
        self._close_stream()

    def _check_health(self) -> None:
        with self._lock:
            if self._state is not AudioState.RUNNING:
                return
            stream_active = getattr(self._stream, "active", True)
            if stream_active is False:
                self._fail_running("The microphone stream stopped (device unplugged or in use).")
                return
            reference = self._last_chunk_mono or self._started_mono
            allowed = max(8.0, 4 * self.config.chunk_duration_s)  # a busy CPU can delay audio for seconds
            if time.monotonic() - reference > allowed:
                self._fail_running("No audio received from the microphone; it may be disconnected.")

    def _status_locked(self) -> AudioStatus:
        latest = self._latest
        cfg = self.config
        return AudioStatus(
            state=self._state,
            device_index=self._device_index,
            device_name=self._device_name,
            sample_rate=cfg.sample_rate,
            channels=cfg.channels,
            chunk_duration_s=cfg.chunk_duration_s,
            chunk_frames=cfg.chunk_frames,
            chunks_received=self._received,
            chunks_dropped=self._dropped,
            invalid_chunks=self._invalid,
            overflows=self._overflows,
            last_chunk_timestamp=self._last_chunk_ts,
            level_rms=latest.rms if latest else 0.0,
            level_peak=latest.peak if latest else 0.0,
            error=self._error,
        )
