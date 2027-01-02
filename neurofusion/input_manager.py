
"""Unified entry point for video and audio acquisition.

Future modules (detection, tracking, audio intelligence...) should depend only
on this class. Camera and audio are separate components that never import each
other: audio problems cannot affect video and vice versa.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Callable

from neurofusion.audio.audio_capture import (
    AudioCapture,
    AudioChunk,
    AudioState,
    AudioStatus,
)
from neurofusion.audio.audio_config import AudioConfig
from neurofusion.audio.audio_device_manager import (
    AudioDeviceManager,
    DeviceDiscovery,
)
from neurofusion.camera_sources.base_camera import (
    CameraConfig,
    CameraState,
    CameraStatus,
    CameraType,
    FramePacket,
)
from neurofusion.camera_sources.camera_manager import CameraManager
from neurofusion.camera_sources.webcam_camera import discover_webcams
from neurofusion.config import Settings
from neurofusion.exceptions import (
    AudioConfigError,
    CameraConfigError,
    NeuroFusionError,
)
from neurofusion.logging_setup import LogEntry, get_memory_handler

logger = logging.getLogger(__name__)

AudioFactory = Callable[[AudioConfig], AudioCapture]

# Distinguishes "not given, use .env" from explicit None (system default mic).
_UNSET: object = object()


@dataclass(frozen=True)
class CameraSourceInfo:
    camera_id: str
    name: str
    camera_type: CameraType
    source: str
    state: CameraState


@dataclass(frozen=True)
class SystemSnapshot:
    cameras: list[CameraStatus]
    active_camera_id: str | None
    audio: AudioStatus
    recent_errors: list[LogEntry]


class InputManager:
    def __init__(
        self,
        settings: Settings | None = None,
        camera_manager: CameraManager | None = None,
        device_manager: AudioDeviceManager | None = None,
        audio_factory: AudioFactory | None = None,
    ):
        self.settings = settings or Settings()
        self.cameras = camera_manager or CameraManager()
        self.audio_devices = device_manager or AudioDeviceManager()

        self._audio_factory: AudioFactory = audio_factory or (
            lambda cfg: AudioCapture(cfg, self.audio_devices)
        )

        self._audio: AudioCapture | None = None

        # Most recently selected camera.
        # This is NOT a restriction on the number of connected cameras.
        self._active_camera_id: str | None = None

    @classmethod
    def from_settings(
        cls,
        settings: Settings,
        **kwargs,
    ) -> "InputManager":
        """Create a manager and register configured default sources."""
        manager = cls(settings, **kwargs)
        manager._register_defaults()
        return manager

    def _register_defaults(self) -> None:
        s = self.settings

        try:
            if s.rtsp_url:
                cfg = s.camera_config(
                    s.default_camera_type
                    if s.default_camera_type != "webcam"
                    else "smartphone",
                    s.rtsp_url,
                    "rtsp-default",
                    "Configured RTSP camera",
                )

                self.cameras.register(cfg, replace=True)

            webcam = s.camera_config(
                CameraType.WEBCAM,
                s.webcam_index,
                f"webcam-{s.webcam_index}",
                f"Laptop webcam {s.webcam_index}",
            )

            self.cameras.register(webcam, replace=True)

        except CameraConfigError as exc:
            logger.warning(
                "Could not register a default camera: %s",
                exc,
            )

    # ------------------------------------------------------------
    # CAMERA MANAGEMENT
    # ------------------------------------------------------------

    def list_camera_sources(self) -> list[CameraSourceInfo]:
        """Return information about all registered camera sources."""

        states = {
            status.camera_id: status.state
            for status in self.cameras.list_statuses()
        }

        return [
            CameraSourceInfo(
                camera_id=camera.camera_id,
                name=camera.name,
                camera_type=camera.camera_type,
                source=camera.safe_source,
                state=states[camera.camera_id],
            )
            for camera in self.cameras.list_cameras()
        ]

    def discover_webcams(self, max_index: int = 4) -> list[int]:
        """Discover available webcams without probing cameras already in use."""

        busy = [
            int(camera.source)
            for camera in self.cameras.list_cameras()
            if (
                camera.camera_type is CameraType.WEBCAM
                and self.cameras.get_status(
                    camera.camera_id
                ).state is not CameraState.DISCONNECTED
            )
        ]

        discovered = discover_webcams(
            max_index,
            skip=busy,
        )

        return sorted(set(discovered) | set(busy))

    def register_camera(
        self,
        config: CameraConfig,
        replace: bool = False,
    ) -> None:
        """Register a camera without connecting or disconnecting other cameras."""

        self.cameras.register(
            config,
            replace=replace,
        )

    def connect_camera(
        self,
        camera_id: str | None = None,
        config: CameraConfig | None = None,
        wait: bool = True,
    ) -> CameraStatus:
        """Connect a camera without disconnecting other connected cameras.

        If config is supplied, register it first.
        Every camera should have a unique camera_id.
        """

        if config is not None:
            camera_id = config.camera_id

        if camera_id is None:
            camera_id = self._active_camera_id

        if camera_id is None:
            raise CameraConfigError("No camera selected.")

        if config is not None:
            if self.cameras.has_camera(camera_id):
                existing = self.cameras.get_camera(camera_id)

                if existing.config != config:
                    self.cameras.register(
                        config,
                        replace=True,
                    )
            else:
                self.cameras.register(config)

        # Track the most recently selected camera.
        # Do NOT disconnect the previously selected camera.
        self._active_camera_id = camera_id

        return self.cameras.connect(
            camera_id,
            wait=wait,
        )

    def disconnect_camera(
        self,
        camera_id: str | None = None,
    ) -> CameraStatus | None:
        """Disconnect only the requested camera."""

        camera_id = camera_id or self._active_camera_id

        if camera_id is None:
            return None

        if not self.cameras.has_camera(camera_id):
            return None

        status = self.cameras.disconnect(camera_id)

        if self._active_camera_id == camera_id:
            # Choose another connected camera as the current selection.
            connected = [
                item
                for item in self.cameras.list_statuses()
                if (
                    item.camera_id != camera_id
                    and item.state is CameraState.CONNECTED
                )
            ]

            self._active_camera_id = (
                connected[0].camera_id if connected else None
            )

        return status

    def disconnect_all_cameras(self) -> None:
        """Disconnect all cameras while keeping their registrations."""

        for camera in self.cameras.list_cameras():
            self.cameras.disconnect(camera.camera_id)

        self._active_camera_id = None

    @property
    def active_camera_id(self) -> str | None:
        """Return the most recently selected camera ID."""
        return self._active_camera_id

    def select_camera(self, camera_id: str) -> CameraStatus:
        """Select an already-connected camera without reconnecting it."""

        if not self.cameras.has_camera(camera_id):
            raise CameraConfigError(
                f"Unknown camera ID '{camera_id}'."
            )

        status = self.cameras.get_status(camera_id)

        if status.state is not CameraState.CONNECTED:
            raise CameraConfigError(
                f"Camera '{camera_id}' is not connected."
            )

        self._active_camera_id = camera_id

        return status

    def get_latest_frame(
        self,
        camera_id: str | None = None,
        copy: bool = False,
    ) -> FramePacket | None:
        """Get the latest frame from a specified camera."""

        camera_id = camera_id or self._active_camera_id

        if camera_id is None:
            return None

        if not self.cameras.has_camera(camera_id):
            return None

        return self.cameras.get_latest_frame(
            camera_id,
            copy=copy,
        )

    def get_camera_status(
        self,
        camera_id: str | None = None,
    ) -> CameraStatus | None:
        """Get the status of a specified camera."""

        camera_id = camera_id or self._active_camera_id

        if camera_id is None:
            return None

        if not self.cameras.has_camera(camera_id):
            return None

        return self.cameras.get_status(camera_id)

    def get_all_camera_statuses(self) -> list[CameraStatus]:
        """Return statuses for all registered cameras."""
        return self.cameras.list_statuses()

    # ------------------------------------------------------------
    # AUDIO MANAGEMENT
    # ------------------------------------------------------------

    def list_audio_devices(self) -> DeviceDiscovery:
        return self.audio_devices.discover()

    def start_audio(
        self,
        device_index: int | None | object = _UNSET,
        sample_rate: int | None = None,
        channels: int | None = None,
        chunk_duration_s: float | None = None,
    ) -> AudioStatus:
        """Start the microphone. Audio errors do not stop video."""

        s = self.settings

        try:
            config = AudioConfig(
                device_index=(
                    s.audio_device_index
                    if device_index is _UNSET
                    else device_index
                ),  # type: ignore[arg-type]
                sample_rate=sample_rate or s.audio_sample_rate,
                channels=channels or s.audio_channels,
                chunk_duration_s=(
                    chunk_duration_s or s.audio_chunk_seconds
                ),
            )

        except AudioConfigError as exc:
            logger.warning(
                "Invalid audio settings: %s",
                exc,
            )

            return AudioStatus(
                state=AudioState.ERROR,
                error=str(exc),
            )

        if self._audio is not None:
            self._audio.stop()

        try:
            self._audio = self._audio_factory(config)
            return self._audio.start()

        except NeuroFusionError as exc:
            logger.warning(
                "Audio could not start: %s",
                exc,
            )

            return AudioStatus(
                state=AudioState.ERROR,
                error=str(exc),
            )

    def stop_audio(self) -> AudioStatus:
        if self._audio is None:
            return self.get_audio_status()

        return self._audio.stop()

    def get_audio_chunk(
        self,
        timeout: float = 0.0,
    ) -> AudioChunk | None:
        if self._audio is None:
            return None

        return self._audio.get_chunk(timeout)

    def get_audio_status(self) -> AudioStatus:
        if self._audio is not None:
            return self._audio.get_status()

        cfg = self.settings.audio_config()

        return AudioStatus(
            state=AudioState.STOPPED,
            device_index=cfg.device_index,
            sample_rate=cfg.sample_rate,
            channels=cfg.channels,
            chunk_duration_s=cfg.chunk_duration_s,
            chunk_frames=cfg.chunk_frames,
        )

    # ------------------------------------------------------------
    # SYSTEM STATUS
    # ------------------------------------------------------------

    def get_snapshot(
        self,
        error_limit: int = 20,
    ) -> SystemSnapshot:
        handler = get_memory_handler()

        return SystemSnapshot(
            cameras=self.cameras.list_statuses(),
            active_camera_id=self._active_camera_id,
            audio=self.get_audio_status(),
            recent_errors=(
                handler.get_errors(error_limit)
                if handler
                else []
            ),
        )

    # ------------------------------------------------------------
    # SHUTDOWN
    # ------------------------------------------------------------

    def shutdown(self) -> None:
        """Release every camera and the microphone."""

        if self._audio is not None:
            self._audio.stop()

        self.cameras.shutdown()

        self._active_camera_id = None

        logger.info("Input manager shut down")