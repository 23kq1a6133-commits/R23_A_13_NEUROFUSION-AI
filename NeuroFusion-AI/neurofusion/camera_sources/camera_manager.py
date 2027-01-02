"""Registry that creates, tracks and controls several cameras."""
from __future__ import annotations

import logging
import threading

from neurofusion.exceptions import CameraConfigError

from .base_camera import (
    BaseCamera,
    CameraConfig,
    CameraStatus,
    CameraType,
    CaptureFactory,
    FramePacket,
)
from .rtsp_camera import RTSPCamera
from .smartphone_camera import SmartphoneCamera
from .webcam_camera import WebcamCamera

logger = logging.getLogger(__name__)


def create_camera(config: CameraConfig, capture_factory: CaptureFactory | None = None) -> BaseCamera:
    """Build the right camera class for ``config.camera_type``."""
    if config.camera_type is CameraType.WEBCAM:
        return WebcamCamera(config, capture_factory)
    if config.camera_type is CameraType.SMARTPHONE:
        return SmartphoneCamera(config, capture_factory)
    return RTSPCamera(config, capture_factory)  # RTSP and NVR share one implementation


class CameraManager:
    """Thread-safe collection of cameras addressed by ``camera_id``."""

    def __init__(self, capture_factory: CaptureFactory | None = None):
        self._capture_factory = capture_factory
        self._cameras: dict[str, BaseCamera] = {}
        self._lock = threading.RLock()

    def register(self, config: CameraConfig, replace: bool = False) -> BaseCamera:
        with self._lock:
            existing = self._cameras.get(config.camera_id)
            if existing is not None:
                if not replace:
                    raise CameraConfigError(
                        f"A camera with ID '{config.camera_id}' is already registered."
                    )
                existing.disconnect()
                if existing.thread_alive:
                    raise CameraConfigError(
                        f"Camera '{config.camera_id}' is still stopping. "
                        "Wait for the previous capture thread to exit before replacing it."
                    )
            camera = create_camera(config, self._capture_factory)
            self._cameras[config.camera_id] = camera
        logger.info("Registered camera %s (%s, %s)", config.camera_id,
                    config.camera_type.value, config.safe_source)
        return camera

    def unregister(self, camera_id: str) -> None:
        with self._lock:
            camera = self._cameras.pop(camera_id, None)
        if camera is not None:
            camera.disconnect()

    def get_camera(self, camera_id: str) -> BaseCamera:
        with self._lock:
            try:
                return self._cameras[camera_id]
            except KeyError:
                raise CameraConfigError(f"Unknown camera ID '{camera_id}'.") from None

    def has_camera(self, camera_id: str) -> bool:
        with self._lock:
            return camera_id in self._cameras

    def connect(self, camera_id: str, wait: bool = True) -> CameraStatus:
        camera = self.get_camera(camera_id)
        camera.connect(wait=wait)
        return camera.get_status()

    def disconnect(self, camera_id: str) -> CameraStatus:
        camera = self.get_camera(camera_id)
        camera.disconnect()
        return camera.get_status()

    def get_latest_frame(self, camera_id: str, copy: bool = False) -> FramePacket | None:
        return self.get_camera(camera_id).get_latest_frame(copy=copy)

    def get_status(self, camera_id: str) -> CameraStatus:
        return self.get_camera(camera_id).get_status()

    def list_cameras(self) -> list[CameraConfig]:
        with self._lock:
            return [c.config for c in self._cameras.values()]

    def list_statuses(self) -> list[CameraStatus]:
        with self._lock:
            cameras = list(self._cameras.values())
        return [c.get_status() for c in cameras]

    def disconnect_all(self) -> None:
        with self._lock:
            cameras = list(self._cameras.values())
        for camera in cameras:
            camera.disconnect()

    shutdown = disconnect_all
