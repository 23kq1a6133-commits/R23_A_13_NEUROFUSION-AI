"""RTSP camera: CCTV / IP cameras and NVR channels."""
from __future__ import annotations

import logging
import os

import cv2

from .base_camera import BaseCamera, CameraConfig, CaptureFactory, CaptureLike

logger = logging.getLogger(__name__)

FFMPEG_OPTIONS_ENV = "OPENCV_FFMPEG_CAPTURE_OPTIONS"


def configure_ffmpeg_for_rtsp(transport: str = "tcp") -> None:
    """Set low-latency FFmpeg options for OpenCV (process-wide, set once).

    OpenCV reads this environment variable when FFmpeg is first used, so the
    first camera created in the process decides the RTSP transport. An
    existing user-provided value is never overridden.
    """
    transport = transport if transport in {"tcp", "udp"} else "tcp"
    os.environ.setdefault(
        FFMPEG_OPTIONS_ENV, f"rtsp_transport;{transport}|fflags;nobuffer|flags;low_delay"
    )


class RTSPCamera(BaseCamera):
    """Network camera read through OpenCV's FFmpeg backend."""

    connection_hint = (
        "Check the camera IP address, port, user name and password, and that "
        "this computer can reach the camera (firewalls and VPNs often block RTSP)."
    )

    def __init__(self, config: CameraConfig, capture_factory: CaptureFactory | None = None):
        super().__init__(config, capture_factory)
        configure_ffmpeg_for_rtsp(config.rtsp_transport)

    def _open_default_capture(self) -> CaptureLike:
        cfg = self.config
        params = [
            cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, int(cfg.open_timeout_s * 1000),
            cv2.CAP_PROP_READ_TIMEOUT_MSEC, int(cfg.read_timeout_s * 1000),
        ]
        url = str(cfg.source)
        try:
            cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG, params)
        except (TypeError, cv2.error):
            # Older OpenCV builds do not accept the parameter list.
            logger.debug("OpenCV build does not support capture parameters; using defaults.")
            cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
        self._configure_common(cap)
        return cap
