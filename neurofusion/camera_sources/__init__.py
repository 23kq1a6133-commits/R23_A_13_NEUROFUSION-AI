"""Camera sources (RTSP, smartphone, NVR, webcam) behind one interface."""
import os

# Keep OpenCV / FFmpeg quiet by default: their own log lines can contain the
# full RTSP URL including the password. Set these variables yourself to debug.
os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")
os.environ.setdefault("OPENCV_FFMPEG_LOGLEVEL", "-8")

from .base_camera import (  # noqa: E402
    BaseCamera,
    CameraConfig,
    CameraState,
    CameraStatus,
    CameraType,
    FramePacket,
    is_valid_frame,
    validate_frame,
)
from .camera_manager import CameraManager, create_camera  # noqa: E402
from .rtsp_camera import RTSPCamera  # noqa: E402
from .smartphone_camera import SmartphoneCamera  # noqa: E402
from .url_utils import mask_rtsp_url, mask_stream_url, redact_text, validate_http_url, validate_rtsp_url, validate_smartphone_url  # noqa: E402
from .webcam_camera import WebcamCamera, discover_webcams  # noqa: E402

__all__ = [
    "BaseCamera", "CameraConfig", "CameraManager", "CameraState", "CameraStatus",
    "CameraType", "FramePacket", "RTSPCamera", "SmartphoneCamera", "WebcamCamera",
    "create_camera", "discover_webcams", "is_valid_frame", "mask_rtsp_url",
    "redact_text", "validate_frame", "validate_http_url", "validate_rtsp_url", "validate_smartphone_url", "mask_stream_url",
]
