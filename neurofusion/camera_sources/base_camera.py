"""Common camera interface used by every video source.

A camera owns one background thread that opens the device, reads frames,
validates them and keeps *only the latest frame* in memory. Consumers (the
dashboard, future detection modules) call :meth:`BaseCamera.get_latest_frame`
and never touch OpenCV directly, so RTSP, smartphone, NVR and webcam sources
look identical to them.
"""
from __future__ import annotations

import logging
import re
import threading
import time
from abc import ABC, abstractmethod
from collections import deque
from dataclasses import dataclass, field, replace
from datetime import datetime
from enum import Enum
from typing import Callable, Protocol

import cv2
import numpy as np

from neurofusion.exceptions import (
    CameraConfigError,
    CameraConnectionError,
    InvalidFrameError,
)

from .url_utils import (extract_credentials, mask_rtsp_url, mask_stream_url, redact_text, validate_rtsp_url, validate_smartphone_url)

logger = logging.getLogger(__name__)

MIN_FRAME_SIZE = 16
_ID_RE = re.compile(r"[A-Za-z0-9_\-]{1,64}")
_FPS_WINDOW = 30


class CameraType(str, Enum):
    """Kinds of video source supported by Module 1."""

    SMARTPHONE = "smartphone"
    RTSP = "rtsp"
    NVR = "nvr"
    WEBCAM = "webcam"

    @property
    def label(self) -> str:
        return {
            "smartphone": "Smartphone camera (HTTP / RTSP)",
            "rtsp": "CCTV / IP camera (RTSP)",
            "nvr": "NVR channel (RTSP)",
            "webcam": "Laptop webcam",
        }[self.value]

    @property
    def is_rtsp(self) -> bool:
        return self is not CameraType.WEBCAM


class CameraState(str, Enum):
    DISCONNECTED = "disconnected"
    CONNECTING = "connecting"
    CONNECTED = "connected"
    RECONNECTING = "reconnecting"
    ERROR = "error"


class CaptureLike(Protocol):
    """The subset of ``cv2.VideoCapture`` the cameras rely on (mockable)."""

    def isOpened(self) -> bool: ...  # noqa: N802
    def read(self) -> tuple[bool, np.ndarray | None]: ...
    def release(self) -> None: ...
    def set(self, prop_id: int, value: float) -> bool: ...


CaptureFactory = Callable[["CameraConfig"], CaptureLike]


@dataclass(frozen=True)
class CameraConfig:
    """Immutable, validated description of one camera.

    ``source`` is an RTSP URL (str) for network cameras or a device index
    (int) for webcams. It is excluded from ``repr`` so credentials cannot leak
    through accidental printing; use :attr:`safe_source` for display.
    """

    camera_id: str
    name: str
    camera_type: CameraType
    source: str | int = field(repr=False)
    open_timeout_s: float = 10.0
    read_timeout_s: float = 5.0
    reconnect_interval_s: float = 3.0
    max_reconnect_attempts: int = 0  # 0 = keep trying forever after a first success
    initial_connect_attempts: int = 1  # fail fast on a wrong URL
    max_frame_width: int = 1280  # 0 = keep native resolution
    rtsp_transport: str = "tcp"
    requested_size: tuple[int, int] | None = None  # (width, height), webcams only

    def __post_init__(self) -> None:
        def put(name: str, value: object) -> None:
            object.__setattr__(self, name, value)

        try:
            ctype = CameraType(self.camera_type)
        except ValueError:
            raise CameraConfigError(f"Unknown camera type: {self.camera_type!r}.") from None
        put("camera_type", ctype)

        cid = str(self.camera_id).strip()
        if not _ID_RE.fullmatch(cid):
            raise CameraConfigError(
                "Camera ID must be 1-64 characters: letters, digits, '-' or '_'."
            )
        put("camera_id", cid)
        put("name", str(self.name).strip() or cid)

        for attr in ("open_timeout_s", "read_timeout_s", "reconnect_interval_s"):
            value = getattr(self, attr)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
                raise CameraConfigError(f"{attr} must be a positive number of seconds.")
        for attr, minimum in (
            ("max_reconnect_attempts", 0),
            ("initial_connect_attempts", 1),
            ("max_frame_width", 0),
        ):
            value = getattr(self, attr)
            if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
                raise CameraConfigError(f"{attr} must be an integer >= {minimum}.")
        if self.max_frame_width and self.max_frame_width < MIN_FRAME_SIZE:
            raise CameraConfigError("max_frame_width is too small.")

        transport = str(self.rtsp_transport).lower()
        if transport not in {"tcp", "udp"}:
            raise CameraConfigError("rtsp_transport must be 'tcp' or 'udp'.")
        put("rtsp_transport", transport)

        if self.requested_size is not None:
            size = self.requested_size
            ok = (
                isinstance(size, tuple)
                and len(size) == 2
                and all(isinstance(v, int) and not isinstance(v, bool) and v > 0 for v in size)
            )
            if not ok:
                raise CameraConfigError("requested_size must be (width, height) in pixels.")

        if ctype.is_rtsp:
            if not isinstance(self.source, str):
                raise CameraConfigError("Network cameras need a stream URL as their source.")
            validator = validate_smartphone_url if ctype is CameraType.SMARTPHONE else validate_rtsp_url
            put("source", validator(self.source))
        else:
            put("source", self._parse_device_index(self.source))

    @staticmethod
    def _parse_device_index(source: object) -> int:
        if isinstance(source, bool):
            raise CameraConfigError("Webcam index must be a non-negative integer.")
        if isinstance(source, str) and source.strip().isdigit():
            source = int(source.strip())
        if not isinstance(source, int) or source < 0:
            raise CameraConfigError("Webcam index must be a non-negative integer.")
        return source

    @property
    def safe_source(self) -> str:
        """Display-safe description of the source (never contains credentials)."""
        if self.camera_type is CameraType.SMARTPHONE:
            return mask_stream_url(self.source)
        if self.camera_type.is_rtsp:
            return mask_rtsp_url(self.source)
        return f"device {self.source}"


@dataclass(frozen=True)
class FramePacket:
    """One validated frame plus metadata. ``frame`` is BGR uint8 and read-only."""

    frame: np.ndarray
    timestamp: float  # time.time() when the frame was stored
    sequence: int
    camera_id: str

    @property
    def height(self) -> int:
        return int(self.frame.shape[0])

    @property
    def width(self) -> int:
        return int(self.frame.shape[1])


@dataclass(frozen=True)
class CameraStatus:
    """Thread-safe snapshot of a camera for the UI and for other modules."""

    camera_id: str
    name: str
    camera_type: CameraType
    state: CameraState
    source: str  # masked / display-safe
    last_frame_timestamp: float | None = None
    error: str | None = None
    fps: float = 0.0
    frame_width: int = 0
    frame_height: int = 0
    frames_captured: int = 0
    invalid_frames: int = 0
    reconnect_attempts: int = 0

    @property
    def is_connected(self) -> bool:
        return self.state is CameraState.CONNECTED

    @property
    def last_frame_age_s(self) -> float | None:
        if self.last_frame_timestamp is None:
            return None
        return max(0.0, time.time() - self.last_frame_timestamp)

    @property
    def last_frame_iso(self) -> str | None:
        if self.last_frame_timestamp is None:
            return None
        return datetime.fromtimestamp(self.last_frame_timestamp).isoformat(timespec="seconds")


def validate_frame(frame: object) -> np.ndarray:
    """Return ``frame`` if it is a usable BGR image, else raise InvalidFrameError."""
    if frame is None:
        raise InvalidFrameError("Capture device returned no frame.")
    if not isinstance(frame, np.ndarray):
        raise InvalidFrameError("Frame is not a NumPy array.")
    if frame.size == 0:
        raise InvalidFrameError("Frame is empty.")
    if frame.dtype != np.uint8:
        raise InvalidFrameError(f"Unexpected frame dtype {frame.dtype}; expected uint8.")
    if frame.ndim != 3 or frame.shape[2] != 3:
        raise InvalidFrameError("Frame must be a 3-channel (BGR) image.")
    if frame.shape[0] < MIN_FRAME_SIZE or frame.shape[1] < MIN_FRAME_SIZE:
        raise InvalidFrameError("Frame is smaller than the minimum supported size.")
    return frame


def is_valid_frame(frame: object) -> bool:
    try:
        validate_frame(frame)
    except InvalidFrameError:
        return False
    return True


class BaseCamera(ABC):
    """Background-thread camera with validation, latest-frame buffer and reconnect."""

    #: Appended to the error shown when a connection cannot be established.
    connection_hint = "Check the camera address and network connection."

    def __init__(self, config: CameraConfig, capture_factory: CaptureFactory | None = None):
        self.config = config
        self._capture_factory = capture_factory
        self._secrets = (
            extract_credentials(config.source) if isinstance(config.source, str) else ()
        )

        self._lock = threading.RLock()
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._ready = threading.Event()  # set on first frame, or when we give up

        self._state = CameraState.DISCONNECTED
        self._error: str | None = None
        self._latest: FramePacket | None = None
        self._last_frame_ts: float | None = None
        self._frame_times: deque[float] = deque(maxlen=_FPS_WINDOW)
        self._sequence = 0
        self._frames_captured = 0
        self._invalid_frames = 0
        self._reconnect_attempts = 0
        self._failed_attempts = 0
        self._connected_once = False

    # ------------------------------------------------------------------ API
    @property
    def camera_id(self) -> str:
        return self.config.camera_id

    @property
    def is_connected(self) -> bool:
        with self._lock:
            return self._state is CameraState.CONNECTED

    @property
    def is_running(self) -> bool:
        """True while capture is active (a stop-requested thread is not active)."""
        thread = self._thread
        return thread is not None and thread.is_alive() and not self._stop.is_set()

    @property
    def thread_alive(self) -> bool:
        """True even if a driver is still blocked after a stop was requested."""
        thread = self._thread
        return thread is not None and thread.is_alive()

    def connect(self, wait: bool = True, timeout: float | None = None) -> bool:
        """Start background capture without ever overlapping capture threads.

        Some Windows camera drivers can block inside ``read()``. If a previous
        thread has been asked to stop but has not exited yet, wait briefly for
        it rather than opening the same webcam from a second thread.
        """
        previous = self._thread
        if previous is not None and previous.is_alive() and self._stop.is_set():
            join_limit = timeout if timeout is not None else (
                self.config.open_timeout_s + self.config.read_timeout_s + 1.0
            )
            previous.join(max(0.1, join_limit))
            if previous.is_alive():
                message = (
                    "The previous camera capture thread is still stopping. "
                    "Wait a few seconds, then reconnect; a second capture thread "
                    "was not started."
                )
                self._note_error(message)
                self._set_state(CameraState.ERROR)
                self._ready.set()
                logger.warning("Camera %s: %s", self.config.camera_id, message)
                return False

        with self._lock:
            if self._thread is None or not self._thread.is_alive():
                self._stop = threading.Event()
                self._ready.clear()
                self._error = None
                self._failed_attempts = 0
                self._connected_once = False
                self._reconnect_attempts = 0
                self._set_state(CameraState.CONNECTING)
                self._thread = threading.Thread(
                    target=self._run,
                    args=(self._stop,),
                    name=f"camera-{self.config.camera_id}",
                    daemon=True,
                )
                self._thread.start()
        if wait:
            limit = timeout if timeout is not None else (
                self.config.open_timeout_s + self.config.read_timeout_s + 2.0
            )
            self._ready.wait(limit)
        return self.is_connected

    def disconnect(self, timeout: float | None = None) -> None:
        """Stop capture, release the device and free the buffered frame."""
        self._stop.set()
        thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(
                timeout
                if timeout is not None
                else self.config.open_timeout_s + self.config.read_timeout_s + 1.0
            )
            if thread.is_alive():
                logger.warning(
                    "Camera %s is still blocked inside the driver; it will release "
                    "the device as soon as the read returns.",
                    self.config.camera_id,
                )
        with self._lock:
            self._latest = None
            self._frame_times.clear()
            self._error = None
            if thread is not None and not thread.is_alive():
                self._thread = None
            self._set_state(CameraState.DISCONNECTED)
        self._ready.set()
        logger.info("Camera %s disconnected", self.config.camera_id)

    close = disconnect

    def get_latest_frame(self, copy: bool = False) -> FramePacket | None:
        """Return the newest validated frame, or None. The array is read-only;
        pass ``copy=True`` if you need to draw on it."""
        with self._lock:
            packet = self._latest
        if packet is not None and copy:
            return replace(packet, frame=packet.frame.copy())
        return packet

    def get_status(self) -> CameraStatus:
        with self._lock:
            latest = self._latest
            return CameraStatus(
                camera_id=self.config.camera_id,
                name=self.config.name,
                camera_type=self.config.camera_type,
                state=self._state,
                source=self.config.safe_source,
                last_frame_timestamp=self._last_frame_ts,
                error=self._error,
                fps=self._compute_fps(),
                frame_width=latest.width if latest else 0,
                frame_height=latest.height if latest else 0,
                frames_captured=self._frames_captured,
                invalid_frames=self._invalid_frames,
                reconnect_attempts=self._reconnect_attempts,
            )

    # ----------------------------------------------------- subclass contract
    @abstractmethod
    def _open_default_capture(self) -> CaptureLike:
        """Create and configure the real OpenCV capture object."""

    def _open_capture(self) -> CaptureLike:
        if self._capture_factory is not None:
            return self._capture_factory(self.config)
        return self._open_default_capture()

    def _configure_common(self, cap: CaptureLike) -> None:
        """Ask the driver to keep a one-frame buffer (best effort)."""
        try:
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except Exception:  # noqa: BLE001 - not every backend supports it
            pass

    # ------------------------------------------------------------- internals
    def _sanitize(self, text: object) -> str:
        return redact_text(text, self._secrets)

    def _set_state(self, state: CameraState) -> None:
        with self._lock:
            self._state = state

    def _note_error(self, message: str) -> None:
        with self._lock:
            self._error = self._sanitize(message)

    def _compute_fps(self) -> float:
        times = self._frame_times
        if len(times) < 2 or time.monotonic() - times[-1] > 2.0:
            return 0.0
        span = times[-1] - times[0]
        return (len(times) - 1) / span if span > 0 else 0.0

    def _prepare(self, frame: np.ndarray) -> np.ndarray:
        width = self.config.max_frame_width
        if width and frame.shape[1] > width:
            height = max(1, round(frame.shape[0] * width / frame.shape[1]))
            frame = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
        frame.flags.writeable = False
        return frame

    def _store_frame(self, frame: object) -> None:
        validated = validate_frame(frame)
        prepared = self._prepare(validated)
        now, mono = time.time(), time.monotonic()
        with self._lock:
            self._sequence += 1
            self._latest = FramePacket(prepared, now, self._sequence, self.config.camera_id)
            self._last_frame_ts = now
            self._frames_captured += 1
            self._frame_times.append(mono)

    def _try_open(self, stop: threading.Event | None = None) -> CaptureLike | None:
        cfg = self.config
        reconnecting = self._connected_once
        self._set_state(CameraState.RECONNECTING if reconnecting else CameraState.CONNECTING)
        if reconnecting:
            with self._lock:
                self._reconnect_attempts += 1
            logger.info(
                "Reconnecting camera %s (%s), attempt %d",
                cfg.camera_id, cfg.safe_source, self._reconnect_attempts,
            )
        else:
            logger.info("Connecting camera %s (%s)", cfg.camera_id, cfg.safe_source)

        cap: CaptureLike | None = None
        try:
            cap = self._open_capture()
            if cap is None or not cap.isOpened():
                raise CameraConnectionError("The video source could not be opened.")
            ok, frame = cap.read()
            if stop is not None and stop.is_set():
                self._release(cap)
                return None
            if not ok:
                raise CameraConnectionError("The source opened but sent no video frame.")
            self._store_frame(frame)
        except Exception as exc:  # noqa: BLE001 - any driver failure is a failed attempt
            self._release(cap)
            self._failed_attempts += 1
            message = self._sanitize(exc) or exc.__class__.__name__
            self._note_error(message)
            logger.warning(
                "Camera %s connection attempt failed (%s): %s",
                cfg.camera_id, cfg.safe_source, message,
            )
            return None

        self._failed_attempts = 0
        self._connected_once = True
        with self._lock:
            self._error = None
            self._state = CameraState.CONNECTED
        self._ready.set()
        logger.info("Camera %s connected (%s)", cfg.camera_id, cfg.safe_source)
        return cap

    def _may_retry(self) -> bool:
        cfg = self.config
        if not self._connected_once:
            return self._failed_attempts < cfg.initial_connect_attempts
        return cfg.max_reconnect_attempts == 0 or self._failed_attempts < cfg.max_reconnect_attempts

    def _give_up(self, stop: threading.Event) -> None:
        with self._lock:
            base = self._error or "Connection failed."
            self._error = f"{base} {self.connection_hint}"
            self._state = CameraState.ERROR
        stop.set()  # this run is over: is_running must be False before callers are released
        self._ready.set()
        logger.error(
            "Camera %s gave up after %d failed attempt(s): %s",
            self.config.camera_id, self._failed_attempts, self._error,
        )

    def _release(self, cap: CaptureLike | None) -> None:
        if cap is None:
            return
        try:
            cap.release()
        except Exception as exc:  # noqa: BLE001
            logger.debug("Error while releasing %s: %s", self.config.camera_id, self._sanitize(exc))

    def _run(self, stop: threading.Event) -> None:
        cfg = self.config
        cap: CaptureLike | None = None
        last_good = time.monotonic()
        wait_before_open = False
        try:
            while not stop.is_set():
                if cap is None:
                    if wait_before_open and stop.wait(cfg.reconnect_interval_s):
                        break
                    wait_before_open = True
                    cap = self._try_open(stop)
                    if stop.is_set():
                        break
                    if cap is None:
                        if not self._may_retry():
                            self._give_up(stop)
                            return
                        continue
                    last_good = time.monotonic()
                    continue

                try:
                    ok, frame = cap.read()
                except Exception as exc:  # noqa: BLE001
                    ok, frame = False, None
                    self._note_error(f"Frame read failed: {exc}")
                if stop.is_set():
                    break
                if ok:
                    try:
                        self._store_frame(frame)
                        last_good = time.monotonic()
                        continue
                    except InvalidFrameError as exc:
                        with self._lock:
                            self._invalid_frames += 1
                        self._note_error(str(exc))
                        logger.warning("Camera %s dropped an invalid frame: %s", cfg.camera_id, exc)

                if time.monotonic() - last_good > cfg.read_timeout_s:
                    logger.warning(
                        "Camera %s delivered no valid frame for %.1fs; reconnecting.",
                        cfg.camera_id, cfg.read_timeout_s,
                    )
                    self._note_error(
                        f"No valid frame for {cfg.read_timeout_s:g} seconds; stream lost."
                    )
                    self._release(cap)
                    cap = None
                    self._failed_attempts = 0
                    with self._lock:
                        self._latest = None  # never serve stale frames to consumers
                        self._frame_times.clear()
                        self._state = CameraState.RECONNECTING
                    continue
                stop.wait(0.02)  # avoid a busy loop on repeated read failures
        except Exception as exc:  # noqa: BLE001 - never let the thread die silently
            logger.exception("Unexpected capture error on camera %s", cfg.camera_id)
            self._note_error(f"Unexpected capture error: {exc.__class__.__name__}")
            self._set_state(CameraState.ERROR)
            stop.set()
            self._ready.set()
        finally:
            self._release(cap)
