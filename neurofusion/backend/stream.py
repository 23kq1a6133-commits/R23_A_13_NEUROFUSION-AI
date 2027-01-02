
"""Camera-specific MJPEG stream with optional AI annotations."""

import os
import secrets
import threading
import time
from collections import OrderedDict

import cv2

_REG = OrderedDict()
_EXP = {}
_LOCK = threading.Lock()

MAX_STREAMS = 50
TOKEN_TTL_S = float(os.environ.get("NF_STREAM_TOKEN_TTL_S", 12 * 3600))
BOUNDARY = b"frame"


def register(manager, engine=None, camera_id=None):
    """Register a stream for one selected camera."""
    selected_id = camera_id or getattr(manager, "active_camera_id", None)

    if selected_id is None:
        raise ValueError("No active camera selected.")

    if not manager.cameras.has_camera(selected_id):
        raise ValueError(f"Unknown camera ID: {selected_id}")

    status = manager.get_camera_status(selected_id)

    if status is None or not status.is_connected:
        raise ValueError(f"Camera {selected_id} is not connected.")

    token = secrets.token_urlsafe(24)
    now = time.time()

    with _LOCK:
        expired = [
            key for key, expiry in _EXP.items()
            if expiry <= now
        ]

        for key in expired:
            _REG.pop(key, None)
            _EXP.pop(key, None)

        _REG[token] = (manager, engine, selected_id)
        _EXP[token] = now + TOKEN_TTL_S

        while len(_REG) > MAX_STREAMS:
            old_token, _ = _REG.popitem(last=False)
            _EXP.pop(old_token, None)

    return token


def lookup(token):
    """Return a registered stream if its token is valid."""
    with _LOCK:
        if _EXP.get(token, 0) <= time.time():
            _REG.pop(token, None)
            _EXP.pop(token, None)
            return None

        return _REG.get(token)


def _raw_frame(manager, camera_id):
    packet = manager.get_latest_frame(camera_id=camera_id)

    if packet is None:
        return None, None

    age = time.time() - packet.timestamp

    if age < -1.0 or age > 5.0:
        return None, None

    return packet.frame.copy(), (packet.sequence, packet.camera_id)


def _annotated_frame(engine, camera_id, sequence):
    """Return an annotated frame only when it matches this camera."""
    if engine is None or not engine.is_running:
        return None

    latest = engine.latest()

    if latest is None:
        return None

    annotated, result = latest

    if result.camera_id != camera_id:
        return None

    # Avoid showing an older inference result over a much newer frame.
    if sequence - result.sequence > 30:
        return None

    return annotated.copy()


def mjpeg(
    entry,
    fps=20.0,
    max_width=960,
    quality=75,
    should_stop=lambda: False,
):
    """Generate a camera-specific MJPEG stream with AI overlays."""
    if len(entry) == 3:
        manager, engine, camera_id = entry
    else:
        manager, engine = entry
        camera_id = getattr(manager, "active_camera_id", None)

    if camera_id is None:
        return

    period = 1.0 / max(float(fps), 1.0)
    last_key = None

    params = [
        int(cv2.IMWRITE_JPEG_QUALITY),
        int(quality),
    ]

    while not should_stop():
        started = time.monotonic()

        try:
            raw, key = _raw_frame(manager, camera_id)

            if raw is None or key == last_key:
                time.sleep(0.02)
                continue

            last_key = key

            annotated = _annotated_frame(
                engine,
                camera_id,
                key[0],
            )

            frame = annotated if annotated is not None else raw

            if frame.shape[1] > max_width:
                height = max(
                    1,
                    round(frame.shape[0] * max_width / frame.shape[1]),
                )

                frame = cv2.resize(
                    frame,
                    (max_width, height),
                    interpolation=cv2.INTER_AREA,
                )

            success, buffer = cv2.imencode(
                ".jpg",
                frame,
                params,
            )

            if not success:
                time.sleep(0.02)
                continue

            data = buffer.tobytes()

            yield (
                b"--" + BOUNDARY + b"\r\n"
                b"Content-Type: image/jpeg\r\n"
                b"Content-Length: "
                + str(len(data)).encode()
                + b"\r\n\r\n"
                + data
                + b"\r\n"
            )

        except (cv2.error, ValueError, RuntimeError):
            time.sleep(0.1)
            continue

        elapsed = time.monotonic() - started
        time.sleep(max(0.0, period - elapsed))
