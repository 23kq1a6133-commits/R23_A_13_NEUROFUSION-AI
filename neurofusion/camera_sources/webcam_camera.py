"""Laptop / USB webcam source and webcam discovery."""
from __future__ import annotations

import logging
import os
import sys
from typing import Callable, Iterable

import cv2

from .base_camera import BaseCamera, CaptureLike

logger = logging.getLogger(__name__)


def _backend() -> int:
    # DirectShow opens far faster than the default Media Foundation on Windows.
    return cv2.CAP_DSHOW if sys.platform.startswith("win") else cv2.CAP_ANY


class WebcamCamera(BaseCamera):
    connection_hint = (
        "Close other apps that use the camera (Teams, Zoom, browser tabs) and make "
        "sure camera access is allowed in Windows Settings > Privacy & security > Camera."
    )

    def _open_default_capture(self) -> CaptureLike:
        cfg = self.config
        cap = cv2.VideoCapture(int(cfg.source), _backend())
        if cfg.requested_size:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, cfg.requested_size[0])
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg.requested_size[1])
        if os.environ.get("NEUROFUSION_WEBCAM_MJPG", "true").lower() in ("1", "true", "yes"):
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))  # compressed = full frame rate
        try:
            cap.set(cv2.CAP_PROP_FPS, float(os.environ.get("NEUROFUSION_WEBCAM_FPS", "30")))
        except ValueError:
            pass
        self._configure_common(cap)
        return cap


def discover_webcams(
    max_index: int = 4,
    skip: Iterable[int] = (),
    opener: Callable[[int], CaptureLike] | None = None,
) -> list[int]:
    """Probe device indices ``0..max_index`` and return those that open.

    Probing briefly opens each device, so indices in ``skip`` (cameras this
    application already holds) are not touched.
    """
    skipped = set(skip)
    open_device = opener or (lambda index: cv2.VideoCapture(index, _backend()))
    found: list[int] = []
    for index in range(max(0, max_index) + 1):
        if index in skipped:
            continue
        cap = None
        try:
            cap = open_device(index)
            if cap is not None and cap.isOpened():
                found.append(index)
        except Exception as exc:  # noqa: BLE001
            logger.debug("Probing webcam %d failed: %s", index, exc)
        finally:
            if cap is not None:
                try:
                    cap.release()
                except Exception:  # noqa: BLE001
                    pass
    logger.info("Webcam discovery found indices: %s", found)
    return found
