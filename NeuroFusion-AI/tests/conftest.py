"""Shared fakes. No test touches a real camera, microphone or network."""
from __future__ import annotations

import threading
import time
from typing import Any, Callable

import numpy as np
import pytest

from neurofusion.camera_sources import CameraConfig, CameraType

RTSP_URL = "rtsp://admin:S3cretPass@192.168.1.64:554/Streaming/Channels/101"


def make_frame(h: int = 48, w: int = 64, value: int = 7) -> np.ndarray:
    return np.full((h, w, 3), value, dtype=np.uint8)


class FakeCapture:
    """Stands in for cv2.VideoCapture. ``script`` yields (ok, frame) per read."""

    def __init__(self, opened: bool = True, script: Callable[[int], tuple[bool, Any]] | None = None, delay: float = 0.005):
        self.opened = opened
        self.script = script or (lambda n: (True, make_frame()))
        self.delay = delay
        self.reads = 0
        self.released = threading.Event()
        self.props: dict[int, float] = {}

    def isOpened(self) -> bool:  # noqa: N802
        return self.opened and not self.released.is_set()

    def read(self):
        self.reads += 1
        time.sleep(self.delay)
        return self.script(self.reads)

    def release(self) -> None:
        self.released.set()

    def set(self, prop, value) -> bool:
        self.props[prop] = value
        return True


def wait_for(predicate: Callable[[], bool], timeout: float = 3.0, interval: float = 0.01) -> bool:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if predicate():
            return True
        time.sleep(interval)
    return predicate()


def rtsp_config(**overrides) -> CameraConfig:
    params = dict(camera_id="cam1", name="Test cam", camera_type=CameraType.RTSP, source=RTSP_URL,
                  open_timeout_s=1, read_timeout_s=0.4, reconnect_interval_s=0.05)
    params.update(overrides)
    return CameraConfig(**params)


def webcam_config(**overrides) -> CameraConfig:
    params = dict(camera_id="webcam-0", name="Webcam", camera_type=CameraType.WEBCAM, source=0,
                  open_timeout_s=1, read_timeout_s=0.4, reconnect_interval_s=0.05)
    params.update(overrides)
    return CameraConfig(**params)


class FakeStream:
    """Stands in for sounddevice.InputStream; tests call ``feed`` to simulate audio."""

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.callback = kwargs["callback"]
        self.finished_callback = kwargs.get("finished_callback")
        self.active = False
        self.closed = False
        self.start_error: Exception | None = None

    def start(self):
        if self.start_error:
            raise self.start_error
        self.active = True

    def stop(self):
        self.active = False

    def close(self):
        self.closed = True

    def feed(self, block=None, status=None):
        frames, channels = self.kwargs["blocksize"], self.kwargs["channels"]
        data = block if block is not None else np.full((frames, channels), 0.25, dtype=np.float32)
        self.callback(data, len(data), None, status)


class FakeSoundDevice:
    """Minimal ``sounddevice`` replacement."""

    class _Default:
        device = (1, 3)

    default = _Default()

    def __init__(self, devices=None, check_error: Exception | None = None):
        self.devices = devices if devices is not None else [
            {"name": "Speakers", "index": 0, "hostapi": 0, "max_input_channels": 0, "default_samplerate": 48000.0},
            {"name": "USB Microphone", "index": 1, "hostapi": 0, "max_input_channels": 2, "default_samplerate": 44100.0},
            {"name": "Array Mic", "index": 2, "hostapi": 1, "max_input_channels": 1, "default_samplerate": 16000.0},
        ]
        self.check_error = check_error
        self.streams: list[FakeStream] = []

    def query_devices(self):
        return list(self.devices)

    def query_hostapis(self):
        return [{"name": "MME"}, {"name": "WASAPI"}]

    def check_input_settings(self, **kwargs):
        if self.check_error:
            raise self.check_error

    def InputStream(self, **kwargs):  # noqa: N802
        stream = FakeStream(**kwargs)
        self.streams.append(stream)
        return stream


@pytest.fixture
def fake_sd() -> FakeSoundDevice:
    return FakeSoundDevice()
