import numpy as np
import pytest
from conftest import RTSP_URL, FakeCapture, make_frame, rtsp_config, wait_for, webcam_config

from neurofusion.camera_sources import (
    CameraState,
    CameraType,
    RTSPCamera,
    SmartphoneCamera,
    WebcamCamera,
    create_camera,
    discover_webcams,
    is_valid_frame,
    validate_frame,
)
from neurofusion.camera_sources.base_camera import BaseCamera
from neurofusion.exceptions import CameraConfigError, InvalidFrameError


# ------------------------------------------------------------------ config
class TestCameraConfig:
    def test_rtsp_config_defaults(self):
        cfg = rtsp_config()
        assert cfg.camera_type is CameraType.RTSP and cfg.source == RTSP_URL
        assert cfg.safe_source == "rtsp://192.168.1.64:554/..."

    def test_repr_never_contains_credentials(self):
        assert "S3cretPass" not in repr(rtsp_config()) and "admin" not in repr(rtsp_config())

    def test_webcam_config_accepts_index_and_digit_string(self):
        assert webcam_config(source=2).source == 2
        assert webcam_config(source="1").source == 1
        assert webcam_config().safe_source == "device 0"

    @pytest.mark.parametrize("source", [-1, True, "abc", 1.5, None])
    def test_invalid_webcam_index(self, source):
        with pytest.raises(CameraConfigError):
            webcam_config(source=source)

    @pytest.mark.parametrize("source", ["", "http://x/y", "rtsp://", 5, None])
    def test_invalid_rtsp_source(self, source):
        with pytest.raises(CameraConfigError):
            rtsp_config(source=source)

    @pytest.mark.parametrize("field,value", [
        ("open_timeout_s", 0), ("read_timeout_s", -1), ("reconnect_interval_s", 0),
        ("max_reconnect_attempts", -1), ("initial_connect_attempts", 0), ("max_frame_width", 4),
        ("rtsp_transport", "http"), ("requested_size", (0, 480)), ("camera_id", "bad id!"), ("camera_id", ""),
    ])
    def test_invalid_numbers_and_ids(self, field, value):
        with pytest.raises(CameraConfigError):
            rtsp_config(**{field: value})

    def test_unknown_camera_type(self):
        with pytest.raises(CameraConfigError):
            rtsp_config(camera_type="laser")

    def test_type_coerced_from_string_and_name_defaults_to_id(self):
        cfg = rtsp_config(camera_type="nvr", name="  ")
        assert cfg.camera_type is CameraType.NVR and cfg.name == "cam1"

    def test_config_is_immutable(self):
        with pytest.raises(Exception):
            rtsp_config().name = "x"


# ------------------------------------------------------- frame validation
class TestFrameValidation:
    def test_good_frame(self):
        assert validate_frame(make_frame()) is not None and is_valid_frame(make_frame())

    @pytest.mark.parametrize("frame", [
        None, "frame", [[1]], np.zeros((0, 0, 3), np.uint8), np.zeros((48, 64), np.uint8),
        np.zeros((48, 64, 4), np.uint8), np.zeros((48, 64, 3), np.float32), np.zeros((4, 4, 3), np.uint8),
    ])
    def test_bad_frames(self, frame):
        assert not is_valid_frame(frame)
        with pytest.raises(InvalidFrameError):
            validate_frame(frame)


# ----------------------------------------------------- behaviour of cameras
class TestCameraLifecycle:
    def test_connect_success_provides_latest_frame_and_status(self):
        cap = FakeCapture()
        cam = RTSPCamera(rtsp_config(), lambda cfg: cap)
        try:
            assert cam.connect() is True
            assert wait_for(lambda: cam.get_status().frames_captured >= 5)
            packet = cam.get_latest_frame()
            assert packet.frame.shape == (48, 64, 3) and packet.camera_id == "cam1"
            assert not packet.frame.flags.writeable
            status = cam.get_status()
            assert status.state is CameraState.CONNECTED and status.is_connected
            assert status.fps > 0 and status.last_frame_timestamp and status.error is None
            assert (status.frame_width, status.frame_height) == (64, 48)
            assert status.source == "rtsp://192.168.1.64:554/..."
        finally:
            cam.disconnect()

    def test_copy_returns_writable_independent_array(self):
        cam = RTSPCamera(rtsp_config(), lambda cfg: FakeCapture())
        try:
            cam.connect()
            copy = cam.get_latest_frame(copy=True)
            copy.frame[:] = 255
            assert copy.frame.flags.writeable
            assert cam.get_latest_frame().frame.max() != 255
        finally:
            cam.disconnect()

    def test_only_latest_frame_is_kept_sequence_increases(self):
        cam = RTSPCamera(rtsp_config(), lambda cfg: FakeCapture())
        try:
            cam.connect()
            first = cam.get_latest_frame().sequence
            assert wait_for(lambda: cam.get_latest_frame().sequence > first + 3)
        finally:
            cam.disconnect()

    def test_connect_failure_cannot_open(self):
        cam = RTSPCamera(rtsp_config(), lambda cfg: FakeCapture(opened=False))
        assert cam.connect() is False
        status = cam.get_status()
        assert status.state is CameraState.ERROR
        assert "could not be opened" in status.error and "Check the camera IP" in status.error
        assert cam.get_latest_frame() is None

    def test_connect_failure_no_first_frame_releases_device(self):
        cap = FakeCapture(script=lambda n: (False, None))
        cam = RTSPCamera(rtsp_config(), lambda cfg: cap)
        assert cam.connect() is False
        assert cap.released.is_set()
        assert cam.get_status().state is CameraState.ERROR

    def test_factory_exception_never_leaks_credentials(self):
        def boom(cfg):
            raise RuntimeError(f"ffmpeg failed to open {RTSP_URL} (password S3cretPass)")

        cam = RTSPCamera(rtsp_config(), boom)
        cam.connect()
        error = cam.get_status().error
        assert "S3cretPass" not in error and "admin" not in error
        assert "192.168.1.64" in error

    def test_invalid_first_frame_is_a_failed_attempt(self):
        cap = FakeCapture(script=lambda n: (True, np.zeros((48, 64), np.uint8)))
        cam = RTSPCamera(rtsp_config(), lambda cfg: cap)
        assert cam.connect() is False and cap.released.is_set()

    def test_invalid_frames_are_dropped_and_counted_not_stored(self):
        def script(n):
            return (True, None) if n % 2 == 0 else (True, make_frame())

        cam = RTSPCamera(rtsp_config(read_timeout_s=5), lambda cfg: FakeCapture(script=script))
        try:
            cam.connect()
            assert wait_for(lambda: cam.get_status().invalid_frames >= 2)
            assert cam.get_latest_frame() is not None and cam.is_connected
        finally:
            cam.disconnect()

    def test_disconnect_releases_resources_and_clears_frame(self):
        cap = FakeCapture()
        cam = RTSPCamera(rtsp_config(), lambda cfg: cap)
        cam.connect()
        cam.disconnect()
        assert cap.released.is_set()
        assert cam.get_latest_frame() is None
        status = cam.get_status()
        assert status.state is CameraState.DISCONNECTED and status.fps == 0.0
        assert not cam.is_running

    def test_disconnect_without_connect_is_safe(self):
        cam = RTSPCamera(rtsp_config(), lambda cfg: FakeCapture())
        cam.disconnect()
        cam.disconnect()
        assert cam.get_status().state is CameraState.DISCONNECTED

    def test_connect_twice_does_not_open_twice(self):
        opened = []

        def factory(cfg):
            opened.append(1)
            return FakeCapture()

        cam = RTSPCamera(rtsp_config(), factory)
        try:
            cam.connect()
            cam.connect()
            assert len(opened) == 1
        finally:
            cam.disconnect()

    def test_can_reconnect_manually_after_failure(self):
        caps = [FakeCapture(opened=False), FakeCapture()]
        cam = RTSPCamera(rtsp_config(), lambda cfg: caps.pop(0))
        try:
            assert cam.connect() is False
            assert cam.connect() is True
        finally:
            cam.disconnect()


class TestReconnection:
    def test_stream_stall_triggers_reconnect_and_recovery(self):
        caps = []

        def factory(cfg):
            # first capture dies after 5 reads; the second one is healthy
            cap = FakeCapture(script=(lambda n: (True, make_frame()) if n < 5 else (False, None))) if not caps else FakeCapture()
            caps.append(cap)
            return cap

        cam = RTSPCamera(rtsp_config(read_timeout_s=0.3), factory)
        try:
            assert cam.connect()
            assert wait_for(lambda: len(caps) >= 2, 4)
            assert caps[0].released.is_set()
            assert wait_for(lambda: cam.is_connected, 3)
            status = cam.get_status()
            assert status.reconnect_attempts >= 1 and status.error is None
        finally:
            cam.disconnect()

    def test_no_stale_frame_served_while_reconnecting(self):
        def factory(cfg):
            if factory.calls:
                raise OSError("down")
            factory.calls += 1
            return FakeCapture(script=lambda n: (True, make_frame()) if n < 3 else (False, None))

        factory.calls = 0
        cam = RTSPCamera(rtsp_config(read_timeout_s=0.2, reconnect_interval_s=0.1), factory)
        try:
            cam.connect()
            assert wait_for(lambda: cam.get_status().state is CameraState.RECONNECTING, 3)
            assert cam.get_latest_frame() is None
            assert cam.get_status().last_frame_timestamp is not None  # history kept
        finally:
            cam.disconnect()

    def test_reconnect_gives_up_after_max_attempts(self):
        state = {"n": 0}

        def factory(cfg):
            state["n"] += 1
            if state["n"] == 1:
                return FakeCapture(script=lambda n: (True, make_frame()) if n < 3 else (False, None))
            return FakeCapture(opened=False)

        cam = RTSPCamera(rtsp_config(read_timeout_s=0.2, max_reconnect_attempts=2), factory)
        try:
            cam.connect()
            assert wait_for(lambda: cam.get_status().state is CameraState.ERROR, 5)
            assert state["n"] == 3  # 1 success + 2 failed reconnects
        finally:
            cam.disconnect()

    def test_initial_attempts_are_retried_when_configured(self):
        state = {"n": 0}

        def factory(cfg):
            state["n"] += 1
            return FakeCapture(opened=state["n"] >= 3)

        cam = RTSPCamera(rtsp_config(initial_connect_attempts=5), factory)
        try:
            assert cam.connect(timeout=3) is True
            assert state["n"] == 3
        finally:
            cam.disconnect()

    def test_disconnect_during_reconnect_wait_stops_promptly(self):
        cam = RTSPCamera(rtsp_config(initial_connect_attempts=100, reconnect_interval_s=30),
                         lambda cfg: FakeCapture(opened=False))
        cam.connect(wait=False)
        assert wait_for(lambda: cam.get_status().error is not None)
        cam.disconnect(timeout=2)
        assert not cam.is_running


class TestFrameProcessing:
    def test_large_frames_are_downscaled_once(self):
        cam = RTSPCamera(rtsp_config(max_frame_width=320), lambda cfg: FakeCapture(script=lambda n: (True, make_frame(720, 1280))))
        try:
            cam.connect()
            assert cam.get_latest_frame().frame.shape == (180, 320, 3)
        finally:
            cam.disconnect()

    def test_native_resolution_when_limit_is_zero(self):
        cam = RTSPCamera(rtsp_config(max_frame_width=0), lambda cfg: FakeCapture(script=lambda n: (True, make_frame(720, 1280))))
        try:
            cam.connect()
            assert cam.get_latest_frame().frame.shape == (720, 1280, 3)
        finally:
            cam.disconnect()

    def test_read_exception_is_survived(self):
        def script(n):
            if n == 3:
                raise RuntimeError("driver hiccup")
            return True, make_frame()

        cam = RTSPCamera(rtsp_config(read_timeout_s=5), lambda cfg: FakeCapture(script=script))
        try:
            cam.connect()
            assert wait_for(lambda: cam.get_status().frames_captured > 6)
            assert cam.is_connected
        finally:
            cam.disconnect()


class TestSources:
    def test_factory_picks_class_by_type(self):
        assert isinstance(create_camera(rtsp_config(camera_type="rtsp")), RTSPCamera)
        assert isinstance(create_camera(rtsp_config(camera_type="nvr")), RTSPCamera)
        assert isinstance(create_camera(rtsp_config(camera_type="smartphone")), SmartphoneCamera)
        assert isinstance(create_camera(webcam_config()), WebcamCamera)
        for cls in (RTSPCamera, SmartphoneCamera, WebcamCamera):
            assert issubclass(cls, BaseCamera)

    def test_webcam_and_smartphone_work_through_same_interface(self):
        for cfg, cls in ((webcam_config(), WebcamCamera), (rtsp_config(camera_type="smartphone"), SmartphoneCamera)):
            cam = cls(cfg, lambda c: FakeCapture())
            try:
                assert cam.connect() and cam.get_latest_frame() is not None
            finally:
                cam.disconnect()

    def test_smartphone_hint_mentions_wifi(self):
        cam = SmartphoneCamera(rtsp_config(camera_type="smartphone"), lambda c: FakeCapture(opened=False))
        cam.connect()
        assert "same Wi-Fi" in cam.get_status().error

    def test_webcam_hint_mentions_other_apps(self):
        cam = WebcamCamera(webcam_config(), lambda c: FakeCapture(opened=False))
        cam.connect()
        assert "other apps" in cam.get_status().error

    def test_rtsp_default_open_uses_cv2_with_timeouts(self, monkeypatch):
        import cv2

        seen = {}

        def fake_vc(url, backend, params=None):
            seen.update(url=url, backend=backend, params=params)
            return FakeCapture()

        monkeypatch.setattr(cv2, "VideoCapture", fake_vc)
        cam = RTSPCamera(rtsp_config(open_timeout_s=7, read_timeout_s=3))
        try:
            assert cam.connect()
        finally:
            cam.disconnect()
        assert seen["url"] == RTSP_URL and seen["backend"] == cv2.CAP_FFMPEG
        assert seen["params"] == [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 7000, cv2.CAP_PROP_READ_TIMEOUT_MSEC, 3000]

    def test_rtsp_falls_back_when_params_unsupported(self, monkeypatch):
        import cv2

        calls = []

        def fake_vc(url, backend, params=None):
            calls.append(params)
            if params is not None:
                raise TypeError("no params")
            return FakeCapture()

        monkeypatch.setattr(cv2, "VideoCapture", fake_vc)
        cam = RTSPCamera(rtsp_config())
        try:
            assert cam.connect()
        finally:
            cam.disconnect()
        assert calls[0] is not None and calls[1] is None

    def test_webcam_default_open_sets_requested_size(self, monkeypatch):
        import cv2

        holder = {}

        def fake_vc(index, backend=None):
            holder["cap"] = FakeCapture()
            holder["index"] = index
            return holder["cap"]

        monkeypatch.setattr(cv2, "VideoCapture", fake_vc)
        cam = WebcamCamera(webcam_config(source=2, requested_size=(640, 480)))
        try:
            assert cam.connect()
        finally:
            cam.disconnect()
        assert holder["index"] == 2
        assert holder["cap"].props[cv2.CAP_PROP_FRAME_WIDTH] == 640
        assert holder["cap"].props[cv2.CAP_PROP_FRAME_HEIGHT] == 480

    def test_discover_webcams_skips_busy_and_releases_probes(self):
        probes = {}

        def opener(i):
            probes[i] = FakeCapture(opened=i in (0, 2))
            return probes[i]

        assert discover_webcams(3, skip=[2], opener=opener) == [0]
        assert 2 not in probes and all(p.released.is_set() for p in probes.values())

    def test_discover_webcams_survives_errors(self):
        def opener(i):
            raise OSError("no such device")

        assert discover_webcams(2, opener=opener) == []


def test_reconnect_does_not_start_a_second_thread_while_old_read_is_blocked():
    import threading

    release_read = threading.Event()
    factory_calls = {"count": 0}

    class BlockingCapture(FakeCapture):
        def read(self):
            self.reads += 1
            if self.reads == 1:
                return True, make_frame()
            release_read.wait(5)
            return True, make_frame()

    def factory(cfg):
        factory_calls["count"] += 1
        return BlockingCapture()

    cam = WebcamCamera(webcam_config(open_timeout_s=1, read_timeout_s=1), factory)
    try:
        assert cam.connect(timeout=1)
        assert wait_for(lambda: cam.thread_alive)
        cam.disconnect(timeout=0.05)
        assert cam.thread_alive  # simulated driver is still inside read()

        # A second connect must not create a competing capture thread.
        assert cam.connect(timeout=0.05) is False
        assert factory_calls["count"] == 1

        release_read.set()
        assert wait_for(lambda: not cam.thread_alive, timeout=2)
        assert cam.connect(timeout=1)
        assert factory_calls["count"] == 2
    finally:
        release_read.set()
        cam.disconnect(timeout=1)



def test_smartphone_accepts_http_and_https():
    for url in ("http://192.168.1.20:8080/video", "https://phone.local/live"):
        cfg = rtsp_config(camera_type="smartphone", source=url)
        assert cfg.source == url


def test_smartphone_http_safe_source_hides_secrets():
    url = "http://admin:SecretPass@192.168.1.20:8080/video?token=private"
    cfg = rtsp_config(camera_type="smartphone", source=url)
    assert cfg.safe_source == "http://192.168.1.20:8080/..."
    assert "SecretPass" not in cfg.safe_source


@pytest.mark.parametrize("camera_type", ["rtsp", "nvr"])
def test_cctv_and_nvr_still_reject_http(camera_type):
    with pytest.raises(CameraConfigError):
        rtsp_config(camera_type=camera_type, source="http://192.168.1.20/video")
