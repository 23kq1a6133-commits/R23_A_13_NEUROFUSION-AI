import pytest
from conftest import FakeCapture, rtsp_config, webcam_config

from neurofusion.camera_sources import CameraManager, CameraState
from neurofusion.exceptions import CameraConfigError


@pytest.fixture
def manager():
    created = []

    def factory(cfg):
        cap = FakeCapture()
        created.append(cap)
        return cap

    mgr = CameraManager(factory)
    mgr.created = created
    yield mgr
    mgr.shutdown()


def test_register_and_list(manager):
    manager.register(rtsp_config())
    manager.register(webcam_config())
    assert {c.camera_id for c in manager.list_cameras()} == {"cam1", "webcam-0"}
    assert manager.has_camera("cam1") and not manager.has_camera("nope")


def test_duplicate_registration_rejected_unless_replace(manager):
    manager.register(rtsp_config())
    with pytest.raises(CameraConfigError):
        manager.register(rtsp_config())
    manager.register(rtsp_config(name="Renamed"), replace=True)
    assert manager.get_camera("cam1").config.name == "Renamed"


def test_replace_disconnects_old_camera(manager):
    manager.register(rtsp_config())
    manager.connect("cam1")
    first = manager.created[0]
    manager.register(rtsp_config(), replace=True)
    assert first.released.is_set()


def test_unknown_camera_raises(manager):
    for call in (manager.get_camera, manager.connect, manager.disconnect, manager.get_status, manager.get_latest_frame):
        with pytest.raises(CameraConfigError):
            call("missing")


def test_connect_disconnect_and_status(manager):
    manager.register(rtsp_config())
    assert manager.connect("cam1").state is CameraState.CONNECTED
    assert manager.get_latest_frame("cam1") is not None
    assert manager.disconnect("cam1").state is CameraState.DISCONNECTED
    assert manager.get_latest_frame("cam1") is None


def test_multiple_cameras_run_independently(manager):
    manager.register(rtsp_config(camera_id="a"))
    manager.register(rtsp_config(camera_id="b", camera_type="nvr"))
    manager.connect("a")
    manager.connect("b")
    assert all(s.is_connected for s in manager.list_statuses())
    manager.disconnect("a")
    states = {s.camera_id: s.state for s in manager.list_statuses()}
    assert states == {"a": CameraState.DISCONNECTED, "b": CameraState.CONNECTED}


def test_one_failing_camera_does_not_affect_another():
    caps = {"good": FakeCapture(), "bad": FakeCapture(opened=False)}
    mgr = CameraManager(lambda cfg: caps[cfg.camera_id])
    try:
        mgr.register(rtsp_config(camera_id="good"))
        mgr.register(rtsp_config(camera_id="bad"))
        mgr.connect("good")
        mgr.connect("bad")
        assert mgr.get_status("good").is_connected and mgr.get_status("bad").state is CameraState.ERROR
    finally:
        mgr.shutdown()


def test_shutdown_releases_everything(manager):
    manager.register(rtsp_config(camera_id="a"))
    manager.register(rtsp_config(camera_id="b"))
    manager.connect("a")
    manager.connect("b")
    manager.shutdown()
    assert len(manager.created) == 2 and all(c.released.is_set() for c in manager.created)


def test_unregister_removes_and_releases(manager):
    manager.register(rtsp_config())
    manager.connect("cam1")
    manager.unregister("cam1")
    assert not manager.has_camera("cam1") and manager.created[0].released.is_set()
    manager.unregister("cam1")  # idempotent


def test_status_listing_hides_credentials(manager):
    manager.register(rtsp_config())
    text = repr(manager.list_statuses()) + repr(manager.list_cameras())
    assert "S3cretPass" not in text and "admin" not in text
