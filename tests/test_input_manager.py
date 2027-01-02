import pytest
from conftest import RTSP_URL, FakeCapture, FakeSoundDevice, rtsp_config, webcam_config

from neurofusion.audio import AudioCapture, AudioDeviceManager, AudioState
from neurofusion.camera_sources import CameraManager, CameraState
from neurofusion.config import Settings
from neurofusion.exceptions import CameraConfigError
from neurofusion.input_manager import InputManager


@pytest.fixture
def manager(fake_sd):
    settings = Settings(rtsp_url=RTSP_URL, camera_open_timeout_s=1, camera_read_timeout_s=1)
    devices = AudioDeviceManager(fake_sd)
    mgr = InputManager.from_settings(
        settings,
        camera_manager=CameraManager(lambda cfg: FakeCapture()),
        device_manager=devices,
        audio_factory=lambda cfg: AudioCapture(cfg, devices, fake_sd.InputStream),
    )
    yield mgr
    mgr.shutdown()


def test_defaults_registered_from_settings(manager):
    ids = {s.camera_id for s in manager.list_camera_sources()}
    assert ids == {"rtsp-default", "webcam-0"}
    assert all("S3cretPass" not in repr(s) for s in manager.list_camera_sources())


def test_connect_get_frame_status_disconnect(manager):
    assert manager.get_camera_status() is None and manager.get_latest_frame() is None
    status = manager.connect_camera("rtsp-default")
    assert status.is_connected and manager.active_camera_id == "rtsp-default"
    assert manager.get_latest_frame().camera_id == "rtsp-default"
    assert manager.get_camera_status().state is CameraState.CONNECTED
    assert manager.disconnect_camera().state is CameraState.DISCONNECTED
    assert manager.get_latest_frame() is None


def test_connecting_another_camera_disconnects_the_previous(manager):
    manager.connect_camera("rtsp-default")
    manager.connect_camera("webcam-0")
    states = {s.camera_id: s.state for s in manager.get_snapshot().cameras}
    assert states["rtsp-default"] is CameraState.DISCONNECTED and states["webcam-0"] is CameraState.CONNECTED


def test_connect_with_new_config_registers_it(manager):
    status = manager.connect_camera(config=rtsp_config(camera_id="nvr-1", camera_type="nvr"))
    assert status.is_connected and manager.active_camera_id == "nvr-1"


def test_connect_errors(manager):
    with pytest.raises(CameraConfigError):
        manager.connect_camera()
    with pytest.raises(CameraConfigError):
        manager.connect_camera("unknown")


def test_disconnect_with_nothing_selected_is_safe(manager):
    assert manager.disconnect_camera() is None
    assert manager.disconnect_camera("unknown") is None


def test_discover_webcams_skips_open_ones(manager, monkeypatch):
    import neurofusion.input_manager as mod

    seen = {}
    monkeypatch.setattr(mod, "discover_webcams", lambda max_index, skip: seen.update(skip=list(skip)) or [1])
    manager.connect_camera("webcam-0")
    assert manager.discover_webcams() == [0, 1] and seen["skip"] == [0]


# ------------------------------------------------------------------- audio
def test_audio_start_chunk_status_stop(manager, fake_sd):
    assert manager.get_audio_status().state is AudioState.STOPPED
    assert manager.get_audio_chunk() is None
    status = manager.start_audio(device_index=1, sample_rate=16000, channels=1, chunk_duration_s=0.1)
    assert status.is_running and status.device_name == "USB Microphone"
    fake_sd.streams[0].feed()
    chunk = manager.get_audio_chunk()
    assert chunk is not None and chunk.sample_rate == 16000
    assert manager.stop_audio().state is AudioState.STOPPED


def test_system_default_microphone_overrides_env_index(fake_sd):
    devices = AudioDeviceManager(fake_sd)
    mgr = InputManager(Settings(audio_device_index=2), device_manager=devices,
                       audio_factory=lambda cfg: AudioCapture(cfg, devices, fake_sd.InputStream))
    assert mgr.start_audio(device_index=None).device_index == 1   # explicit None = system default
    mgr.stop_audio()
    assert mgr.start_audio().device_index == 2                    # not given = value from .env
    mgr.shutdown()


def test_invalid_audio_settings_do_not_raise(manager):
    status = manager.start_audio(sample_rate=5)
    assert status.state is AudioState.ERROR and "Sample rate" in status.error


def test_video_keeps_working_without_any_microphone():
    devices = AudioDeviceManager(FakeSoundDevice(devices=[]))
    mgr = InputManager(Settings(), CameraManager(lambda cfg: FakeCapture()), devices)
    try:
        assert mgr.start_audio().state is AudioState.UNAVAILABLE
        assert mgr.connect_camera(config=webcam_config()).is_connected
        assert mgr.get_latest_frame() is not None
    finally:
        mgr.shutdown()


def test_video_keeps_working_when_audio_backend_is_missing(monkeypatch):
    import neurofusion.audio.audio_device_manager as mod
    from neurofusion.exceptions import AudioBackendError

    monkeypatch.setattr(mod, "load_sounddevice", lambda: (_ for _ in ()).throw(AudioBackendError("PortAudio missing")))
    mgr = InputManager(Settings(), CameraManager(lambda cfg: FakeCapture()))
    try:
        assert mgr.list_audio_devices().error
        assert mgr.start_audio().state is AudioState.UNAVAILABLE
        assert mgr.connect_camera(config=webcam_config()).is_connected
    finally:
        mgr.shutdown()


def test_snapshot_and_shutdown(manager, fake_sd):
    manager.connect_camera("webcam-0")
    manager.start_audio()
    snap = manager.get_snapshot()
    assert snap.active_camera_id == "webcam-0" and snap.audio.is_running
    manager.shutdown()
    assert manager.get_camera_status().state is CameraState.DISCONNECTED
    assert not manager.get_audio_status().is_running


def test_connect_with_identical_config_reuses_existing_camera(manager):
    config = manager.settings.camera_config(
        "webcam", 0, "webcam-0", "Laptop webcam 0"
    )
    original = manager.cameras.get_camera("webcam-0")
    first = manager.connect_camera(config=config)
    assert first.is_connected
    manager.connect_camera(config=config)
    assert manager.cameras.get_camera("webcam-0") is original
    assert manager.get_audio_status().state is AudioState.STOPPED
