import logging

import pytest
from conftest import RTSP_URL

from neurofusion.camera_sources import CameraType
from neurofusion.config import Settings, load_settings
from neurofusion.exceptions import ConfigError
from neurofusion.logging_setup import MemoryLogHandler, RedactingFormatter


def test_defaults_without_environment():
    s = load_settings(env={})
    assert s.rtsp_url == "" and s.webcam_index == 0 and s.rtsp_transport == "tcp"
    assert s.camera_open_timeout_s == 10 and s.reconnect_interval_s == 3
    assert (s.audio_sample_rate, s.audio_channels, s.audio_chunk_seconds, s.audio_device_index) == (16000, 1, 0.5, None)


def test_values_are_read_from_environment():
    s = load_settings(env={
        "NEUROFUSION_RTSP_URL": f"  {RTSP_URL}  ", "NEUROFUSION_CAMERA_TYPE": "NVR", "NEUROFUSION_WEBCAM_INDEX": "2",
        "NEUROFUSION_CAMERA_OPEN_TIMEOUT_S": "7.5", "NEUROFUSION_CAMERA_READ_TIMEOUT_S": "4",
        "NEUROFUSION_RECONNECT_INTERVAL_S": "1.5", "NEUROFUSION_MAX_RECONNECT_ATTEMPTS": "9",
        "NEUROFUSION_AUDIO_DEVICE_INDEX": "3", "NEUROFUSION_AUDIO_SAMPLE_RATE": "44100",
        "NEUROFUSION_AUDIO_CHANNELS": "2", "NEUROFUSION_AUDIO_CHUNK_SECONDS": "0.25",
        "NEUROFUSION_MAX_FRAME_WIDTH": "0", "NEUROFUSION_RTSP_TRANSPORT": "UDP",
    })
    assert s.rtsp_url == RTSP_URL and s.default_camera_type == "nvr" and s.webcam_index == 2
    assert (s.camera_open_timeout_s, s.camera_read_timeout_s, s.reconnect_interval_s) == (7.5, 4, 1.5)
    assert s.max_reconnect_attempts == 9 and s.audio_device_index == 3 and s.rtsp_transport == "udp"
    assert s.audio_config().sample_rate == 44100 and s.audio_config().chunk_frames == 11025


@pytest.mark.parametrize("env", [
    {"NEUROFUSION_WEBCAM_INDEX": "abc"}, {"NEUROFUSION_WEBCAM_INDEX": "-1"},
    {"NEUROFUSION_CAMERA_OPEN_TIMEOUT_S": "0"}, {"NEUROFUSION_CAMERA_OPEN_TIMEOUT_S": "fast"},
    {"NEUROFUSION_RECONNECT_INTERVAL_S": "0.1"}, {"NEUROFUSION_CAMERA_TYPE": "laser"},
    {"NEUROFUSION_RTSP_TRANSPORT": "http"}, {"NEUROFUSION_LOG_LEVEL": "LOUD"},
    {"NEUROFUSION_AUDIO_SAMPLE_RATE": "10"}, {"NEUROFUSION_AUDIO_CHANNELS": "0"},
    {"NEUROFUSION_AUDIO_CHUNK_SECONDS": "99"}, {"NEUROFUSION_AUDIO_DEVICE_INDEX": "x"},
    {"NEUROFUSION_RTSP_URL": "http://not-rtsp"},
])
def test_invalid_values_raise_config_error(env):
    with pytest.raises(ConfigError):
        load_settings(env=env)


def test_invalid_url_error_does_not_echo_url():
    with pytest.raises(ConfigError) as err:
        load_settings(env={"NEUROFUSION_RTSP_URL": "http://admin:S3cretPass@host:bad/x"})
    assert "S3cretPass" not in str(err.value)


def test_repr_and_summary_hide_credentials():
    s = load_settings(env={"NEUROFUSION_RTSP_URL": RTSP_URL})
    for text in (repr(s), str(s.safe_summary())):
        assert "S3cretPass" not in text and "admin" not in text
    assert s.safe_summary()["rtsp_url"] == "rtsp://192.168.1.64:554/..."
    assert load_settings(env={}).safe_summary()["rtsp_url"] == "(not set)"


def test_camera_config_uses_settings_timeouts():
    s = Settings(camera_open_timeout_s=4, camera_read_timeout_s=2, reconnect_interval_s=1, max_frame_width=640)
    cfg = s.camera_config(CameraType.RTSP, RTSP_URL, "x")
    assert (cfg.open_timeout_s, cfg.read_timeout_s, cfg.reconnect_interval_s, cfg.max_frame_width) == (4, 2, 1, 640)


def test_dotenv_file_is_read_and_real_env_wins(tmp_path, monkeypatch):
    env_file = tmp_path / ".env"
    env_file.write_text("NEUROFUSION_WEBCAM_INDEX=3\nNEUROFUSION_AUDIO_CHANNELS=2\n")
    monkeypatch.delenv("NEUROFUSION_WEBCAM_INDEX", raising=False)
    monkeypatch.setenv("NEUROFUSION_AUDIO_CHANNELS", "1")
    s = load_settings(dotenv_path=env_file)
    assert s.webcam_index == 3 and s.audio_channels == 1
    monkeypatch.delenv("NEUROFUSION_WEBCAM_INDEX", raising=False)


def test_env_example_has_no_real_credentials():
    from pathlib import Path

    text = (Path(__file__).resolve().parents[1] / ".env.example").read_text()
    assert "NEUROFUSION_RTSP_URL=\n" in text
    for line in text.splitlines():
        if line.startswith("NEUROFUSION_RTSP_URL"):
            assert line.strip() == "NEUROFUSION_RTSP_URL="


# ----------------------------------------------------------------- logging
def _record(msg, *args, level=logging.INFO):
    return logging.LogRecord("neurofusion.test", level, __file__, 1, msg, args, None)


def test_formatter_redacts_urls_in_messages_and_args():
    out = RedactingFormatter("%(message)s").format(_record("open %s now", RTSP_URL))
    assert "S3cretPass" not in out and "admin" not in out and "192.168.1.64" in out


def test_formatter_redacts_tracebacks():
    try:
        raise RuntimeError(f"failed for {RTSP_URL}")
    except RuntimeError:
        import sys

        rec = logging.LogRecord("n", logging.ERROR, __file__, 1, "boom", (), sys.exc_info())
    assert "S3cretPass" not in RedactingFormatter("%(message)s").format(rec)


def test_memory_handler_keeps_recent_entries_and_filters_levels():
    handler = MemoryLogHandler(capacity=3)
    for i in range(5):
        handler.handle(_record(f"info {i}"))
    handler.handle(_record("careful", level=logging.WARNING))
    assert len(handler.get_entries()) == 3
    assert [e.message.endswith("careful") for e in handler.get_errors()] == [True]
    handler.clear()
    assert handler.get_entries() == []


def test_memory_handler_redacts_secrets():
    handler = MemoryLogHandler()
    handler.handle(_record("connecting to %s", RTSP_URL))
    assert "S3cretPass" not in handler.get_entries()[0].message
