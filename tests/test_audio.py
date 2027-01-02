import numpy as np
import pytest
from conftest import FakeSoundDevice

from neurofusion.audio import AudioCapture, AudioConfig, AudioDeviceManager, AudioState
from neurofusion.audio.audio_capture import validate_audio_block
from neurofusion.audio.audio_device_manager import classify_audio_error, load_sounddevice
from neurofusion.exceptions import (
    AudioBackendError,
    AudioConfigError,
    AudioDeviceError,
    AudioPermissionError,
    AudioUnavailableError,
)


# ------------------------------------------------------------------ config
class TestAudioConfig:
    def test_defaults_and_chunk_frames(self):
        cfg = AudioConfig()
        assert (cfg.sample_rate, cfg.channels, cfg.device_index) == (16000, 1, None)
        assert cfg.chunk_frames == 8000
        assert AudioConfig(sample_rate=44100, chunk_duration_s=0.1).chunk_frames == 4410

    @pytest.mark.parametrize("kwargs", [
        {"sample_rate": 0}, {"sample_rate": 100}, {"sample_rate": 999999}, {"sample_rate": 16000.5},
        {"sample_rate": True}, {"channels": 0}, {"channels": 9}, {"channels": 1.5},
        {"chunk_duration_s": 0}, {"chunk_duration_s": 0.001}, {"chunk_duration_s": 60}, {"chunk_duration_s": "1"},
        {"device_index": -1}, {"device_index": "0"}, {"device_index": True}, {"queue_chunks": 0},
    ])
    def test_invalid_settings_rejected(self, kwargs):
        with pytest.raises(AudioConfigError):
            AudioConfig(**kwargs)


# --------------------------------------------------------- device discovery
class TestDeviceDiscovery:
    def test_lists_only_input_devices_with_metadata(self, fake_sd):
        found = AudioDeviceManager(fake_sd).discover()
        assert found.backend_available and found.default_index == 1
        assert [d.index for d in found.devices] == [1, 2]
        usb = found.devices[0]
        assert usb.name == "USB Microphone" and usb.host_api == "MME" and usb.is_default
        assert "[default]" in usb.label and "MME" in usb.label

    def test_no_microphones(self):
        sd = FakeSoundDevice(devices=[{"name": "Speakers", "index": 0, "hostapi": 0, "max_input_channels": 0}])
        found = AudioDeviceManager(sd).discover()
        assert found.devices == [] and found.error is None

    def test_missing_backend_is_reported_not_raised(self, monkeypatch):
        import neurofusion.audio.audio_device_manager as mod

        def boom():
            raise AudioBackendError("PortAudio missing")

        monkeypatch.setattr(mod, "load_sounddevice", boom)
        found = AudioDeviceManager().discover()
        assert not found.backend_available and "PortAudio" in found.error

    def test_query_failure_is_reported(self, fake_sd):
        def fail():
            raise RuntimeError("Error querying device -1")

        fake_sd.query_devices = fail
        found = AudioDeviceManager(fake_sd).discover()
        assert found.error and found.devices == []

    def test_load_sounddevice_import_errors(self, monkeypatch):
        import builtins

        real_import = builtins.__import__
        for exc, text in ((ImportError("x"), "not installed"), (OSError("PortAudio library not found"), "PortAudio")):
            def fake_import(name, *a, exc=exc, **k):
                if name == "sounddevice":
                    raise exc
                return real_import(name, *a, **k)

            monkeypatch.setattr(builtins, "__import__", fake_import)
            with pytest.raises(AudioBackendError, match=text):
                load_sounddevice()
            monkeypatch.setattr(builtins, "__import__", real_import)

    @pytest.mark.parametrize("message,kind", [
        ("Error opening InputStream: Access is denied", AudioPermissionError),
        ("Permission denied by privacy settings", AudioPermissionError),
        ("Unanticipated host error [PaErrorCode -9999]", AudioDeviceError),
        ("Invalid sample rate", AudioDeviceError),
        ("Invalid number of channels", AudioDeviceError),
        ("Error querying device -1", AudioUnavailableError),
        ("something else", AudioDeviceError),
    ])
    def test_error_classification(self, message, kind):
        err = classify_audio_error(RuntimeError(message))
        assert isinstance(err, kind)

    def test_permission_error_mentions_windows_settings(self):
        assert "Privacy & security" in str(classify_audio_error(RuntimeError("access is denied")))

    def test_validate_settings_translates_errors(self, fake_sd):
        fake_sd.check_error = RuntimeError("Invalid sample rate")
        with pytest.raises(AudioDeviceError):
            AudioDeviceManager(fake_sd).validate_settings(1, 12345, 1)


# ----------------------------------------------------------------- capture
def make_capture(fake_sd, **cfg):
    return AudioCapture(AudioConfig(**cfg), AudioDeviceManager(fake_sd), fake_sd.InputStream)


class TestAudioCapture:
    def test_start_stop_lifecycle(self, fake_sd):
        cap = make_capture(fake_sd, device_index=1, sample_rate=16000, channels=1, chunk_duration_s=0.1)
        status = cap.start()
        assert status.state is AudioState.RUNNING and status.device_name == "USB Microphone"
        stream = fake_sd.streams[0]
        assert stream.active and stream.kwargs["samplerate"] == 16000 and stream.kwargs["blocksize"] == 1600
        assert stream.kwargs["device"] == 1 and stream.kwargs["channels"] == 1
        stream.feed()
        assert cap.get_status().chunks_received == 1
        stopped = cap.stop()
        assert stopped.state is AudioState.STOPPED and not stream.active and stream.closed
        assert cap.get_chunk() is None  # buffered audio discarded on stop

    def test_chunks_are_delivered_in_order_with_metadata(self, fake_sd):
        cap = make_capture(fake_sd, chunk_duration_s=0.1)
        cap.start()
        stream = fake_sd.streams[0]
        for value in (0.1, 0.2, 0.3):
            stream.feed(np.full((1600, 1), value, dtype=np.float32))
        chunks = [cap.get_chunk() for _ in range(3)]
        assert [c.sequence for c in chunks] == [1, 2, 3]
        first = chunks[0]
        assert first.data.dtype == np.float32 and first.data.shape == (1600, 1)
        assert first.sample_rate == 16000 and first.channels == 1 and first.frames == 1600
        assert first.duration_s == pytest.approx(0.1)
        assert first.rms == pytest.approx(0.1, abs=1e-6) and first.peak == pytest.approx(0.1, abs=1e-6)
        assert not first.data.flags.writeable
        assert cap.get_chunk() is None
        cap.stop()

    def test_default_device_used_when_none_selected(self, fake_sd):
        cap = make_capture(fake_sd)
        assert cap.start().device_index == 1
        cap.stop()

    def test_chunk_is_a_copy_of_the_driver_buffer(self, fake_sd):
        cap = make_capture(fake_sd, chunk_duration_s=0.1)
        cap.start()
        buf = np.full((1600, 1), 0.5, dtype=np.float32)
        fake_sd.streams[0].feed(buf)
        buf[:] = 0
        assert cap.get_chunk().peak == pytest.approx(0.5)
        cap.stop()

    def test_queue_is_bounded_and_drops_oldest(self, fake_sd):
        cap = make_capture(fake_sd, chunk_duration_s=0.1, queue_chunks=3)
        cap.start()
        for _ in range(7):
            fake_sd.streams[0].feed()
        status = cap.get_status()
        assert status.chunks_received == 7 and status.chunks_dropped == 4
        assert cap.get_chunk().sequence == 5  # oldest four were discarded
        cap.stop()

    def test_get_chunk_timeout_returns_none(self, fake_sd):
        cap = make_capture(fake_sd)
        cap.start()
        assert cap.get_chunk(timeout=0.05) is None
        cap.stop()

    @pytest.mark.parametrize("bad", [
        np.full((1600, 1), np.nan, dtype=np.float32), np.full((1600, 1), np.inf, dtype=np.float32),
        np.zeros((1600, 2), dtype=np.float32), np.zeros((0, 1), dtype=np.float32), np.zeros(1600, dtype=np.float32),
    ])
    def test_invalid_audio_blocks_are_counted_and_skipped(self, fake_sd, bad):
        cap = make_capture(fake_sd, chunk_duration_s=0.1)
        cap.start()
        fake_sd.streams[0].callback(bad, len(bad), None, None)
        status = cap.get_status()
        assert status.invalid_chunks == 1 and status.chunks_received == 0
        assert cap.get_chunk() is None
        cap.stop()

    def test_input_overflow_flag_is_counted(self, fake_sd):
        class Flags:
            input_overflow = True

            def __bool__(self):
                return True

        cap = make_capture(fake_sd, chunk_duration_s=0.1)
        cap.start()
        fake_sd.streams[0].feed(status=Flags())
        assert cap.get_status().overflows == 1
        cap.stop()

    def test_start_twice_is_idempotent(self, fake_sd):
        cap = make_capture(fake_sd)
        cap.start()
        cap.start()
        assert len(fake_sd.streams) == 1
        cap.stop()

    def test_stop_without_start_is_safe(self, fake_sd):
        assert make_capture(fake_sd).stop().state is AudioState.STOPPED

    def test_restart_after_stop_resets_counters(self, fake_sd):
        cap = make_capture(fake_sd, chunk_duration_s=0.1)
        cap.start()
        fake_sd.streams[0].feed()
        cap.stop()
        cap.start()
        assert cap.get_status().chunks_received == 0 and len(fake_sd.streams) == 2
        cap.stop()

    # ---- failure scenarios
    def test_missing_backend_marks_audio_unavailable(self, monkeypatch):
        import neurofusion.audio.audio_device_manager as mod

        monkeypatch.setattr(mod, "load_sounddevice", lambda: (_ for _ in ()).throw(AudioBackendError("no PortAudio")))
        status = AudioCapture(AudioConfig(), AudioDeviceManager()).start()
        assert status.state is AudioState.UNAVAILABLE and "PortAudio" in status.error

    def test_no_microphone_connected(self):
        sd = FakeSoundDevice(devices=[{"name": "Speakers", "index": 0, "hostapi": 0, "max_input_channels": 0}])
        status = make_capture(sd).start()
        assert status.state is AudioState.UNAVAILABLE and "No usable microphone" in status.error

    def test_selected_device_not_present(self, fake_sd):
        status = make_capture(fake_sd, device_index=9).start()
        assert status.state is AudioState.ERROR and "Microphone 9" in status.error

    def test_output_only_device_rejected(self, fake_sd):
        status = make_capture(fake_sd, device_index=0).start()
        assert status.state is AudioState.ERROR

    def test_too_many_channels_for_device(self, fake_sd):
        status = make_capture(fake_sd, device_index=2, channels=2).start()
        assert status.state is AudioState.ERROR and "1 input channel" in status.error

    def test_permission_denied_on_open(self, fake_sd):
        fake_sd.check_error = RuntimeError("Error opening InputStream: Access is denied")
        status = make_capture(fake_sd).start()
        assert status.state is AudioState.ERROR and "Privacy & security" in status.error

    def test_stream_start_failure_closes_stream(self, fake_sd):
        def factory(**kw):
            s = fake_sd.InputStream(**kw)
            s.start_error = RuntimeError("Unanticipated host error")
            return s

        cap = AudioCapture(AudioConfig(), AudioDeviceManager(fake_sd), factory)
        status = cap.start()
        assert status.state is AudioState.ERROR and fake_sd.streams[0].closed

    def test_unplugged_microphone_detected_via_finished_callback(self, fake_sd):
        cap = make_capture(fake_sd)
        cap.start()
        fake_sd.streams[0].active = False
        fake_sd.streams[0].finished_callback()
        status = cap.get_status()
        assert status.state is AudioState.ERROR and "unplugged" in status.error

    def test_unplugged_microphone_detected_when_stream_inactive(self, fake_sd):
        cap = make_capture(fake_sd)
        cap.start()
        fake_sd.streams[0].active = False
        assert cap.get_status().state is AudioState.ERROR

    def test_stalled_stream_is_reported(self, fake_sd):
        cap = make_capture(fake_sd, chunk_duration_s=0.05)
        cap.start()
        cap._started_mono -= 10  # pretend capture started long ago and never delivered data
        assert cap.get_status().state is AudioState.ERROR

    def test_normal_stop_does_not_look_like_a_failure(self, fake_sd):
        cap = make_capture(fake_sd)
        cap.start()
        stream = fake_sd.streams[0]
        cap.stop()
        stream.finished_callback()
        assert cap.get_status().state is AudioState.STOPPED and cap.get_status().error is None

    def test_audio_is_never_written_to_disk(self, fake_sd, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        cap = make_capture(fake_sd, chunk_duration_s=0.1)
        cap.start()
        for _ in range(5):
            fake_sd.streams[0].feed()
        cap.stop()
        assert list(tmp_path.iterdir()) == []


def test_validate_audio_block_helper():
    good = np.zeros((10, 2), dtype=np.float32)
    assert validate_audio_block(good, 2) is good
    with pytest.raises(ValueError):
        validate_audio_block(good, 1)
