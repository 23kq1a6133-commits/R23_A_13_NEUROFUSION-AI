"""Microphone discovery and settings validation (wraps ``sounddevice``).

``sounddevice`` needs the PortAudio library. If either is missing the import
fails; that is reported as a normal, displayable error so that audio stays
optional and the camera side keeps working.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

from neurofusion.exceptions import (
    AudioBackendError,
    AudioDeviceError,
    AudioError,
    AudioPermissionError,
    AudioUnavailableError,
)

logger = logging.getLogger(__name__)

PERMISSION_HELP = (
    "Microphone access was denied. On Windows open Settings > Privacy & security > "
    "Microphone and allow microphone access (including for desktop apps), then retry."
)


@dataclass(frozen=True)
class AudioDeviceInfo:
    index: int
    name: str
    max_input_channels: int
    default_sample_rate: float
    host_api: str = ""
    is_default: bool = False

    @property
    def label(self) -> str:
        suffix = f" ({self.host_api})" if self.host_api else ""
        star = " [default]" if self.is_default else ""
        return f"{self.index}: {self.name}{suffix}{star}"


@dataclass(frozen=True)
class DeviceDiscovery:
    """Result of a scan. ``error`` is set when the backend itself is unusable."""

    devices: list[AudioDeviceInfo] = field(default_factory=list)
    default_index: int | None = None
    error: str | None = None

    @property
    def backend_available(self) -> bool:
        return self.error is None


def load_sounddevice() -> Any:
    """Import sounddevice lazily; raise AudioBackendError if unusable."""
    try:
        import sounddevice  # noqa: PLC0415 - lazy on purpose
    except ImportError:
        raise AudioBackendError(
            "The 'sounddevice' package is not installed (pip install sounddevice)."
        ) from None
    except OSError:
        raise AudioBackendError(
            "The PortAudio library could not be loaded, so audio input is unavailable."
        ) from None
    return sounddevice


def classify_audio_error(exc: BaseException) -> AudioError:
    """Translate a PortAudio / OS exception into a friendly AudioError."""
    if isinstance(exc, AudioError):
        return exc
    text = str(exc).lower()
    if any(k in text for k in ("denied", "permission", "not permitted", "privacy")):
        return AudioPermissionError(PERMISSION_HELP)
    if "unanticipated host error" in text:
        return AudioDeviceError(
            "The audio system reported a host error. The microphone may be in use by "
            "another program or blocked in the Windows privacy settings."
        )
    if "sample rate" in text or "number of channels" in text:
        return AudioDeviceError(
            "The selected microphone does not support this sample rate or channel count. "
            "Try 16000 or 44100 Hz with 1 channel."
        )
    if any(k in text for k in ("invalid device", "querying device", "no default", "device unavailable")):
        return AudioUnavailableError("No usable microphone was found (or it was unplugged).")
    return AudioDeviceError(f"Microphone error: {exc}")


class AudioDeviceManager:
    """Lists input devices and validates settings. ``backend`` is injectable for tests."""

    def __init__(self, backend: Any | None = None):
        self._injected = backend

    def get_backend(self) -> Any:
        return self._injected if self._injected is not None else load_sounddevice()

    def discover(self) -> DeviceDiscovery:
        """Scan input devices. Never raises; problems are returned in ``error``."""
        try:
            sd = self.get_backend()
            raw_devices = list(sd.query_devices())
            try:
                host_apis = [h.get("name", "") for h in sd.query_hostapis()]
            except Exception:  # noqa: BLE001
                host_apis = []
            try:
                default_in = sd.default.device[0]
                default_index = int(default_in) if default_in is not None and int(default_in) >= 0 else None
            except Exception:  # noqa: BLE001
                default_index = None
            devices = []
            for position, dev in enumerate(raw_devices):
                channels = int(dev.get("max_input_channels", 0))
                if channels <= 0:
                    continue
                index = int(dev.get("index", position))
                host = dev.get("hostapi")
                devices.append(
                    AudioDeviceInfo(
                        index=index,
                        name=str(dev.get("name", f"Device {index}")),
                        max_input_channels=channels,
                        default_sample_rate=float(dev.get("default_samplerate", 0.0)),
                        host_api=host_apis[host] if isinstance(host, int) and host < len(host_apis) else "",
                        is_default=index == default_index,
                    )
                )
            logger.info("Audio discovery found %d input device(s)", len(devices))
            return DeviceDiscovery(devices, default_index)
        except AudioError as exc:
            logger.warning("Audio backend unavailable: %s", exc)
            return DeviceDiscovery(error=str(exc))
        except Exception as exc:  # noqa: BLE001 - PortAudio can raise many types
            err = classify_audio_error(exc)
            logger.warning("Audio device discovery failed: %s", err)
            return DeviceDiscovery(error=str(err))

    def list_input_devices(self) -> list[AudioDeviceInfo]:
        return self.discover().devices

    def validate_settings(self, device_index: int | None, sample_rate: int, channels: int) -> None:
        """Raise an AudioError if the device cannot open with these settings."""
        sd = self.get_backend()
        try:
            sd.check_input_settings(
                device=device_index, channels=channels, samplerate=sample_rate, dtype="float32"
            )
        except Exception as exc:  # noqa: BLE001
            raise classify_audio_error(exc) from None
