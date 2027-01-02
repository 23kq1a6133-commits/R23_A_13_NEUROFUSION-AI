"""Exception hierarchy for the acquisition module.

Error messages raised from this package must never contain RTSP credentials.
"""
from __future__ import annotations


class NeuroFusionError(Exception):
    """Base class for all NeuroFusion-AI errors."""


class ConfigError(NeuroFusionError, ValueError):
    """An environment variable or setting is invalid."""


class CameraError(NeuroFusionError):
    """Base class for camera errors."""


class CameraConfigError(CameraError, ValueError):
    """A camera configuration (URL, index, timeout...) is invalid."""


class CameraConnectionError(CameraError):
    """The camera stream could not be opened or read."""


class InvalidFrameError(CameraError):
    """A frame returned by a capture device failed validation."""


class AudioError(NeuroFusionError):
    """Base class for audio errors."""


class AudioConfigError(AudioError, ValueError):
    """An audio setting (sample rate, channels...) is invalid."""


class AudioBackendError(AudioError):
    """The audio backend (sounddevice / PortAudio) is not usable."""


class AudioDeviceError(AudioError):
    """A microphone is missing, unsupported or failed."""


class AudioPermissionError(AudioDeviceError):
    """The operating system denied access to the microphone."""


class AudioUnavailableError(AudioDeviceError):
    """No microphone is present (audio is optional, so this is not fatal)."""
