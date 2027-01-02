"""Optional microphone acquisition."""
from .audio_capture import AudioCapture, AudioChunk, AudioState, AudioStatus
from .audio_config import AudioConfig
from .audio_device_manager import AudioDeviceInfo, AudioDeviceManager, DeviceDiscovery
from .sound_events import (
    CLASSES,
    RISK_CLASSES,
    AudioEventMonitor,
    HeuristicSoundClassifier,
    ModelSoundClassifier,
    SoundEvent,
    SoundEventConfig,
    classifier_from_env,
)

__all__ = [
    "CLASSES", "RISK_CLASSES", "AudioEventMonitor", "HeuristicSoundClassifier", "ModelSoundClassifier",
    "SoundEvent", "SoundEventConfig", "classifier_from_env",
    "AudioCapture", "AudioChunk", "AudioConfig", "AudioDeviceInfo",
    "AudioDeviceManager", "AudioState", "AudioStatus", "DeviceDiscovery",
]
