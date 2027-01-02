"""Settings loaded from environment variables (and an optional ``.env`` file).

Real environment variables win over ``.env``. Credentials are never stored in
source code; the RTSP URL is excluded from ``repr`` and from :meth:`safe_summary`.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping

from neurofusion.audio.audio_config import AudioConfig
from neurofusion.camera_sources.base_camera import CameraConfig, CameraType
from neurofusion.camera_sources.url_utils import mask_stream_url, validate_rtsp_url
from neurofusion.exceptions import AudioConfigError, CameraConfigError, ConfigError

PROJECT_ROOT = Path(__file__).resolve().parents[1]

_RTSP_TYPES = {"smartphone", "rtsp", "nvr"}


@dataclass(frozen=True)
class Settings:
    rtsp_url: str = field(default="", repr=False)
    default_camera_type: str = "smartphone"
    webcam_index: int = 0
    camera_open_timeout_s: float = 10.0
    camera_read_timeout_s: float = 5.0
    reconnect_interval_s: float = 3.0
    max_reconnect_attempts: int = 0
    max_frame_width: int = 1280
    rtsp_transport: str = "tcp"
    audio_device_index: int | None = None
    audio_sample_rate: int = 16_000
    audio_channels: int = 1
    audio_chunk_seconds: float = 0.5
    log_level: str = "INFO"
    log_file: str = "logs/neurofusion.log"

    def camera_config(
        self,
        camera_type: CameraType | str,
        source: str | int,
        camera_id: str,
        name: str | None = None,
    ) -> CameraConfig:
        """Build a validated CameraConfig using the timeouts from these settings."""
        return CameraConfig(
            camera_id=camera_id,
            name=name or camera_id,
            camera_type=CameraType(camera_type),
            source=source,
            open_timeout_s=self.camera_open_timeout_s,
            read_timeout_s=self.camera_read_timeout_s,
            reconnect_interval_s=self.reconnect_interval_s,
            max_reconnect_attempts=self.max_reconnect_attempts,
            max_frame_width=self.max_frame_width,
            rtsp_transport=self.rtsp_transport,
        )

    def audio_config(self) -> AudioConfig:
        return AudioConfig(
            device_index=self.audio_device_index,
            sample_rate=self.audio_sample_rate,
            channels=self.audio_channels,
            chunk_duration_s=self.audio_chunk_seconds,
        )

    def safe_summary(self) -> dict[str, object]:
        """Settings as a dict that is safe to show in the UI or logs."""
        data = {k: v for k, v in self.__dict__.items() if k != "rtsp_url"}
        data["rtsp_url"] = mask_stream_url(self.rtsp_url) if self.rtsp_url else "(not set)"
        return data


def _read(env: Mapping[str, str], key: str, cast, default, expect: str, minimum=None, maximum=None):
    raw = env.get(key)
    if raw is None or not raw.strip():
        return default
    try:
        value = cast(raw.strip())
    except ValueError:
        raise ConfigError(f"{key} must be {expect}.") from None
    if (minimum is not None and value < minimum) or (maximum is not None and value > maximum):
        raise ConfigError(f"{key} is out of range (must be {expect}).")
    return value


def load_settings(
    env: Mapping[str, str] | None = None,
    dotenv_path: str | os.PathLike[str] | None = None,
    use_dotenv: bool = True,
) -> Settings:
    """Read settings. Pass ``env`` (a dict) in tests to bypass the process environment."""
    if env is None:
        if use_dotenv:
            from dotenv import load_dotenv  # noqa: PLC0415

            load_dotenv(dotenv_path or PROJECT_ROOT / ".env", override=False)
        env = os.environ

    camera_type = (env.get("NEUROFUSION_CAMERA_TYPE") or "smartphone").strip().lower()
    if camera_type not in _RTSP_TYPES | {"webcam"}:
        raise ConfigError("NEUROFUSION_CAMERA_TYPE must be smartphone, rtsp, nvr or webcam.")
    transport = (env.get("NEUROFUSION_RTSP_TRANSPORT") or "tcp").strip().lower()
    if transport not in {"tcp", "udp"}:
        raise ConfigError("NEUROFUSION_RTSP_TRANSPORT must be tcp or udp.")
    audio_index = _read(env, "NEUROFUSION_AUDIO_DEVICE_INDEX", int, None, "a non-negative integer or empty", 0)

    settings = Settings(
        rtsp_url=(env.get("NEUROFUSION_RTSP_URL") or "").strip(),
        default_camera_type=camera_type,
        webcam_index=_read(env, "NEUROFUSION_WEBCAM_INDEX", int, 0, "a non-negative integer", 0),
        camera_open_timeout_s=_read(env, "NEUROFUSION_CAMERA_OPEN_TIMEOUT_S", float, 10.0, "a number from 1 to 120", 1, 120),
        camera_read_timeout_s=_read(env, "NEUROFUSION_CAMERA_READ_TIMEOUT_S", float, 5.0, "a number from 1 to 120", 1, 120),
        reconnect_interval_s=_read(env, "NEUROFUSION_RECONNECT_INTERVAL_S", float, 3.0, "a number from 0.5 to 300", 0.5, 300),
        max_reconnect_attempts=_read(env, "NEUROFUSION_MAX_RECONNECT_ATTEMPTS", int, 0, "an integer >= 0 (0 = unlimited)", 0),
        max_frame_width=_read(env, "NEUROFUSION_MAX_FRAME_WIDTH", int, 1280, "an integer >= 0 (0 = native)", 0, 7680),
        rtsp_transport=transport,
        audio_device_index=audio_index,
        audio_sample_rate=_read(env, "NEUROFUSION_AUDIO_SAMPLE_RATE", int, 16_000, "a whole number of Hz"),
        audio_channels=_read(env, "NEUROFUSION_AUDIO_CHANNELS", int, 1, "a whole number from 1 to 8"),
        audio_chunk_seconds=_read(env, "NEUROFUSION_AUDIO_CHUNK_SECONDS", float, 0.5, "a number of seconds from 0.05 to 5"),
        log_level=(env.get("NEUROFUSION_LOG_LEVEL") or "INFO").strip().upper(),
        log_file=(env.get("NEUROFUSION_LOG_FILE") or "logs/neurofusion.log").strip(),
    )
    if settings.log_level not in {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}:
        raise ConfigError("NEUROFUSION_LOG_LEVEL must be DEBUG, INFO, WARNING, ERROR or CRITICAL.")
    try:
        settings.audio_config()  # fail early on invalid audio settings
    except AudioConfigError as exc:
        raise ConfigError(f"Audio settings in the environment are invalid: {exc}") from None
    if settings.rtsp_url:
        try:
            validated_url = validate_rtsp_url(settings.rtsp_url)
            settings.camera_config("rtsp", validated_url, "env-check")
        except CameraConfigError as exc:
            raise ConfigError(f"NEUROFUSION_RTSP_URL is invalid: {exc}") from None
    return settings
