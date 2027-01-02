
"""Streamlit monitoring dashboard for Module 1 (camera and audio acquisition).

Run from the project root: python -m streamlit run dashboard/app.py
"""
from __future__ import annotations

import hashlib
import atexit
import base64
import inspect
import logging
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2
import streamlit as st

from dashboard import styles
from dashboard.auto import autostart, risk_banner
from dashboard.behaviour_panel import render_behaviour
from dashboard.crowd_panel import render_crowd
from dashboard.detection_panel import render_detection
from dashboard.upload_panel import render_uploads
from dashboard.fusion_panel import render_fusion
from dashboard.tracking_panel import render_tracking
from neurofusion.audio import AudioState, AudioStatus
from neurofusion.backend.context import CTX
from neurofusion.camera_sources import CameraState, CameraStatus, CameraType
from neurofusion.config import Settings, load_settings
from neurofusion.exceptions import CameraConfigError, NeuroFusionError
from neurofusion.input_manager import InputManager
from neurofusion.logging_setup import MemoryLogHandler, setup_logging


DISPLAY_MAX_WIDTH = 800

CAMERA_TYPES = [
    CameraType.SMARTPHONE,
    CameraType.RTSP,
    CameraType.NVR,
    CameraType.WEBCAM,
]

REFRESH_CHOICES = {
    "Smooth (10 per second)": 0.1,
    "Balanced (5 per second)": 0.2,
    "Light (2 per second)": 0.5,
}

SAMPLE_RATES = [8000, 16000, 22050, 44100, 48000]
CHUNK_SECONDS = [0.1, 0.25, 0.5, 1.0, 2.0]

_STRETCH = (
    {"width": "stretch"}
    if "width" in inspect.signature(st.button).parameters
    else {"use_container_width": True}
)

CAMERA_TONES = {
    CameraState.CONNECTED: "ok",
    CameraState.CONNECTING: "warn",
    CameraState.RECONNECTING: "warn",
    CameraState.ERROR: "bad",
    CameraState.DISCONNECTED: "idle",
}

AUDIO_TONES = {
    AudioState.RUNNING: "ok",
    AudioState.STOPPED: "idle",
    AudioState.UNAVAILABLE: "warn",
    AudioState.ERROR: "bad",
}


@dataclass
class Runtime:
    settings: Settings
    manager: InputManager
    log_handler: MemoryLogHandler
    warnings: list[str]


def _shutdown_quietly(manager: InputManager) -> None:
    logging.raiseExceptions = False
    manager.shutdown()


@st.cache_resource(show_spinner=False)
def get_runtime(user_id: str) -> Runtime:
    warnings: list[str] = []

    try:
        settings = load_settings()
    except NeuroFusionError as exc:
        warnings.append(
            f"Configuration problem: {exc} Built-in defaults are being used."
        )
        settings = Settings()

    log_file = Path(settings.log_file)

    if not log_file.is_absolute():
        log_file = PROJECT_ROOT / log_file

    handler = setup_logging(settings.log_level, log_file)
    manager = InputManager.from_settings(settings)

    atexit.register(_shutdown_quietly, manager)

    logging.getLogger("neurofusion.dashboard").info(
        "Dashboard runtime started"
    )

    return Runtime(settings, manager, handler, warnings)


# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------

def fmt_age(age: float | None) -> str:
    if age is None:
        return "never"

    return "just now" if age < 0.5 else f"{age:.1f} s ago"


def camera_state_label(
    status: CameraStatus | None,
) -> tuple[str, str]:

    if status is None:
        return "Not selected", "idle"

    labels = {
        CameraState.CONNECTED: "Connected",
        CameraState.CONNECTING: "Connecting",
        CameraState.RECONNECTING: "Reconnecting",
        CameraState.ERROR: "Failed",
        CameraState.DISCONNECTED: "Disconnected",
    }

    return labels[status.state], CAMERA_TONES[status.state]


def audio_state_label(status: AudioStatus) -> tuple[str, str]:

    labels = {
        AudioState.RUNNING: "Listening",
        AudioState.STOPPED: "Stopped",
        AudioState.UNAVAILABLE: "Unavailable",
        AudioState.ERROR: "Failed",
    }

    return labels[status.state], AUDIO_TONES[status.state]


def level_db(rms: float) -> float:
    return 20 * math.log10(max(rms, 1e-6))


# ------------------------------------------------------------------
# Live status panels
# ------------------------------------------------------------------

def render_status_strip(rt: Runtime) -> None:

    cam = rt.manager.get_camera_status()
    audio = rt.manager.get_audio_status()

    if (
        audio.state is AudioState.ERROR
        and "No audio received" in (audio.error or "")
        and time.time() - st.session_state.get("mic_retry_at", 0) > 15
    ):
        st.session_state["mic_retry_at"] = time.time()
        audio = rt.manager.start_audio()

    cam_label, cam_tone = camera_state_label(cam)
    aud_label, aud_tone = audio_state_label(audio)

    cam_detail = (
        f"{cam.name}, {cam.source}"
        if cam
        else "Choose a source and connect."
    )

    fps = (
        f"{cam.fps:.1f} frames/s"
        if cam and cam.is_connected
        else "No capture"
    )

    size = (
        f"{cam.frame_width} x {cam.frame_height}"
        if cam and cam.frame_width
        else ""
    )

    mic = audio.device_name or (
        "Optional" if audio.state is AudioState.STOPPED else ""
    )

    st.markdown(
        '<div class="nf-tiles">'
        + styles.tile(
            "Camera",
            styles.pill(cam_label, cam_tone),
            cam_detail,
        )
        + styles.tile(
            "Microphone",
            styles.pill(aud_label, aud_tone),
            mic,
        )
        + styles.tile(
            "Capture rate",
            styles.esc(fps),
            size,
        )
        + "</div>",
        unsafe_allow_html=True,
    )


def render_video(
    rt: Runtime,
    show_frame: bool = True,
) -> None:

    manager = rt.manager

    status = manager.get_camera_status()

    packet = (
        manager.get_latest_frame()
        if status and status.is_connected
        else None
    )

    if packet is not None and not show_frame:
        pass

    elif packet is not None:

        # Always display the newest camera frame.
        # Do not replace it with an older AI-processed frame.
        frame = packet.frame

        if frame.shape[1] > DISPLAY_MAX_WIDTH:
            height = round(
                frame.shape[0] * DISPLAY_MAX_WIDTH / frame.shape[1]
            )

            frame = cv2.resize(
                frame,
                (DISPLAY_MAX_WIDTH, height),
                interpolation=cv2.INTER_AREA,
            )

        encoded_ok, encoded = cv2.imencode(
            ".jpg",
            frame,
            [int(cv2.IMWRITE_JPEG_QUALITY), 75],
        )

        if encoded_ok:

            image_b64 = base64.b64encode(
                encoded.tobytes()
            ).decode("ascii")

            st.markdown(
                '<div class="nf-live-frame">'
                f'<img src="data:image/jpeg;base64,{image_b64}" '
                'alt="Live camera frame" '
                'style="display:block;width:100%;height:auto;'
                'max-height:68vh;object-fit:contain;'
                'background:#050b17;border-radius:8px;" />'
                '</div>',
                unsafe_allow_html=True,
            )

            age_seconds = max(
                0.0,
                time.time() - packet.timestamp,
            )

            st.caption(
                f"Frame #{packet.sequence} · "
                f"{packet.width} × {packet.height} · "
                f"captured {age_seconds:.1f}s ago · raw camera feed"
            )

        else:
            st.warning(
                "The camera supplied a frame, "
                "but it could not be encoded for display."
            )

    elif (
        status is None
        or status.state is CameraState.DISCONNECTED
    ):

        st.markdown(
            styles.stage_message(
                "No video yet",
                "Choose a source on the right, then press Connect.",
            ),
            unsafe_allow_html=True,
        )

    elif status.state is CameraState.CONNECTING:

        st.markdown(
            styles.stage_message(
                "Connecting",
                f"Opening {status.source}",
            ),
            unsafe_allow_html=True,
        )

    elif status.state is CameraState.RECONNECTING:

        body = (
            f"Attempt {status.reconnect_attempts}. "
            f"{status.error or ''}"
        ).strip()

        st.markdown(
            styles.stage_message(
                "Signal lost, reconnecting",
                body,
            ),
            unsafe_allow_html=True,
        )

    else:

        st.markdown(
            styles.stage_message(
                "Could not connect",
                status.error or "",
            ),
            unsafe_allow_html=True,
        )

    shown = status is not None

    stats = [
        (
            "Frame size",
            (
                f"{status.frame_width} x {status.frame_height}"
                if shown and status.frame_width
                else "-"
            ),
        ),
        (
            "Capture rate",
            (
                f"{status.fps:.1f} frames/s"
                if shown and status.is_connected
                else "-"
            ),
        ),
        (
            "Last frame",
            (
                fmt_age(status.last_frame_age_s)
                if shown
                else "-"
            ),
        ),
        (
            "Frames / reconnects",
            (
                f"{status.frames_captured} / "
                f"{status.reconnect_attempts}"
                if shown
                else "-"
            ),
        ),
    ]

    st.markdown(
        '<div class="nf-stats">'
        + "".join(
            styles.stat(key, value)
            for key, value in stats
        )
        + "</div>",
        unsafe_allow_html=True,
    )


def render_audio_status(rt: Runtime) -> None:

    status = rt.manager.get_audio_status()

    label, tone = audio_state_label(status)

    st.markdown(
        styles.pill(label, tone),
        unsafe_allow_html=True,
    )

    rows = [
        ("Microphone", status.device_name or "Not selected"),
        (
            "Device index",
            "-" if status.device_index is None else str(status.device_index),
        ),
        ("Sample rate", f"{status.sample_rate} Hz"),
        ("Channels", str(status.channels)),
        (
            "Chunk",
            f"{status.chunk_duration_s:g} s ({status.chunk_frames} samples)",
        ),
        (
            "Chunks received",
            f"{status.chunks_received} (dropped {status.chunks_dropped})",
        ),
    ]

    st.markdown(
        styles.key_values(rows),
        unsafe_allow_html=True,
    )

    if status.is_running:
        db = level_db(status.level_rms)

        st.progress(
            min(1.0, max(0.0, (db + 60) / 60)),
            text=f"Input level {db:.0f} dBFS",
        )

    if status.error:
        st.markdown(
            f'<div class="nf-error">{styles.esc(status.error)}</div>',
            unsafe_allow_html=True,
        )


def render_monitor(rt: Runtime) -> None:

    snapshot = rt.manager.get_snapshot()

    tab_status, tab_errors, tab_logs = st.tabs(
        ["System status", "Recent errors", "Logs"]
    )

    with tab_status:

        rows = [
            {
                "Camera": c.name,
                "Type": c.camera_type.label,
                "State": c.state.value,
                "Source": c.source,
                "Frames/s": round(c.fps, 1),
                "Frames": c.frames_captured,
                "Reconnects": c.reconnect_attempts,
                "Last frame": c.last_frame_iso or "-",
            }
            for c in snapshot.cameras
        ]

        st.dataframe(rows, hide_index=True)

        a = snapshot.audio

        st.caption(
            f"Audio: {a.state.value}; "
            f"{a.chunks_received} chunks received, "
            f"{a.chunks_dropped} dropped, "
            f"{a.invalid_chunks} invalid, "
            f"{a.overflows} overflows. "
            "Audio is never saved to disk."
        )

    with tab_errors:

        errors = list(reversed(snapshot.recent_errors))

        if not errors:
            st.success(
                "No warnings or errors since the dashboard started."
            )

        for entry in errors:
            st.text(entry.line())

    with tab_logs:

        level = st.selectbox(
            "Show",
            ["All", "Warnings and errors"],
            key="log_filter",
            label_visibility="collapsed",
        )

        entries = rt.log_handler.get_entries(
            logging.WARNING if level != "All" else logging.NOTSET,
            80,
        )

        st.code(
            "\n".join(e.line() for e in reversed(entries))
            or "No log entries yet.",
            language=None,
        )


# ------------------------------------------------------------------
# Camera controls
# ------------------------------------------------------------------

def camera_controls(rt: Runtime) -> None:

    s = rt.settings
    manager = rt.manager

    default_type = CameraType(s.default_camera_type)

    ctype = st.selectbox(
        "Source type",
        CAMERA_TYPES,
        index=CAMERA_TYPES.index(default_type),
        format_func=lambda t: t.label,
        key="cam_type",
    )

    if ctype.is_rtsp:

        url_label = (
            "Smartphone HTTP / RTSP URL"
            if ctype is CameraType.SMARTPHONE
            else "RTSP / NVR URL"
        )

        url_placeholder = (
            "http://192.168.1.20:8080/video"
            if ctype is CameraType.SMARTPHONE
            else "rtsp://username:password@camera-address/stream"
        )

        source: str | int = st.text_input(
            url_label,
            value=s.rtsp_url,
            type="password",
            key="rtsp_url",
            placeholder=url_placeholder,
            help=(
                "Stream credentials are hidden. "
                "Do not share camera passwords."
            ),
        )

        if s.rtsp_url and source == s.rtsp_url:

            from neurofusion.camera_sources import mask_stream_url

            st.caption(
                "Loaded from NEUROFUSION_RTSP_URL: "
                + mask_stream_url(s.rtsp_url)
            )

    else:

        indices = st.session_state.setdefault(
            "webcam_indices",
            [s.webcam_index],
        )

        source = st.selectbox(
            "Webcam",
            indices,
            format_func=lambda i: f"Webcam {i}",
            key="webcam_choice",
        )

        if st.button(
            "Scan for webcams",
            key="scan_webcams",
        ):

            with st.spinner("Scanning..."):
                found = manager.discover_webcams()

            st.session_state["webcam_indices"] = (
                found or [s.webcam_index]
            )

            st.rerun()

    name = st.text_input(
        "Camera name (optional)",
        key="cam_name",
        placeholder=ctype.label,
    )

    col_a, col_b = st.columns(2)

    connect = col_a.button(
        "Connect",
        type="primary",
        key="cam_connect",
        **_STRETCH,
    )

    disconnect = col_b.button(
        "Disconnect selected",
        key="cam_disconnect",
        **_STRETCH,
    )

    if connect:

        if ctype.is_rtsp:
            source_hash = hashlib.sha256(
                str(source).strip().encode("utf-8")
            ).hexdigest()[:12]

            camera_id = f"{ctype.value}-{source_hash}"

        else:
            camera_id = f"webcam-{source}"

        try:

            config = s.camera_config(
                ctype,
                source,
                camera_id,
                name.strip() or ctype.label,
            )

        except CameraConfigError as exc:
            st.error(str(exc))

        else:

            with st.spinner("Connecting to the camera..."):
                status = manager.connect_camera(config=config)

            if status.is_connected:
                st.success(f"Connected to {status.name}.")
            else:
                st.error(
                    status.error or "The camera did not respond."
                )

    # Display all registered camera sources.
    try:
        statuses = manager.get_all_camera_statuses()
    except Exception:
        statuses = []

    if statuses:

        st.markdown("**Registered cameras**")

        camera_options = {
            f"{item.name} | {item.camera_id} | {item.state.value}":
            item.camera_id
            for item in statuses
        }

        selected_label = st.selectbox(
            "Select camera to view",
            list(camera_options.keys()),
            key="selected_camera_to_view",
        )

        selected_id = camera_options[selected_label]

        col_view, col_disconnect = st.columns(2)

        if col_view.button(
            "View selected camera",
            key="view_selected_camera",
            **_STRETCH,
        ):

            try:
                manager.select_camera(selected_id)
                st.success("Selected camera for live viewing.")
                st.rerun()

            except (CameraConfigError, AttributeError) as exc:
                st.error(
                    f"Camera selection is not available yet: {exc}"
                )

        if col_disconnect.button(
            "Disconnect selected camera",
            key="disconnect_selected_camera",
            **_STRETCH,
        ):

            manager.disconnect_camera(selected_id)
            st.success("Selected camera disconnected.")
            st.rerun()

    if disconnect:
        manager.disconnect_camera()
        st.info("Active camera disconnected.")


# ------------------------------------------------------------------
# Audio controls
# ------------------------------------------------------------------

def audio_controls(rt: Runtime) -> None:

    s = rt.settings
    manager = rt.manager

    running = manager.get_audio_status().is_running

    if st.button(
        "Refresh microphones",
        key="audio_refresh",
        disabled=running,
    ):
        st.session_state.pop("audio_discovery", None)

    discovery = st.session_state.get("audio_discovery")

    if discovery is None:
        discovery = st.session_state["audio_discovery"] = (
            manager.list_audio_devices()
        )

    if discovery.error:
        st.info(
            f"{discovery.error} Audio is optional; video works without it."
        )

    elif not discovery.devices:
        st.info(
            "No microphone detected. Connect one and press Refresh. "
            "Video works without it."
        )

    by_index = {
        d.index: d
        for d in discovery.devices
    }

    options: list[int | None] = [None, *by_index]

    default_pos = (
        options.index(s.audio_device_index)
        if s.audio_device_index in by_index
        else 0
    )

    device = st.selectbox(
        "Microphone",
        options,
        index=default_pos,
        disabled=running,
        key="audio_device",
        format_func=lambda i: (
            "System default"
            if i is None
            else by_index[i].label
        ),
    )

    rates = sorted({
        *SAMPLE_RATES,
        s.audio_sample_rate,
    })

    rate = st.selectbox(
        "Sample rate (Hz)",
        rates,
        index=rates.index(s.audio_sample_rate),
        disabled=running,
        key="audio_rate",
    )

    channels = st.selectbox(
        "Channels",
        [1, 2],
        index=min(s.audio_channels, 2) - 1,
        disabled=running,
        key="audio_channels",
    )

    chunks = sorted({
        *CHUNK_SECONDS,
        s.audio_chunk_seconds,
    })

    chunk = st.select_slider(
        "Chunk length (seconds)",
        options=chunks,
        value=s.audio_chunk_seconds,
        disabled=running,
        key="audio_chunk",
    )

    col_a, col_b = st.columns(2)

    start = col_a.button(
        "Start audio",
        type="primary",
        key="audio_start",
        disabled=running,
        **_STRETCH,
    )

    stop = col_b.button(
        "Stop audio",
        key="audio_stop",
        disabled=not running,
        **_STRETCH,
    )

    if start:

        status = manager.start_audio(
            device_index=device,
            sample_rate=rate,
            channels=channels,
            chunk_duration_s=chunk,
        )

        if not status.is_running:
            st.error(
                status.error or "The microphone could not be started."
            )

    if stop:
        manager.stop_audio()

    st.caption(
        "Audio stays in memory only and is never recorded to disk."
    )


# ------------------------------------------------------------------
# MJPEG stream
# ------------------------------------------------------------------

def _stream_url(rt):
    import os

    from dashboard.detection_panel import get_detection
    from neurofusion.backend import stream as video_stream
    from neurofusion.backend.server import start_embedded

    if start_embedded() is None:
        return None

    user = st.session_state.get(
        "auth_user_id",
        "anonymous",
    )

    current_camera_id = rt.manager.active_camera_id

    if current_camera_id is None:
        return None

    token = st.session_state.get("nf_stream_token")
    previous_camera_id = st.session_state.get("nf_stream_camera_id")

    if (
        not token
        or previous_camera_id != current_camera_id
        or video_stream.lookup(token) is None
    ):
        _, engine, _ = get_detection(
            rt.manager,
            user,
        )

        token = video_stream.register(
            rt.manager,
            engine,
            camera_id=current_camera_id,
        )

        st.session_state["nf_stream_token"] = token
        st.session_state["nf_stream_camera_id"] = current_camera_id

    base = (
        os.environ.get("NF_STREAM_PUBLIC_URL")
        or "http://127.0.0.1:"
        + os.environ.get("NF_API_PORT", "8000")
    )

    return f"{base.rstrip('/')}/stream/{token}.mjpg"


# ------------------------------------------------------------------
# Main dashboard
# ------------------------------------------------------------------

def main() -> None:

    st.markdown(
        styles.CSS,
        unsafe_allow_html=True,
    )

    rt = get_runtime(
        st.session_state.get(
            "auth_user_id",
            "anonymous",
        )
    )

    st.markdown(
        '<h1 class="nf-title">NeuroFusion-AI</h1>',
        unsafe_allow_html=True,
    )

    st.markdown(
        '<p class="nf-sub">'
        'Camera and audio acquisition. Connect a video source to begin.'
        '</p>',
        unsafe_allow_html=True,
    )

    risk_banner()

    for warning in rt.warnings:
        st.warning(warning)

    with st.sidebar:

        st.subheader("Display")

        refresh_label = st.selectbox(
            "Video refresh",
            list(REFRESH_CHOICES),
            index=1,
        )

        st.caption(
            "This only changes how often the page redraws. "
            "Capture runs at the camera's own rate."
        )

        stream_mode = st.toggle(
            "Smooth live stream",
            value=True,
            help=(
                "Video is sent straight to the browser. "
                "Turn off if the video stays blank."
            ),
        )

        with st.expander("Active configuration"):
            st.json(rt.settings.safe_summary())

    interval = REFRESH_CHOICES[refresh_label]

    strip = st.container()

    left, right = st.columns(
        [3, 2],
        gap="large",
    )

    # Camera and audio controls.
    with right:

        tab_camera, tab_audio = st.tabs(
            ["Camera", "Audio"]
        )

        with tab_camera:
            camera_controls(rt)

        with tab_audio:
            audio_controls(rt)
            st.fragment(run_every=3.0)(
                render_audio_status
            )(rt)

    # Status strip.
    with strip:
        st.fragment(run_every=3.0)(
            render_status_strip
        )(rt)

    # Live camera display.
    with left:

        cam = rt.manager.get_camera_status()

        video_interval = (
            interval
            if cam and cam.state is not CameraState.DISCONNECTED
            else 1.0
        )

        stream_url = (
            _stream_url(rt)
            if stream_mode and cam and cam.is_connected
            else None
        )

        if stream_url:

            st.markdown(
                '<div class="nf-live-frame">'
                '<img src="' + stream_url + '" '
                'alt="Live video" '
                'style="display:block;width:100%;height:auto;'
                'max-height:68vh;object-fit:contain;'
                'background:#050b17;border-radius:8px;" />'
                '</div>',
                unsafe_allow_html=True,
            )

            st.fragment(run_every=3.0)(
                render_video
            )(rt, False)

        else:

            st.fragment(run_every=video_interval)(
                render_video
            )(rt)

    # AI and analysis modules.
    autostart(rt.manager)

    st.divider()

    render_detection(
        rt.manager,
        show_image=False,
    )

    render_tracking(rt.manager)
    render_crowd(rt.manager)
    render_behaviour(rt.manager)
    render_fusion(rt.manager)

    st.divider()

    st.fragment(run_every=2.0)(
        render_monitor
    )(rt)

    st.divider()

    render_uploads(rt.manager)


main()
