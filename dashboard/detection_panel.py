
import atexit

import cv2
import streamlit as st

from dashboard.perf import PANEL_REFRESH_S
from neurofusion.vision import DetectionConfig, InferenceEngine, ModelHolder, PersonDetector
from neurofusion.tracking import TrackingConfig, TrackManager


@st.cache_resource(show_spinner=False)
def get_detection(_manager, user_id):
    """One detector, tracker and inference worker per server process."""
    warning = None

    try:
        config = DetectionConfig.from_env()
    except ValueError as exc:
        config = DetectionConfig()
        warning = f"Detection configuration problem: {exc}. Using defaults."

    holder = ModelHolder(config)
    engine = InferenceEngine(PersonDetector(holder), _manager.get_latest_frame)

    # Attach the tracking manager before inference starts.
    try:
        engine.tracker = TrackManager(TrackingConfig.from_env())
    except ValueError as exc:
        engine.tracker = TrackManager()
        warning = (warning + " " if warning else "") + f"Tracking configuration problem: {exc}"

    atexit.register(engine.stop)
    return holder, engine, warning


def _live(engine, show_image=True):
    if engine.error:
        st.error(f"Inference error: {engine.error}")

    if engine.tracking_error:
        st.error(f"Tracking error: {engine.tracking_error}")

    if engine.detector_warning:
        st.warning(f"Tracker warning: {engine.detector_warning}")

    if not engine.is_running:
        st.info("Detection is stopped.")
        return

    latest = engine.latest()

    if latest is None:
        st.info("Waiting for camera frames.")
        return

    image, result = latest

    a, b, c, d = st.columns(4)
    a.metric("Persons", result.person_count)
    b.metric("Unique IDs", engine.unique_count)
    c.metric("Inference", f"{result.inference_ms:.0f} ms")
    d.metric("Processing FPS", f"{engine.fps:.1f}")

    st.caption(f"Tracker mode: {engine.tracker_mode}")

    if show_image:
        st.image(
            cv2.cvtColor(image, cv2.COLOR_BGR2RGB),
            output_format="JPEG",
        )

    if engine.tracker is not None:
        snapshot = engine.tracker.snapshot()

        st.caption(
            f"Active tracks: {snapshot['stats']['active_tracks']} | "
            f"Lost tracks: {snapshot['stats']['lost_pending']}"
        )

        if snapshot["tracks"]:
            st.dataframe(
                [
                    {
                        "ID": t["track_id"],
                        "Status": t["status"],
                        "Direction": t["direction"],
                        "Speed (px/s)": round(t["speed_px_s"], 1),
                        "Movement (px)": round(t["net_px"], 1),
                    }
                    for t in snapshot["tracks"]
                ],
                use_container_width=True,
                hide_index=True,
            )


def render_detection(manager, show_image=True):
    st.subheader("Module 2 - Vision Processing")
    st.caption("YOLO person detection and tracking")

    holder, engine, warning = get_detection(
        manager,
        st.session_state.get("auth_user_id", "anonymous"),
    )

    if warning:
        st.warning(warning)

    cfg = holder.config

    if not cfg.enabled:
        st.info("Detection is disabled. Set NF_DET_ENABLED=true.")
        return

    st.caption(
        f"{cfg.model} | confidence {cfg.confidence} | "
        f"size {cfg.image_size} | device {cfg.device}"
    )

    if holder.model is None:
        if st.button("Initialize AI model"):
            try:
                with st.spinner("Loading YOLO model..."):
                    holder.load()
                st.rerun()
            except RuntimeError as exc:
                st.error(f"Model loading failed: {exc}")

    else:
        st.success("YOLO model loaded.")

    if holder.model is not None and not engine.is_running:
        if st.button("Start detection and tracking"):
            engine.start()
            st.rerun()

    if engine.is_running:
        if st.button("Stop detection and tracking"):
            engine.stop()
            st.rerun()

    st.fragment(
        run_every=PANEL_REFRESH_S if engine.is_running else None
    )(_live)(engine, show_image)
