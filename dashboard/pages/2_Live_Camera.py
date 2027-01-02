
"""Live camera monitoring with AI annotated video."""
import time

import cv2
import streamlit as st

from dashboard.page_helpers import CTX, camera_filter, need_live

st.title("Live Camera Monitoring")
need_live()

cam = camera_filter()


@st.fragment(run_every=0.2)
def show():
    manager = CTX.manager
    status = manager.get_camera_status()

    if status is None or not status.is_connected:
        st.info("No connected camera. Connect a camera from the main dashboard.")
        return

    packet = manager.get_latest_frame()

    if packet is None:
        st.info("Waiting for camera frames...")
        return

    if cam and packet.camera_id != cam:
        st.warning(
            f"The selected live camera is {packet.camera_id}, "
            f"but the filter is set to {cam}."
        )
        return

    engine = CTX.engine
    display_frame = packet.frame.copy()
    display_mode = "RAW CAMERA FEED"

    # Use the AI-annotated frame when it belongs to this camera.
    if engine is not None and engine.is_running:
        latest = engine.latest()

        if latest is not None:
            annotated, result = latest

            same_camera = (
                not result.camera_id
                or result.camera_id == packet.camera_id
            )

            if same_camera and annotated is not None:
                display_frame = annotated.copy()
                display_mode = "AI ANNOTATED LIVE FEED"

    if display_frame.shape[1] > 960:
        height = round(
            display_frame.shape[0] * 960 / display_frame.shape[1]
        )
        display_frame = cv2.resize(
            display_frame,
            (960, height),
            interpolation=cv2.INTER_AREA,
        )

    st.image(
        cv2.cvtColor(display_frame, cv2.COLOR_BGR2RGB),
        output_format="JPEG",
        use_container_width=True,
    )

    age = max(0.0, time.time() - packet.timestamp)

    a, b, c = st.columns(3)
    a.metric("Camera", status.name)
    b.metric("Capture FPS", f"{status.fps:.1f}")
    c.metric("Frame age", f"{age:.2f} s")

    st.caption(display_mode)

    st.subheader("AI Detection Status")

    if engine is None or not engine.is_running:
        st.info("AI detection is stopped. Raw camera feed is displayed.")
        return

    latest = engine.latest()

    if latest is None:
        st.info("AI is waiting for frames.")
        return

    annotated, result = latest

    x, y, z = st.columns(3)
    x.metric("Detected persons", result.person_count)
    y.metric("AI processing FPS", f"{engine.fps:.1f}")
    z.metric("Inference time", f"{result.inference_ms:.0f} ms")

    if result.detections:
        st.dataframe(
            [
                {
                    "Track ID": (
                        "-" if d.track_id is None else str(d.track_id)
                    ),
                    "Confidence": f"{d.confidence:.2f}",
                }
                for d in result.detections
            ],
            use_container_width=True,
            hide_index=True,
        )


show()
