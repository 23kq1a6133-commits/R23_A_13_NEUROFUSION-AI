import streamlit as st

from dashboard.detection_panel import get_detection
from dashboard.perf import PANEL_REFRESH_S
from neurofusion.tracking import TrackingConfig, TrackManager


@st.cache_resource(show_spinner=False)
def get_tracker(user_id):
    try:
        return TrackManager(TrackingConfig.from_env())
    except ValueError:
        return TrackManager()


def _live(engine):
    if engine.tracking_error:
        st.error(f"Tracking error: {engine.tracking_error}")
    if engine.tracker is None:
        return
    data = engine.tracker.snapshot()
    s = data["stats"]
    a, b, c, d = st.columns(4)
    a.metric("Detections (this frame)", s["detections_in_frame"])
    b.metric("Active tracks", s["active_tracks"])
    c.metric("Total unique IDs", s["total_unique_ids"])
    d.metric("Lost / expired", s["expired_tracks"])
    e, f, g, h = st.columns(4)
    e.metric("New tracks", s["new_tracks"])
    f.metric("Tracking FPS", f"{s['tracking_fps']:.1f}")
    g.metric("Latency", f"{s['latency_ms']:.0f} ms")
    h.metric("Waiting (lost)", s["lost_pending"])
    if data["tracks"]:
        st.table([{"ID": t["track_id"], "Status": t["status"], "Conf": f"{t['confidence']:.2f}",
                   "Seen (s)": f"{t['duration']:.1f}", "Direction": t["direction"],
                   "Speed (px/s)": f"{t['speed_px_s']:.0f}", "Moved (px)": f"{t['net_px']:.0f}"}
                  for t in sorted(data["tracks"], key=lambda t: t["track_id"])])
    st.caption("IDs are temporary labels within this camera stream, not real identities.")


def render_tracking(manager):
    st.subheader("Module 3 - Person Tracking")
    holder, engine, _ = get_detection(manager, st.session_state.get("auth_user_id", "anonymous"))
    st.caption("ByteTrack IDs from the Module 2 YOLO pipeline; trails appear on the Module 2 live feed.")
    init, start, stop, reset = st.columns(4)
    if init.button("Initialize tracker", disabled=engine.tracker is not None):
        engine.tracker = get_tracker(st.session_state.get("auth_user_id", "anonymous"))
        st.rerun()
    if start.button("Start tracking", disabled=engine.tracker is None or holder.model is None or engine.is_running):
        engine.start()
        st.rerun()
    if stop.button("Stop tracking", disabled=not engine.is_running):
        engine.stop()
        st.rerun()
    if reset.button("Reset tracking session", disabled=engine.tracker is None):
        engine.tracker.reset()
        engine._detector.reset()
    if holder.model is None:
        st.info("Initialize the AI model in Module 2 first.")
    st.fragment(run_every=PANEL_REFRESH_S if engine.is_running else None)(_live)(engine)
