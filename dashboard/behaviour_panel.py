import dataclasses
import datetime

import streamlit as st

from dashboard.detection_panel import get_detection
from dashboard.perf import PANEL_REFRESH_S, POSE_ASYNC
from neurofusion.behaviour import BehaviourConfig, BehaviourEngine, PoseEstimator
from neurofusion.vision import ModelHolder


@st.cache_resource(show_spinner=False)
def get_behaviour(user_id):
    try:
        cfg = BehaviourConfig.from_env()
    except (ValueError, TypeError):
        cfg = BehaviourConfig()
    holder = ModelHolder(cfg)  # separate pose model, loaded only on request
    return holder, BehaviourEngine(cfg, PoseEstimator(holder))


def _live(engine):
    if engine.behaviour_error:
        st.error(f"Pose/behaviour error: {engine.behaviour_error}")
    b = engine.behaviour
    res = b.latest if b else None
    if res is None:
        st.info("Waiting for pose results (needs the pose model, tracking and Start).")
        return
    c = res.counts
    a1, a2, a3, a4 = st.columns(4)
    a1.metric("Standing", c.get("standing", 0))
    a2.metric("Sitting", c.get("sitting", 0))
    a3.metric("Lying / bending / crouching", c.get("lying", 0) + c.get("bending", 0) + c.get("crouching", 0))
    a4.metric("Unknown", c.get("unknown", 0))
    ev = list(b.events)
    f1, f2, f3, f4 = st.columns(4)
    f1.metric("Possible falls", sum(e["category"] == "POSSIBLE_FALL" for e in ev))
    f2.metric("Unusual movement", sum(e["category"] in ("UNUSUAL_MOVEMENT", "SUDDEN_POSTURE_CHANGE") for e in ev))
    f3.metric("Pose inference", f"{b.pose_ms:.0f} ms")
    f4.metric("Pose FPS", f"{b.pose_fps:.1f}")
    if ev:
        st.table([{"Time": datetime.datetime.fromtimestamp(e["timestamp"]).strftime("%H:%M:%S"), "Camera": e["camera_id"],
                   "Track": e["track_id"], "Category": e["category"], "Confidence": e["confidence"],
                   "Status": e["status"], "Evidence": "; ".join(e["evidence"])} for e in ev[::-1][:15]])
    else:
        st.caption("No behaviour events yet.")


def render_behaviour(manager):
    st.subheader("Module 5 - Human Behaviour Analysis")
    holder, engine, _ = get_detection(manager, st.session_state.get("auth_user_id", "anonymous"))
    pose_holder, behaviour = get_behaviour(st.session_state.get("auth_user_id", "anonymous"))
    st.caption("Skeletons and posture labels appear on the Module 2 live feed. Events are *possible* events from "
               "body geometry only, never confirmed falls, and say nothing about emotion or intent.")
    i, t, s, x = st.columns(4)
    if i.button("Initialize pose model", disabled=pose_holder.model is not None):
        try:
            with st.spinner("Loading pose model (first run downloads weights)"):
                pose_holder.load()
            st.rerun()
        except RuntimeError as exc:
            st.error(str(exc))
    behaviour.enabled = t.toggle("Pose analysis enabled", value=behaviour.enabled)
    if s.button("Start analysis", disabled=pose_holder.model is None or engine.tracker is None or engine.is_running):
        engine.behaviour = behaviour
        engine.behaviour_async = POSE_ASYNC
        engine.start()
        st.rerun()
    if x.button("Stop analysis", disabled=not engine.is_running):
        engine.stop()
        st.rerun()
    conf = st.slider("Keypoint confidence threshold", 0.1, 0.9, behaviour.cfg.kp_conf, 0.05)
    low = st.slider("Fall persistence (seconds low)", 1.0, 10.0, behaviour.cfg.low_seconds, 0.5)
    behaviour.cfg = dataclasses.replace(behaviour.cfg, kp_conf=conf, low_seconds=low)
    if engine.tracker is None:
        st.info("Initialize the tracker in Module 3 first.")
    if pose_holder.model is not None and engine.behaviour is None:
        engine.behaviour = behaviour
        engine.behaviour_async = POSE_ASYNC
    st.fragment(run_every=PANEL_REFRESH_S if engine.is_running else None)(_live)(engine)
