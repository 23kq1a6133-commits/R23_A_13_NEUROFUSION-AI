"""Starts every module by itself once a camera is connected, and shows the risk message.

Model loading (and the first-run download) can take a long time, so it runs in a background
thread: the page and the live video stay responsive while the AI models load.
"""
import logging
import os
import threading

import streamlit as st

from dashboard.behaviour_panel import get_behaviour
from dashboard.crowd_panel import get_analytics
from dashboard.detection_panel import get_detection
from dashboard.fusion_panel import get_fusion
from dashboard.perf import POSE_ASYNC
from dashboard.tracking_panel import get_tracker
from neurofusion.backend.context import CTX
from neurofusion.behaviour import InteractionConfig, InteractionDetector

log = logging.getLogger("neurofusion.auto")


class _Job:
    """Background start-up of detection, tracking, crowd, pose and fusion."""

    def __init__(self, steps):
        self.steps, self.step, self.error, self.done = steps, "queued", None, False
        self.thread = threading.Thread(target=self._run, name="nf-autostart", daemon=True)

    def _run(self):
        try:
            for label, fn in self.steps:
                self.step = label
                fn()
        except Exception as exc:  # shown in the page; must not kill the dashboard
            log.exception("Automatic start failed")
            self.error = f"{type(exc).__name__}: {exc}"
        finally:
            self.done = True


def _build_job(manager, user):
    # Everything that needs the Streamlit session is resolved here, on the script thread.
    holder, engine, _ = get_detection(manager, user)
    if not holder.config.enabled:
        return None
    tracker, analytics = get_tracker(user), get_analytics(user)
    use_pose = os.environ.get("NF_AUTO_POSE", "true").lower() == "true"
    pose, behaviour = get_behaviour(user) if use_pose else (None, None)
    runner, _ = get_fusion(manager, user)

    def load_detector():
        if holder.model is None:
            holder.load()

    def load_pose():
        if pose.model is None:
            pose.load()

    def start_all():
        if engine.tracker is None:
            engine.tracker = tracker
        if engine.analytics is None:
            engine.analytics = analytics
        if engine.interaction is None:
            engine.interaction = InteractionDetector(InteractionConfig.from_env())
        if use_pose:
            engine.behaviour = behaviour
            engine.behaviour_async = POSE_ASYNC
        if not engine.is_running:
            engine.start()
        runner.start()

    steps = [("Loading person detector", load_detector)]
    if use_pose:
        steps.append(("Loading pose model", load_pose))
    steps.append(("Starting analysis", start_all))
    return _Job(steps)


def autostart(manager):
    status = manager.get_camera_status()
    if not (status and status.is_connected):
        st.session_state.pop("auto_started", None)
        st.session_state.pop("auto_job", None)
        return
    if not st.session_state.get("auto_started"):
        st.session_state["auto_started"] = True  # respects a manual Stop until the camera is reconnected
        try:
            job = _build_job(manager, st.session_state.get("auth_user_id", "anonymous"))
        except RuntimeError as exc:
            st.error(f"Automatic start failed: {exc}")
            return
        if job is None:
            return
        st.session_state["auto_job"] = job
        job.thread.start()
    job = st.session_state.get("auto_job")
    if job is not None and not job.done:
        _progress(job)
    elif job is not None and job.error:
        st.error(f"Automatic start failed: {job.error}")


@st.fragment(run_every=1.0)
def _progress(job):
    if not job.done:
        st.info(f"{job.step}... the video keeps running while the AI models load "
                "(the first run can take a minute or two).")
        return
    st.rerun()  # whole page: panels now see the running engine


@st.fragment(run_every=3.0)
def risk_banner():
    runner = CTX.runner
    if not (runner and runner.is_running and runner.latest):
        st.info("Risk level: waiting. Connect a camera in Camera console.")
        return
    out = runner.latest
    level = out["risk_level"]
    text = f"**{out['category']}** | {level} RISK: {out['explanation']['summary']}"
    show = {"LOW": st.success, "MEDIUM": st.warning}.get(level, st.error)
    show(text)
    if st.session_state.get("last_level") != level:
        st.session_state["last_level"] = level
        st.toast(f"{level} risk detected", icon="🚨" if level in ("HIGH", "CRITICAL") else "ℹ️")
