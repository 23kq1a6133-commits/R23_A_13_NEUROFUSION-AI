import datetime

import streamlit as st

from dashboard.detection_panel import get_detection
from dashboard.perf import FUSION_REFRESH_S
from neurofusion.audio import AudioEventMonitor, classifier_from_env
from neurofusion.behaviour.action_recognition import monitor_from_env
from neurofusion.backend.context import CTX
from neurofusion.backend.server import start_embedded
from neurofusion.fusion import FusionConfig, FusionRunner

ICON = {"LOW": "🟢", "MEDIUM": "🟡", "HIGH": "🟠", "CRITICAL": "🔴"}


def get_fusion(_manager, user_id):
    cache = st.session_state.setdefault("_nf_fusion_by_user", {})
    if user_id in cache:
        runner, store = cache[user_id]
        _, engine, _ = get_detection(_manager, user_id)
        CTX.attach(_manager, engine, runner)
        return runner, store
    _, engine, _ = get_detection(_manager, user_id)
    try:
        cfg = FusionConfig.from_env()
    except (ValueError, TypeError):
        cfg = FusionConfig()
    store = CTX.open_store(cfg.db_path)

    def sources():  # real outputs of Modules 1-5, read-only
        latest = engine.latest()
        beh, inter = engine.behaviour, engine.interaction
        return {"vision": latest[1] if latest else None,
                "crowd": engine.analytics.latest if engine.analytics else None,
                "behaviour_events": (list(beh.events) if beh else []) + (list(inter.events) if inter else []),
                "behaviour_alive": (beh is not None and beh.latest is not None) or (inter is not None and inter.alive),
                "audio": _manager.get_audio_status(),
                "audio_event": monitor.latest,
                "action_event": action_monitor.latest if action_monitor is not None else None}
    monitor = AudioEventMonitor(classifier_from_env(), window_s=1.0, get_chunk=_manager.get_audio_chunk)  # started with fusion
    action_monitor = None
    try:
        action_monitor = monitor_from_env(lambda: _manager.get_latest_frame(copy=True))
    except Exception as exc:
        # Optional action model configuration must never block the existing monitoring stack.
        import logging
        logging.getLogger("neurofusion.action").warning("Action model disabled: %s", exc)
    runner = FusionRunner(cfg, sources, store)
    runner.audio_monitor = monitor
    runner.extras.append(monitor)
    if action_monitor is not None:
        runner.action_monitor = action_monitor
        runner.extras.append(action_monitor)
    CTX.attach(_manager, engine, runner)
    cache[user_id] = (runner, store)
    start_embedded()  # REST + WebSocket on 127.0.0.1:8000 (see .env.example)
    return runner, store


def _t(ts):
    return datetime.datetime.fromtimestamp(ts).strftime("%H:%M:%S")


def _live(runner, store):
    if runner.error:
        st.error(f"Fusion error: {runner.error}")
    out = runner.latest
    if out is None:
        st.info("Start fusion to see multimodal results.")
        return
    st.write(f"**Category:** {out['category']}")
    a, b, c, d = st.columns(4)
    a.metric("Risk level", f"{ICON[out['risk_level']]} {out['risk_level']}")
    b.metric("Fusion score", f"{out['fusion_score']:.2f}")
    c.metric("Confidence", f"{out['confidence']:.2f}")
    d.metric("Fusion time", f"{runner.tick_ms:.1f} ms")
    cols = st.columns(4)
    for col, (name, m) in zip(cols, out["modalities"].items()):
        col.write(f"**{name.title()}** - {'available' if m['available'] else 'UNAVAILABLE'}")
        col.caption(m["evidence"] if m["available"] else m["note"])
        col.progress(min(max(m["score"], 0.0), 1.0), text=f"score {m['score']:.2f} | reliability {m['reliability']:.2f}")
    eng = CTX.engine
    if eng is not None and eng.interaction is not None:
        st.caption("Altercation check: " + eng.interaction.explain())
    ex = out["explanation"]
    st.write(f"**Summary:** {ex['summary']}  \n**Action:** {out['recommended_action']}")
    with st.expander("Explanation and evidence details"):
        st.write("**Observed evidence**", ex["observed_evidence"] or "none")
        st.write("**Inferred risk**", ex["inferred_risk"])
        st.write("**Missing evidence**", ex["missing_evidence"] or "none")
        st.caption(ex["reasoning"])
        st.json(out["evidence_refs"])
    if runner.alert_log:
        st.write("**Alert timeline**")
        st.table([{"Time": _t(x["timestamp"]), "Alert": x["alert_id"], "Camera": x["camera_id"], "Level": x["risk_level"],
                   "Score": x["fusion_score"], "Modalities": ", ".join(x["contributing_modalities"])} for x in list(runner.alert_log)[::-1][:10]])
    else:
        st.caption("No alerts raised (LOW risk is recorded but does not alert).")
    st.write("**Event history**")
    st.table([{"Time": _t(h["timestamp"]), "Camera": h["camera_id"], "Level": h["risk_level"], "Score": h["fusion_score"],
               "Confidence": h["confidence"]} for h in list(runner.history)[::-1][:10]])


def render_fusion(manager):
    st.subheader("Module 6 - Multimodal Fusion & Explainability")
    runner, store = get_fusion(manager, st.session_state.get("auth_user_id", "anonymous"))
    st.caption("Audio labels and any configured video action-model labels are supporting evidence, not proof. "
               "Alerts are possible events with explanations, not confirmed incidents. Evidence is stored as references in SQLite.")
    s, x = st.columns(2)
    if s.button("Start fusion", disabled=runner.is_running):
        runner.start()
        st.rerun()
    if x.button("Stop fusion", disabled=not runner.is_running):
        runner.stop()
        st.rerun()
    st.fragment(run_every=FUSION_REFRESH_S if runner.is_running else None)(_live)(runner, store)
