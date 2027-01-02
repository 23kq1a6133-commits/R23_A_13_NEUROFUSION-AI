import streamlit as st

from dashboard.page_helpers import CTX, ICON, repo

st.title("Multimodal Fusion")


@st.fragment(run_every=2.0)
def show():
    out = CTX.runner.latest if CTX.runner and CTX.runner.latest else None
    if out is None:
        ev = repo().latest_fusion()
        if ev is None:
            st.info("No fusion results yet. Start fusion on the main page.")
            return
        out = {"risk_level": ev["risk_level"], "fusion_score": ev["fusion_score"], "confidence": ev["confidence"],
               "explanation": ev["explanation"], "modalities": {m["modality"]: {"available": bool(m["available"]), "reliability": m["reliability"],
               "score": m["score"], "evidence": m["evidence"], "note": ""} for m in repo().evidence(ev["event_id"])["modalities"]},
               "recommended_action": ""}
        st.caption("Showing the last stored event.")
    a, b, c = st.columns(3)
    a.metric("Risk", f"{ICON[out['risk_level']]} {out['risk_level']}")
    b.metric("Fusion score", f"{out['fusion_score']:.2f}")
    c.metric("Confidence", f"{out['confidence']:.2f}")
    st.table([{"Modality": k, "Available": v["available"], "Reliability": v["reliability"], "Score": v["score"],
               "Evidence": v["evidence"] if v["available"] else v["note"]} for k, v in out["modalities"].items()])
    ex = out["explanation"]
    st.write("**Summary:**", ex["summary"])
    st.write("**Observed:**", ex["observed_evidence"] or "none")
    st.write("**Inferred:**", ex["inferred_risk"])
    st.write("**Missing:**", ex["missing_evidence"] or "none")
    st.caption(ex["reasoning"])


show()
