import streamlit as st

from dashboard.page_helpers import CTX, ICON, need_live, repo

st.title("Main Dashboard")
need_live()


@st.fragment(run_every=2.0)
def show():
    r = repo()
    cams = r.cameras()
    det = r.detections(limit=len(cams) or 1)
    latest = {}
    for d in det:
        latest.setdefault(d["camera_id"], d)
    crowd = r.crowd(limit=1)
    fusion = (CTX.runner.latest if CTX.runner and CTX.runner.latest else None) or r.latest_fusion()
    a, b, c, d = st.columns(4)
    a.metric("Cameras", len(cams))
    b.metric("Active cameras", sum(x["status"] == "active" for x in cams))
    c.metric("Persons (latest per camera)", sum(x["person_count"] or 0 for x in latest.values()))
    d.metric("Crowd density score", f"{crowd[0]['max_density']:.2f}" if crowd else "-")
    e, f, g = st.columns(3)
    e.metric("Active alerts", len(r.alerts(status="open", limit=500)))
    f.metric("Current risk", f"{ICON[fusion['risk_level']]} {fusion['risk_level']}" if fusion else "-")
    g.metric("Fusion", "running" if CTX.runner and CTX.runner.is_running else "stopped")
    st.metric("Current category", (fusion or {}).get("category", "Not recorded" if fusion else "-"))
    st.write("**Pipeline components** (the project has no LLM agents yet)")
    st.table(r.components() or [{"name": "-", "status": "no data yet"}])


show()
