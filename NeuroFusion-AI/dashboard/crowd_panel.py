import datetime

import streamlit as st

from dashboard.detection_panel import get_detection
from dashboard.perf import PANEL_REFRESH_S
from neurofusion.analytics import AnalyticsConfig, CrowdAnalyticsEngine


@st.cache_resource(show_spinner=False)
def get_analytics(user_id):
    try:
        return CrowdAnalyticsEngine(AnalyticsConfig.from_env())
    except (ValueError, TypeError):
        return CrowdAnalyticsEngine()


def _live(engine):
    if engine.analytics_error:
        st.error(f"Analytics error: {engine.analytics_error}")
    analytics = engine.analytics
    out = analytics.latest if analytics else None
    if out is None:
        st.info("Start tracking to see crowd analytics.")
        return
    regions = out.regions
    top = max(regions, key=lambda r: r["density"])
    a, b, c, d = st.columns(4)
    a.metric("People (active)", out.active_count)
    b.metric("Occupied regions", sum(r["count"] > 0 for r in regions))
    c.metric("Highest density", f"{top['name']} ({top['density']:.2f})")
    d.metric("Avg regional density", f"{sum(r['density'] for r in regions) / len(regions):.2f}")
    e, f, g, h = st.columns(4)
    e.metric("Congestion", ", ".join(out.congested_regions) if out.congestion else "None")
    f.metric("Overcrowding", "Yes" if out.overcrowded else "No")
    g.metric("Dominant direction", out.dominant_direction)
    h.metric("Avg speed (px/s)", f"{out.avg_speed_px_s:.0f}")
    i, j, k = st.columns(3)
    i.metric("Unusual movement?", "Possible" if out.unusual_movement else "No")
    j.metric("Flow consistency", f"{out.consistency:.2f}")
    k.metric("Analytics time", f"{out.processing_ms:.2f} ms")
    st.table([{"Region": r["name"], "People": r["count"], "Density score": r["density"],
               "Avg speed (px/s)": "-" if r["avg_speed_px_s"] is None else f"{r['avg_speed_px_s']:.0f}",
               "Congested": r["congested"]} for r in regions])
    st.write("**Events**")
    events = list(analytics.events)[::-1][:15]
    if events:
        st.table([{"Time": datetime.datetime.fromtimestamp(e["time"]).strftime("%H:%M:%S"), "Type": e["type"],
                   "Region": e["region"] or "-", "Evidence": e["evidence"]} for e in events])
    else:
        st.caption("No events yet.")


def render_crowd(manager):
    st.subheader("Module 4 - Crowd Analytics")
    holder, engine, _ = get_detection(manager, st.session_state.get("auth_user_id", "anonymous"))
    st.caption("Count = people in view. Density score = smoothed people in a region / region capacity "
               "(image-space, relative). Real people-per-m² needs camera calibration and is not computed. "
               "Speeds are pixels/second, not km/h. 'Unusual movement' is a possible event, not a confirmed emergency.")
    on, reset = st.columns(2)
    if on.button("Enable crowd analytics", disabled=engine.analytics is not None or engine.tracker is None):
        engine.analytics = get_analytics(st.session_state.get("auth_user_id", "anonymous"))
        st.rerun()
    if reset.button("Reset analytics", disabled=engine.analytics is None):
        engine.analytics.reset()
    if engine.tracker is None:
        st.info("Initialize the tracker in Module 3 first.")
    st.fragment(run_every=PANEL_REFRESH_S if engine.is_running else None)(_live)(engine)