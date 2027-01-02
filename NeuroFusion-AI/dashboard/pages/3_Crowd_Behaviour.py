import pandas as pd
import streamlit as st

from dashboard.page_helpers import camera_filter, repo, when

st.title("Crowd Behaviour Analysis")
rows = repo().crowd(camera_filter(), 300)
if not rows:
    st.info("No crowd data yet. Enable crowd analytics and start fusion on the main page.")
else:
    cur = rows[0]
    a, b, c, d = st.columns(4)
    a.metric("People", cur["active_count"])
    b.metric("Density score", f"{cur['max_density']:.2f}")
    c.metric("Congestion", "Yes" if cur["congestion"] else "No")
    d.metric("Unusual movement?", "Possible" if cur["unusual"] else "No")
    st.caption(f"Direction {cur['direction']} | image-space speed {cur['avg_speed']:.0f} px/s | {when(cur['ts'])}")
    df = pd.DataFrame(rows[::-1])
    df["time"] = pd.to_datetime(df["ts"], unit="s")
    st.line_chart(df.set_index("time")[["active_count", "max_density"]])
