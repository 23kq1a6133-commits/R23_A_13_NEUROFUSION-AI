import streamlit as st

from dashboard.page_helpers import CTX, repo, when

st.title("Agentic Intelligence")
st.warning("No Vision/Audio/Crowd/Risk agents exist in this project yet. This page shows the real pipeline components "
           "that feed fusion; agents can be added later without changing the API.")
st.table([{"Component": c["name"], "Status": c["status"], "Last run": when(c["last_run"])} for c in repo().components()] or [{"Component": "none yet"}])
fusion = (CTX.runner.latest if CTX.runner and CTX.runner.latest else None) or repo().latest_fusion()
if fusion:
    st.write("**Latest fusion finding:**", fusion["explanation"]["summary"])
