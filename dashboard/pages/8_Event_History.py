import datetime

import streamlit as st

from dashboard.page_helpers import camera_filter, repo, when

st.title("Event History")
cam = camera_filter()
risk = st.selectbox("Risk", ["(all)", "LOW", "MEDIUM", "HIGH", "CRITICAL"])
d1, d2 = st.columns(2)
start = d1.date_input("From", datetime.date.today() - datetime.timedelta(days=7))
end = d2.date_input("To", datetime.date.today())
since = datetime.datetime.combine(start, datetime.time.min).timestamp()
until = datetime.datetime.combine(end, datetime.time.max).timestamp()
events = repo().history(cam, None if risk == "(all)" else risk, since, until, 200)
st.table([{"Time": when(e["ts"]), "Camera": e["camera_id"], "Category": e["category"], "Risk": e["risk_level"], "Score": e["fusion_score"],
           "Confidence": e["confidence"], "Event": e["event_id"]} for e in events] or [{"Events": "none in this range"}])
if events:
    pick = st.selectbox("Event details", [e["event_id"] for e in events])
    ev = repo().evidence(pick)
    st.json({"explanation": ev["event"]["explanation"], "modalities": ev["modalities"], "alerts": ev["alerts"]})
