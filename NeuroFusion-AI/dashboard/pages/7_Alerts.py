import streamlit as st

from dashboard.page_helpers import ICON, repo, when

st.title("Alerts & Notifications")
a, b = st.columns(2)
level = a.selectbox("Level", ["(all)", "LOW", "MEDIUM", "HIGH", "CRITICAL"])
status = b.selectbox("Status", ["(all)", "open", "acknowledged", "resolved"])
alerts = repo().alerts(None if status == "(all)" else status, None if level == "(all)" else level, 50)
st.caption("LOW risk is recorded as history and does not raise an alert.")
for al in alerts:
    with st.expander(f"{ICON[al['risk_level']]} {al['category']} | {al['risk_level']} | {al['camera_id']} | {when(al['ts'])} | {al['status']}"):
        ex = al["explanation"]
        st.write(ex.get("summary", ""), "-", al["action"])
        st.write("**Observed:**", ex.get("observed_evidence", []))
        st.write("**Inferred:**", ex.get("inferred_risk", []))
        st.write("**Missing:**", ex.get("missing_evidence", []))
        review = al.get("human_review")
        if review:
            st.success(f"Human review: {review['decision'].upper()} · {review['reviewer']} · {when(review['reviewed_at'])}")
            if review.get("note"):
                st.caption(f"Reviewer note: {review['note']}")
        else:
            st.info("Awaiting human verification. AI output is advisory and is not a confirmed incident.")
        with st.form("review_" + al["alert_id"]):
            st.markdown("**Human verification**")
            verdict = st.radio("Is this alert correct?", ["correct", "incorrect"], horizontal=True,
                               key="verdict_" + al["alert_id"], format_func=lambda x: "Correct alert" if x == "correct" else "False alarm")
            note = st.text_input("Reviewer note (optional)", key="note_" + al["alert_id"])
            reviewer = st.text_input("Reviewer name / ID", value=st.session_state.get("auth_email", "operator"),
                                     key="reviewer_" + al["alert_id"])
            submitted = st.form_submit_button("Save human decision", type="primary")
        if submitted:
            try:
                repo().review_alert(al["alert_id"], verdict, reviewer, note)
                st.success("Human review saved.")
                st.rerun()
            except ValueError as exc:
                st.error(str(exc))
        c1, c2 = st.columns(2)
        if al["status"] == "open" and c1.button("Acknowledge", key="ack" + al["alert_id"]):
            repo().set_alert_status(al["alert_id"], "acknowledged")
            st.rerun()
        if al["status"] != "resolved" and c2.button("Resolve", key="res" + al["alert_id"]):
            repo().set_alert_status(al["alert_id"], "resolved")
            st.rerun()
if not alerts:
    st.info("No alerts match.")
