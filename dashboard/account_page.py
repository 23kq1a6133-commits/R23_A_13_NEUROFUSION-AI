"""My account: the saved details for whoever is signed in."""
import time

import streamlit as st

from dashboard.page_helpers import repo
from neurofusion.auth import get_user, revoke_user_sessions, update_name


def _when(ts):
    return time.strftime("%d %b %Y, %H:%M", time.localtime(ts)) if ts else "—"


user = get_user(st.session_state["auth_user_id"])
st.title("My account")
if not user:
    st.error("Account not found. Please log in again.")
    st.stop()

left, right = st.columns([1, 3])
with left:
    if user["picture"]:
        st.image(user["picture"], width=120)
    else:
        st.markdown("<div style='font-size:4rem'>👤</div>", unsafe_allow_html=True)
with right:
    st.subheader(user["name"] or user["email"].split("@")[0])
    st.write(f"**Email:** {user['email']}")
    st.write(f"**Sign-in method:** {'Google' if user['provider'] == 'google' else 'Email & password'}")
    st.write(f"**Member since:** {_when(user['created_at'])}")
    st.write(f"**Last login:** {_when(user['last_login'])}")

with st.form("rename"):
    new_name = st.text_input("Display name", value=user["name"] or "")
    if st.form_submit_button("Save name"):
        update_name(user["user_id"], new_name)
        st.success("Saved.")
        st.rerun()

st.divider()
st.subheader("Security")
if st.button("Sign out on all devices"):
    n = revoke_user_sessions(user["user_id"])
    st.success(f"Revoked {n} saved sign-in(s). This browser stays signed in until you log out or the session expires.")

st.divider()
st.subheader("Saved in your workspace")
try:
    r = repo()
    cams = r.cameras()
    c1, c2, c3 = st.columns(3)
    c1.metric("Cameras", len(cams))
    c2.metric("Open alerts", len(r.alerts(status="open")))
    c3.metric("Events in history", len(r.history(limit=1000)))
except Exception as exc:  # keep the account page usable even if the store is unavailable
    st.caption(f"Workspace summary unavailable: {exc}")
