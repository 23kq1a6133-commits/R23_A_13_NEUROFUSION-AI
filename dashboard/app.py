"""Entry point: individual email registration/login, then the existing dashboard."""
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import logging

import streamlit as st
import streamlit.components.v1 as components


class _QuietStreamlit(logging.Filter):
    """Drops one harmless Streamlit notice that appears when a page refreshes itself mid-update."""

    def filter(self, record):
        return "does not exist anymore" not in record.getMessage()


for _name, _lg in list(logging.root.manager.loggerDict.items()):
    if _name.startswith("streamlit") and isinstance(_lg, logging.Logger) \
            and not any(isinstance(f, _QuietStreamlit) for f in _lg.filters):
        _lg.addFilter(_QuietStreamlit())

from neurofusion.auth import LockedOut, authenticate, create_session, register, revoke_session, upsert_google_user, validate_session
from neurofusion.backend.context import CTX
from neurofusion.config import load_settings

SESSION_IDLE_SECONDS = 30 * 60
SESSION_MAX_SECONDS = 12 * 60 * 60
REMEMBER_DAYS = max(1, int(os.environ.get("NF_REMEMBER_DAYS", "14")))  # cookie is not HttpOnly: keep it short
COOKIE = "nf_session"


def _cookie_js(value, days):
    """Set/clear the remember-me cookie in the real browser (iframe is same-origin)."""
    max_age = int(days * 86400) if value else 0
    html = (f"<script>window.parent.document.cookie="
            f"'{COOKIE}={value or ''}; path=/; max-age={max_age}; SameSite=Strict'"
            f"+(window.parent.location.protocol==='https:'?'; Secure':'');</script>")
    if hasattr(st, "iframe"):  # newer Streamlit; components.html is being removed
        st.iframe(html, height=1)
    else:
        components.html(html, height=0)


def _google_configured():
    try:
        return "auth" in st.secrets
    except Exception:
        return False


def _start_session(user, remember=False, provider="password"):
    now = time.time()
    st.session_state["auth_user_id"] = user["user_id"]
    st.session_state["auth_email"] = user["email"]
    st.session_state["auth_started_at"] = now
    st.session_state["auth_last_activity"] = now
    st.session_state["auth_remembered"] = remember
    if remember:
        token = create_session(user["user_id"], REMEMBER_DAYS * 86400)
        st.session_state["auth_token"] = token
        st.session_state["_set_cookie"] = token


def _restore_from_cookie():
    """Browser refresh / reopen: log the person back in from the remember-me cookie."""
    token = st.context.cookies.get(COOKIE)
    user = validate_session(token) if token else None
    if user:
        _start_session_restored(user, token)
        return True
    return False


def _start_session_restored(user, token):
    now = time.time()
    st.session_state.update(auth_user_id=user["user_id"], auth_email=user["email"],
                            auth_started_at=now, auth_last_activity=now,
                            auth_remembered=True, auth_token=token)


def _restore_from_google():
    """Streamlit's own OIDC login keeps its cookie, so Google users stay signed in."""
    if not _google_configured():
        return False
    try:
        if not st.user.is_logged_in:
            return False
        email = st.user.get("email")
        if not email or not st.user.get("email_verified", True):
            return False
        user = upsert_google_user(email, st.user.get("name", ""), st.user.get("picture", ""))
    except Exception:
        return False
    now = time.time()
    st.session_state.update(auth_user_id=user["user_id"], auth_email=user["email"],
                            auth_started_at=now, auth_last_activity=now,
                            auth_remembered=True, auth_provider="google")
    return True

LOGIN_CSS = """<style>
.stApp {background: linear-gradient(160deg,#0A1430,#1B2456 60%,#141B40);}
.block-container {max-width: 520px; padding-top: 3rem;}
[data-testid="stForm"] {background:#0C1530; border-color:#27365E; padding:1.5rem;}
[data-testid="stFormSubmitButton"] button {background:linear-gradient(90deg,#06B6D4,#3B82F6); border:0; color:#fff;}
.brand {text-align:center; margin-bottom:1rem;}
.logo {display:inline-block; font-size:1.8rem; padding:.5rem .8rem; border-radius:14px; background:linear-gradient(135deg,#06B6D4,#3B82F6);}
.brand h1 {color:#45B8F0; margin:.3rem 0 0;} .brand p {color:#9AA6C0;}
</style>"""

def auth_screen():
    if st.session_state.pop("_clear_cookie", False):
        _cookie_js("", 0)
    st.markdown(LOGIN_CSS + '<div class="brand"><div class="logo">🛡️</div><h1>NeuroFusion-AI</h1>'
                '<p>Personal crowd safety monitoring workspace</p></div>', unsafe_allow_html=True)
    login_tab, register_tab = st.tabs(["Log in", "Create account"])
    with login_tab:
        with st.form("email_login"):
            st.subheader("Sign in to your account")
            email = st.text_input("Email address", placeholder="you@example.com", key="login_email")
            password = st.text_input("Password", type="password", key="login_password")
            remember = st.checkbox(f"Keep me signed in for {REMEMBER_DAYS} days", value=False)
            submitted = st.form_submit_button("Log in", width="stretch")
        if submitted:
            try:
                user = authenticate(email, password)
            except LockedOut as exc:
                st.error(str(exc))
                st.stop()
            if user:
                _start_session(user, remember=remember)
                st.rerun()
            st.error("Invalid email address or password.")
        if _google_configured():
            st.markdown("<div style='text-align:center;color:#9AA6C0;margin:.6rem 0'>or</div>",
                        unsafe_allow_html=True)
            if st.button("Continue with Google", width="stretch", icon=":material/login:"):
                st.login("google")
        else:
            st.caption("Google sign-in is off. Add an [auth] block to .streamlit/secrets.toml to enable it (see README).")
    with register_tab:
        with st.form("email_register"):
            st.subheader("Create your personal account")
            email_new = st.text_input("Email address", placeholder="you@example.com", key="register_email")
            password_new = st.text_input("Password", type="password", key="register_password",
                                         help="Use at least 8 characters.")
            confirm = st.text_input("Confirm password", type="password", key="register_confirm")
            submitted_new = st.form_submit_button("Create account", width="stretch")
        if submitted_new:
            if password_new != confirm:
                st.error("The passwords do not match.")
            else:
                try:
                    user = register(email_new, password_new)
                    st.success("Account created. You can now log in with your email and password.")
                except ValueError as exc:
                    st.error(str(exc))
    st.caption("Your account data is stored separately from other users.")

def is_authenticated():
    uid = st.session_state.get("auth_user_id")
    if not uid:
        return _restore_from_cookie() or _restore_from_google()
    if st.session_state.get("auth_remembered"):
        st.session_state["auth_last_activity"] = time.time()
        return True
    now = time.time()
    started = float(st.session_state.get("auth_started_at", 0))
    last = float(st.session_state.get("auth_last_activity", 0))
    if not started or now - last > SESSION_IDLE_SECONDS or now - started > SESSION_MAX_SECONDS:
        st.session_state.clear()
        st.warning("Your session expired. Please log in again.")
        return False
    st.session_state["auth_last_activity"] = now
    return True

st.set_page_config(page_title="NeuroFusion-AI", page_icon="🛡️", layout="wide")
load_settings()

PROTECTED_SLUGS = ["dashboard", "camera-console", "my-account"] + [
    f.stem.split("_", 1)[1].lower().replace("_", "-")
    for f in sorted((ROOT / "dashboard" / "pages").glob("[2-8]_*.py"))]

if not is_authenticated():
    # Every page address shows the sign-in form, so refreshing /camera-console while signed out
    # no longer triggers Streamlit's "Page not found" popup; after login you land on that page.
    st.navigation(
        [st.Page(auth_screen, title="Account access", url_path="sign-in")]
        + [st.Page(auth_screen, title=f"Sign in ({slug})", url_path=slug) for slug in PROTECTED_SLUGS],
        position="hidden").run()
else:
    user_id = st.session_state["auth_user_id"]
    if token_to_set := st.session_state.pop("_set_cookie", None):
        _cookie_js(token_to_set, REMEMBER_DAYS)
    user_db = ROOT / "data" / "users" / user_id / "neurofusion.db"
    CTX.open_store(str(user_db))

    dashboard_dir = ROOT / "dashboard"
    pages = [
        st.Page(dashboard_dir / "home.py", title="Dashboard", icon=":material/home:",
                url_path="dashboard", default=True),
        st.Page(dashboard_dir / "console.py", title="Camera console",
                icon=":material/videocam:", url_path="camera-console"),
        st.Page(dashboard_dir / "account_page.py", title="My account", icon=":material/person:",
                url_path="my-account"),
    ]
    for page_file in sorted((dashboard_dir / "pages").glob("[2-8]_*.py")):
        slug = page_file.stem.split("_", 1)[1].lower().replace("_", "-")
        title = page_file.stem.split("_", 1)[1].replace("_", " ")
        pages.append(st.Page(page_file, title=title, url_path=slug))

    page = st.navigation(pages)
    with st.sidebar:
        st.caption(f"Signed in as {st.session_state['auth_email']}")
        st.caption("Personal workspace")
        if st.button("Log out", width="stretch"):
            revoke_session(st.session_state.get("auth_token"))
            google = st.session_state.get("auth_provider") == "google"
            st.session_state.clear()
            st.session_state["_clear_cookie"] = True
            if google:
                st.logout()
            st.rerun()
    page.run()
