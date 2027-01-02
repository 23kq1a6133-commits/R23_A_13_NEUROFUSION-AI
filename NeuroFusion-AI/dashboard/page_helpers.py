import datetime
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from neurofusion.backend.context import CTX  # noqa: E402

ICON = {"LOW": "🟢", "MEDIUM": "🟡", "HIGH": "🟠", "CRITICAL": "🔴"}


def repo():
    CTX.open_store()
    return CTX.repo


def when(ts):
    return "-" if ts is None else datetime.datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M:%S")


def need_live(msg="Open the main page, initialize the modules and click 'Start fusion' to feed this page."):
    if not CTX.live:
        st.info(msg)


def camera_filter(label="Camera"):
    cams = ["(all)"] + [c["camera_id"] for c in repo().cameras()]
    pick = st.selectbox(label, cams)
    return None if pick == "(all)" else pick
