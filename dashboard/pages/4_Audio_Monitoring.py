import streamlit as st

from dashboard.page_helpers import CTX, camera_filter, repo, when

st.title("Audio Monitoring")
if CTX.manager is not None:
    s = CTX.manager.get_audio_status()
    a, b, c = st.columns(3)
    a.metric("Capture", str(getattr(s.state, "value", s.state)))
    b.metric("Level (RMS)", f"{s.level_rms:.3f}")
    c.metric("Peak", f"{s.level_peak:.3f}")
_mon = getattr(getattr(CTX, "runner", None), "audio_monitor", None)
_ev = _mon.latest if _mon is not None else None
if _ev is not None:
    d, e = st.columns(2)
    d.metric("Sound class", _ev.label)
    e.metric("Strength", f"{_ev.score:.2f}")
    st.caption(f"Classifier: {_ev.source}. Start fusion to run it. A sound class is evidence for a human to review, not proof of an emergency.")
else:
    st.caption("Sound classes (shout / impact / loud noise / speech / calm) appear here while Fusion is running with the microphone on. "
               "Otherwise only loudness spikes versus a recent baseline are recorded.")
ev = repo().audio_events(camera_filter(), 100)
st.table([{"Time": when(e["ts"]), "Camera": e["camera_id"], "Event": e["kind"], "Sound class": e["sound_class"] or "not classified",
           "Score": round(e["confidence"] or 0, 2), "RMS": e["level_rms"]} for e in ev] or [{"Events": "none yet"}])
