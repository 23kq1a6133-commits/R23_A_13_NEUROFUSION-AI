"""NeuroFusion-AI command-centre dashboard; values come from live modules/SQLite."""
import base64
import html
import time

import cv2
import streamlit as st

from dashboard.auto import risk_banner
from dashboard.page_helpers import CTX, repo


def E(value):
    """HTML-escape display values safely, including numeric metrics."""
    return html.escape(str(value))
CSS = """
<style>
.stApp,[data-testid="stHeader"]{background:#050b17;color:#e8eefc}
.block-container{max-width:100%;padding:1.2rem 1.3rem 2rem}
[data-testid="stSidebar"]{background:#071326;border-right:1px solid #172846}
[data-testid="stSidebarNav"]::before{content:"◢  NeuroFusion-AI";display:block;font-size:1.12rem;font-weight:750;color:#f4f7ff;padding:.5rem 1rem 1.1rem}
.nf-head{display:flex;justify-content:space-between;align-items:center;margin-bottom:14px;gap:12px}
.nf-title{font-size:1.25rem;font-weight:700;color:#f4f7ff}.nf-sub,.muted{font-size:.68rem;color:#8293b2}
.nf-clock{text-align:right;color:#e7efff;font-size:.85rem}.nf-clock small{display:block;color:#8293b2}
.nf-layout{display:grid;grid-template-columns:minmax(0,2.5fr) minmax(255px,.92fr);gap:12px;color:#e7eefc}
.nf-stack{display:flex;flex-direction:column;gap:12px;min-width:0}
.nf-card{background:linear-gradient(145deg,#09162a,#071225);border:1px solid #172b4b;border-radius:11px;padding:12px;min-width:0}
.nf-card-head{display:flex;justify-content:space-between;align-items:center;gap:8px;margin-bottom:10px}
.nf-card-title{font-size:.87rem;font-weight:650;color:#f2f6ff}
.nf-cams{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:9px}
.nf-cam{border:1px solid #1b3154;border-radius:8px;overflow:hidden;background:#050d1c;min-width:0}
.nf-cam-head{padding:7px 8px;display:flex;justify-content:space-between;gap:5px;font-size:.68rem;color:#dce8ff}
.nf-cam-name{white-space:nowrap;overflow:hidden;text-overflow:ellipsis}.dot{display:inline-block;width:7px;height:7px;border-radius:50%;background:#64748b;margin-right:5px}.dot.on{background:#2dd4bf;box-shadow:0 0 8px #2dd4bf}
.nf-feed{aspect-ratio:16/9;background:radial-gradient(ellipse at 50% 45%,#122b51,#040a15 72%);display:flex;align-items:center;justify-content:center;color:#8294b5;text-align:center;font-size:.72rem;overflow:hidden}.nf-feed img{width:100%;height:100%;object-fit:cover;display:block}.feed-msg{padding:12px}
.nf-list{display:flex;flex-direction:column;gap:7px}.nf-item{display:flex;gap:9px;padding:8px;border:1px solid #152947;background:#081427;border-radius:8px;min-width:0}
.nf-icon{width:28px;height:28px;flex:0 0 28px;border-radius:7px;display:flex;align-items:center;justify-content:center;background:#172b4a}.nf-icon.high,.nf-icon.critical{background:#401c2a;color:#ff8290}.nf-icon.medium{background:#3a2d16;color:#ffd078}
.nf-main{flex:1;min-width:0}.nf-item-title{font-size:.7rem;color:#e7eefc;overflow-wrap:anywhere}.nf-item-sub{font-size:.62rem;color:#8092b1;margin-top:3px;overflow-wrap:anywhere}.nf-meta{font-size:.6rem;color:#8293b2;white-space:nowrap;text-align:right}
.nf-tag{display:inline-block;margin-top:4px;border-radius:5px;padding:2px 5px;font-size:.58rem;background:#172c4d;color:#8bbaff}.nf-tag.high,.nf-tag.critical{background:#421c2a;color:#ff8996}.nf-tag.medium{background:#3c3018;color:#ffd078}
.nf-empty{padding:16px 8px;text-align:center;color:#7183a3;font-size:.7rem;border:1px dashed #1b3150;border-radius:8px}
.nf-map{width:100%;height:205px;display:block;border-radius:8px;background:#050e20;border:1px solid #142747}.nf-map-note{font-size:.62rem;color:#7386a8;margin-top:5px}
.nf-metrics{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));margin-top:12px;background:#081427;border:1px solid #172b4b;border-radius:10px}.nf-metric{padding:11px 12px;border-right:1px solid #172b4b;min-width:0}.nf-metric:last-child{border:0}.nf-metric-label{font-size:.62rem;color:#8293b2}.nf-metric-value{font-size:1.12rem;font-weight:700;color:#f4f7ff;margin-top:4px;overflow-wrap:anywhere}
.nf-health{background:#081427;border:1px solid #172b4b;border-radius:10px;padding:13px;margin-top:12px}.nf-ring{width:96px;height:96px;margin:10px auto;border-radius:50%;display:flex;align-items:center;justify-content:center;background:conic-gradient(#22d3b5 var(--pct),#263856 0)}.nf-ring span{width:76px;height:76px;border-radius:50%;background:#081427;display:flex;align-items:center;justify-content:center;color:white;font-size:1.15rem;font-weight:700}.nf-health-line{display:flex;justify-content:space-between;padding:5px 0;border-top:1px solid #172b4b;font-size:.65rem;color:#91a2bf}.nf-health-line b{color:#dce8fb}
@media(max-width:1050px){.nf-layout{grid-template-columns:1fr}.nf-cams{grid-template-columns:repeat(2,minmax(0,1fr))}}
@media(max-width:650px){.nf-cams{grid-template-columns:1fr}.nf-metrics{grid-template-columns:repeat(2,minmax(0,1fr))}}
</style>"""
st.html(CSS)

def fmt_time(ts):
    try:
        return time.strftime("%H:%M:%S", time.localtime(float(ts)))
    except (TypeError, ValueError, OSError):
        return "—"

def camera_frame(camera_id):
    if not CTX.manager:
        return ""
    packet = CTX.manager.get_latest_frame(camera_id)
    if packet is None or packet.frame is None:
        return ""
    ok, jpg = cv2.imencode(".jpg", packet.frame)
    return f'<img alt="Live camera frame" src="data:image/jpeg;base64,{base64.b64encode(jpg).decode()}">' if ok else ""

def item(title, subtitle, ts, level="low", symbol="◈"):
    level = str(level or "low").lower()
    if level not in {"low", "medium", "high", "critical"}:
        level = "low"
    return (f'<div class="nf-item"><div class="nf-icon {level}">{symbol}</div><div class="nf-main">'
            f'<div class="nf-item-title">{E(title)}</div><div class="nf-item-sub">{E(subtitle)}</div>'
            f'<span class="nf-tag {level}">{E(level.upper())}</span></div><div class="nf-meta">{E(fmt_time(ts))}</div></div>')

def map_svg(count):
    roads = ''.join(f'<path d="M{x} 0L{x-80} 205 M0 {y}L900 {y-25}"/>' for x in range(40,930,65) for y in (45,105,165))
    pts = [(130,70),(270,145),(410,55),(550,120),(700,65),(810,160)]
    dots = ''.join(f'<circle cx="{x}" cy="{y}" r="12" fill="#21c9f4" opacity=".14"/><circle cx="{x}" cy="{y}" r="4" fill="#31d8fa"/>' for x,y in pts[:min(count,6)])
    return f'<svg class="nf-map" viewBox="0 0 900 205" preserveAspectRatio="xMidYMid slice"><g stroke="#172d50" fill="none">{roads}</g>{dots}</svg>'

now = time.time()
r = repo()
snapshot = CTX.manager.get_snapshot() if CTX.manager else None
cameras = list(snapshot.cameras) if snapshot else []
connected = [c for c in cameras if c.is_connected]
alerts = r.alerts(limit=100)
history = r.history(since=now-86400, limit=1000)
query = st.text_input("Search alerts and events", placeholder="Search camera, risk level or event…", label_visibility="collapsed", key="nf_search").strip().lower()
st.html(f'<div class="nf-head"><div><div class="nf-title">Command Center</div><div class="nf-sub">NeuroFusion-AI · Intelligent crowd behaviour monitoring</div></div><div class="nf-clock">{E(time.strftime("%H:%M:%S"))}<small>{E(time.strftime("%d %b %Y"))}</small></div></div>')
risk_banner()

cam_cards = []
for i, cam in enumerate(cameras, 1):
    online = cam.is_connected
    image = camera_frame(cam.camera_id) if online else ""
    state = "LIVE" if online else str(cam.state.value).replace("_", " ").upper()
    body = image or f'<div class="feed-msg">{E(state)}<br><small>Waiting for a frame</small></div>'
    cam_cards.append(f'<div class="nf-cam"><div class="nf-cam-head"><span class="nf-cam-name"><i class="dot {"on" if online else ""}"></i>CAM {i:02d} · {E(cam.name)}</span><span class="muted">{E(state)}</span></div><div class="nf-feed">{body}</div></div>')
if not cam_cards:
    cam_cards = ['<div class="nf-cam"><div class="nf-cam-head">No camera configured</div><div class="nf-feed"><div class="feed-msg">Open Camera console to add a webcam or video source.</div></div></div>']

alert_items = []
for a in alerts:
    title = f'{str(a.get("risk_level", "unknown")).title()} risk alert'
    summary = (a.get("explanation") or {}).get("summary") or a.get("camera_id", "Camera event")
    if not query or query in f'{title} {summary} {a.get("camera_id", "")}'.lower():
        alert_items.append(item(title, f'{a.get("camera_id", "Unknown camera")} · {summary}', a.get("ts"), a.get("risk_level"), "⚠"))
event_items = []
for e in history:
    title = f'{str(e.get("risk_level", "unknown")).title()} fusion event'
    subtitle = f'{e.get("camera_id", "Unknown camera")} · Score {float(e.get("fusion_score") or 0):.2f}'
    if not query or query in f'{title} {subtitle}'.lower():
        event_items.append(item(title, subtitle, e.get("ts"), e.get("risk_level"), "◈"))

metrics = [("Registered cameras",len(cameras)),("Connected cameras",len(connected)),("Events · 24h",len(history)),("Alerts · 24h",sum(float(a.get("ts") or 0)>=now-86400 for a in alerts)),("AI processing",f'{CTX.engine.fps:.1f} FPS' if CTX.engine and CTX.engine.is_running else "Idle")]
metric_html = ''.join(f'<div class="nf-metric"><div class="nf-metric-label">{E(str(k))}</div><div class="nf-metric-value">{E(str(v))}</div></div>' for k,v in metrics)
left = ('<div class="nf-stack"><section class="nf-card"><div class="nf-card-head"><div class="nf-card-title">▣  Live Camera Feeds</div>'
        f'<div class="muted">{len(connected)} connected / {len(cameras)} registered</div></div><div class="nf-cams">{"".join(cam_cards)}</div></section>'
        '<section class="nf-card"><div class="nf-card-head"><div class="nf-card-title">⌖  Camera Network Overview</div><div class="muted">Schematic view</div></div>'
        f'{map_svg(len(connected))}<div class="nf-map-note">Illustrative only — actual camera GPS coordinates are not configured.</div><div class="nf-metrics">{metric_html}</div></section></div>')
right = ('<div class="nf-stack"><section class="nf-card"><div class="nf-card-head"><div class="nf-card-title">⚠  System Alerts</div>'
         f'<div class="muted">{len(alert_items)} matching</div></div><div class="nf-list">{"".join(alert_items[:5]) or "<div class=nf-empty>No matching alerts recorded.</div>"}</div></section>'
         '<section class="nf-card"><div class="nf-card-head"><div class="nf-card-title">◷  Recent Events</div><div class="muted">Last 24 hours</div></div>'
         f'<div class="nf-list">{"".join(event_items[:5]) or "<div class=nf-empty>No matching events recorded.</div>"}</div></section></div>')
st.html(f'<div class="nf-layout"><div>{left}</div><div>{right}</div></div>')

with st.sidebar:
    st.markdown("---")
    st.markdown("**System Overview**")
    parts = [("Camera input",bool(connected)),("Vision engine",bool(CTX.engine and CTX.engine.is_running)),("Fusion engine",bool(CTX.runner and CTX.runner.is_running))]
    pct = round(100*sum(v for _,v in parts)/len(parts))
    lines = ''.join(f'<div class="nf-health-line"><span>{E(n)}</span><b style="color:{"#34d399" if ok else "#94a3b8"}">{"Online" if ok else "Idle"}</b></div>' for n,ok in parts)
    st.markdown(f'<div class="nf-health"><div class="nf-title" style="font-size:.8rem">Pipeline availability</div><div class="nf-ring" style="--pct:{pct}%"><span>{pct}%</span></div>{lines}</div>', unsafe_allow_html=True)
    st.caption("Status is based on live module state.")
