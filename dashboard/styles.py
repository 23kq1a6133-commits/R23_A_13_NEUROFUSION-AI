"""Dashboard styling and small HTML helpers (all dynamic text is escaped)."""
from __future__ import annotations

import html

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600&display=swap');
html, body, .stApp { font-family: 'IBM Plex Sans', 'Segoe UI', system-ui, sans-serif; }
.block-container { padding-top: 1.4rem; max-width: 1480px; }
h1.nf-title { font-size: 1.55rem; font-weight: 600; margin: 0; letter-spacing: -0.01em; }
p.nf-sub { color: #8D99A8; margin: 0.15rem 0 1rem 0; font-size: 0.95rem; }

.nf-tiles { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 0.75rem; margin-bottom: 1rem; }
@media (max-width: 800px) { .nf-tiles { grid-template-columns: 1fr; } }
.nf-tile { background: #0C1830; border: 1px solid #1C2D52; border-radius: 6px; padding: 0.7rem 0.9rem; }
.nf-tile-title { color: #8D99A8; font-size: 0.82rem; }
.nf-tile-value { font-size: 1.15rem; font-weight: 600; margin-top: 0.15rem; display: flex; align-items: center; gap: 0.5rem; flex-wrap: wrap; }
.nf-tile-detail { color: #8D99A8; font-size: 0.82rem; margin-top: 0.1rem; overflow-wrap: anywhere; }

.nf-pill { display: inline-block; padding: 0.1rem 0.55rem; border-radius: 999px; font-size: 0.8rem; font-weight: 500; border: 1px solid; }
.nf-ok   { color: #5CC08A; border-color: #2E6B4C; background: rgba(92,192,138,0.10); }
.nf-warn { color: #E0A84A; border-color: #7A5C24; background: rgba(224,168,74,0.10); }
.nf-bad  { color: #E5675F; border-color: #7D3631; background: rgba(229,103,95,0.10); }
.nf-idle { color: #8D99A8; border-color: #36414F; background: rgba(141,153,168,0.08); }

.nf-stage { background: #050B18; border: 1px solid #1C2D52; border-radius: 6px; min-height: 340px;
            display: flex; align-items: center; justify-content: center; text-align: center; padding: 1.5rem; }
.nf-stage-msg { color: #8D99A8; max-width: 34rem; line-height: 1.5; overflow-wrap: anywhere; }
.nf-stage-msg strong { color: #E6EAF0; display: block; font-size: 1.05rem; margin-bottom: 0.3rem; }

.nf-stats { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 0.75rem; margin-top: 0.7rem; }
@media (max-width: 800px) { .nf-stats { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
.nf-stat-label { color: #8D99A8; font-size: 0.8rem; }
.nf-stat-value { font-size: 1.05rem; font-weight: 500; font-variant-numeric: tabular-nums; }

.nf-kv { display: grid; grid-template-columns: 9rem 1fr; gap: 0.25rem 0.75rem; font-size: 0.9rem; margin: 0.4rem 0 0.6rem 0; }
.nf-kv dt { color: #8D99A8; margin: 0; }
.nf-kv dd { margin: 0; overflow-wrap: anywhere; font-variant-numeric: tabular-nums; }
.nf-error { color: #E5675F; font-size: 0.9rem; overflow-wrap: anywhere; margin: 0.3rem 0; }
</style>
"""

_TONES = {"ok", "warn", "bad", "idle"}


def esc(value: object) -> str:
    return html.escape(str(value), quote=True)


def pill(label: str, tone: str) -> str:
    tone = tone if tone in _TONES else "idle"
    return f'<span class="nf-pill nf-{tone}">{esc(label)}</span>'


def tile(title: str, value_html: str, detail: str = "") -> str:
    detail_html = f'<div class="nf-tile-detail">{esc(detail)}</div>' if detail else ""
    return (
        f'<div class="nf-tile"><div class="nf-tile-title">{esc(title)}</div>'
        f'<div class="nf-tile-value">{value_html}</div>{detail_html}</div>'
    )


def stat(label: str, value: str) -> str:
    return f'<div><div class="nf-stat-label">{esc(label)}</div><div class="nf-stat-value">{esc(value)}</div></div>'


def stage_message(title: str, body: str = "") -> str:
    body_html = esc(body) if body else ""
    return f'<div class="nf-stage"><div class="nf-stage-msg"><strong>{esc(title)}</strong>{body_html}</div></div>'


def key_values(rows: list[tuple[str, str]]) -> str:
    items = "".join(f"<dt>{esc(k)}</dt><dd>{esc(v)}</dd>" for k, v in rows)
    return f'<dl class="nf-kv">{items}</dl>'
