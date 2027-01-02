"""Maps real fusion output (FusionEngine.analyze) onto the evidence dict the agents expect."""

from typing import Any


def evidence_from_fusion(out: dict[str, Any] | None) -> dict[str, Any]:
    out = out or {}
    mods = out.get("modalities") or {}
    ev: dict[str, Any] = {
        "fusion": {
            "risk_level": out.get("risk_level"),
            "fusion_score": out.get("fusion_score"),
            "explanation": out.get("explanation") or {},
        }
    }
    refs = out.get("evidence_refs") or {}
    v = mods.get("vision") or {}
    if v.get("available"):
        text = str(v.get("evidence", ""))
        digits = "".join(ch if ch.isdigit() else " " for ch in text).split()
        if digits:
            ev["vision"] = {"person_count": int(digits[0])}
    a = mods.get("audio") or {}
    rms = (refs.get("audio") or {}).get("rms")
    if a.get("available") and isinstance(rms, (int, float)):
        ev["audio"] = {"rms": float(rms)}
        sound = (refs.get("audio") or {}).get("event")
        if isinstance(sound, dict) and sound.get("label"):
            ev["audio"]["sound_class"] = str(sound["label"])
            ev["audio"]["sound_score"] = float(sound.get("score") or 0.0)
            ev["audio"]["sound_source"] = str(sound.get("source", ""))
    c = mods.get("crowd") or {}
    if c.get("available"):
        text = str(c.get("evidence", "")).lower()
        ev["crowd"] = {"overcrowded": "overcrowding" in text, "congestion": "congestion" in text, "unusual_movement": "unusual" in text}
    return ev
