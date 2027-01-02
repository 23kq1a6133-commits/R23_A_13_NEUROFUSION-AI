import math
import uuid
from collections import deque
from dataclasses import dataclass, field

from .categories import categorise
from .config import FusionConfig
from .scene_classifier import load_scene_model

RISK_SOUNDS = ("shout", "impact")  # sound classes (neurofusion.audio.sound_events) that count as alarming audio

LEVELS = ["LOW", "MEDIUM", "HIGH", "CRITICAL"]
BEHAVIOUR_WEIGHT = {"POSSIBLE_FALL": 0.9, "SUDDEN_POSTURE_CHANGE": 0.6, "UNUSUAL_MOVEMENT": 0.6,
                    "PERSISTENT_LOW_POSTURE": 0.5, "POSSIBLE_PHYSICAL_ALTERCATION": 0.85, "UNKNOWN_BEHAVIOUR": 0.0}
ACTIONS = {"LOW": "No action needed; routine monitoring continues.",
           "MEDIUM": "Operator should review the camera feed.",
           "HIGH": "Operator should review the live feed now and consider an on-site check.",
           "CRITICAL": "Immediate operator review of the live feed; verify on site before further action."}


@dataclass
class Modality:
    name: str
    available: bool = False
    reliability: float = 0.0
    score: float = 0.0
    evidence: list = field(default_factory=list)
    reason: str = ""  # why unavailable / unreliable
    floor: float = 0.0  # a specific alarming event must not be diluted by quiet modalities


def _clamp(x):
    return 0.0 if not math.isfinite(x) else min(max(x, 0.0), 1.0)


class FusionEngine:
    """Combines real outputs of Modules 2-5. Missing modalities are excluded, never read as zero."""

    def __init__(self, config=None):
        self.cfg = config or FusionConfig()
        self.scene_model = load_scene_model(self.cfg.scene_model_path)
        self.reset()

    def reset(self):
        self.hist = {}      # camera_id -> deque of samples
        self.audio_base, self.audio_n = None, 0
        self.latest = None

    def _risk_sound(self, src, now):
        ev = src.get("audio_event")
        if ev is not None and now - ev.timestamp <= self.cfg.stale_s and ev.label in RISK_SOUNDS and ev.score >= self.cfg.audio_event_min_score:
            return ev.label
        return None

    # ---------- 6.1 integration ----------
    def integrate(self, src, now):
        cfg, out = self.cfg, {}
        v = src.get("vision")
        m = out["vision"] = Modality("vision")
        if v is None or now - v.timestamp > cfg.stale_s:
            m.reason = "no recent camera frames"
        else:
            confs = [d.confidence for d in v.detections]
            m.available, m.reliability = True, (sum(confs) / len(confs) if confs else 0.7)
            m.score = _clamp(v.person_count / cfg.crowd_ref_people)
            m.evidence = [f"{v.person_count} people detected" + (f", mean confidence {m.reliability:.2f}" if confs else "")]
        c = src.get("crowd")
        m = out["crowd"] = Modality("crowd")
        if c is None or now - c.timestamp > cfg.stale_s:
            m.reason = "crowd analytics not running or stale"
        else:
            top = max((r["density"] for r in c.regions), default=0.0)
            parts = [(0.8, c.overcrowded, "overcrowding"), (0.7, c.congestion, f"congestion in {', '.join(c.congested_regions)}"),
                     (0.7, c.unusual_movement, "possible unusual crowd movement"), (0.5 * _clamp(top), top > 0, f"peak region density score {top:.2f}")]
            m.available, m.reliability = True, 1.0
            m.score = max([s for s, on, _ in parts if on] or [0.0])
            m.evidence = [t for s, on, t in parts if on and (s >= 0.5 or t.startswith("peak"))]
        b = out["behaviour"] = Modality("behaviour")
        if not src.get("behaviour_alive"):
            b.reason = "pose analysis not running"
        else:
            evs = [e for e in src.get("behaviour_events", []) if now - e["timestamp"] <= cfg.behaviour_recent_s]
            b.available, b.reliability = True, 0.8
            scored = [(BEHAVIOUR_WEIGHT.get(e["category"], 0.5) * e["confidence"], e) for e in evs]
            b.score = max([s for s, _ in scored] or [0.0])
            b.floor = max([s for s, e in scored if e["category"] == "POSSIBLE_PHYSICAL_ALTERCATION"] or [0.0])
            b.evidence = [f"{e['category']} (track {e['track_id']}, confidence {e['confidence']})" for _, e in scored]
        action = out["action"] = Modality("action")
        action_ev = src.get("action_event")
        if cfg.w_action <= 0:
            action.reason = "action-recognition fusion weight is zero (set NF_FUS_W_ACTION to enable)"
        elif action_ev is None or now - action_ev.timestamp > cfg.stale_s:
            action.reason = "no recent action-recognition model output"
        else:
            label = str(action_ev.label).strip().lower()
            action.available = True
            action.reliability = 0.75
            is_violent = any(k in label for k in ("fight", "violence", "violent", "assault", "altercation")) and not any(k in label for k in ("non-violent", "nonviolent", "non-violence"))
            action.score = _clamp(action_ev.score) if is_violent else 0.0
            action.evidence = [f"video action model classified {action_ev.label} ({action_ev.score:.2f}); model output is supporting evidence, not proof"]
        a = out["audio"] = Modality("audio")
        st = src.get("audio")
        if st is None or not st.is_running or st.last_chunk_timestamp is None or now - st.last_chunk_timestamp > cfg.stale_s:
            a.reason = "microphone not running or stale"
        else:
            rms = st.level_rms if math.isfinite(st.level_rms) else 0.0
            ratio = rms / max(self.audio_base or 1e-4, 1e-4)
            if self.audio_base is None or ratio < cfg.audio_spike_ratio:  # learn the calm level only
                self.audio_base = rms if self.audio_base is None else 0.05 * rms + 0.95 * self.audio_base
                self.audio_n += 1
            a.available = True
            a.reliability = cfg.audio_reliability_cap if self.audio_n >= cfg.audio_warmup else 0.0
            if a.reliability == 0:
                a.reason = "calibrating loudness baseline"
            if rms >= cfg.audio_min_rms and self.audio_n >= cfg.audio_warmup:
                a.score = _clamp((ratio - 1) / (cfg.audio_spike_ratio - 1))
            if a.score > 0:
                a.evidence = [f"loudness {ratio:.1f}x recent baseline (level only; sound type is not classified)"]
            ev = src.get("audio_event")
            if ev is not None and now - ev.timestamp <= cfg.stale_s and ev.label not in ("silence", "calm"):
                note = f"sound classified as {ev.label} ({ev.score:.2f}, {ev.source}); a classification is evidence, not proof"
                if ev.label in RISK_SOUNDS and ev.score >= cfg.audio_event_min_score:
                    a.score = max(a.score, _clamp(ev.score))
                    a.reliability = max(a.reliability, cfg.audio_event_reliability)
                    a.reason = ""
                    a.evidence = [e for e in a.evidence if not e.startswith("loudness")] + [note]
                else:
                    a.evidence = a.evidence + [f"sound classified as {ev.label} ({ev.score:.2f}, {ev.source})"]
        return out

    # ---------- 6.2 / 6.3 fusion and temporal correlation ----------
    def analyze(self, src, now):
        cfg = self.cfg
        mods = self.integrate(src, now)
        cam = (src.get("vision") and src["vision"].camera_id) or (src.get("crowd") and src["crowd"].camera_id) or "unknown"
        live = [m for m in mods.values() if m.available and m.reliability > 0]
        w = {m.name: cfg.weights[m.name] * m.reliability for m in live}
        total_w = sum(w.values())
        fused = sum(w[m.name] * m.score for m in live) / total_w if total_w > 0 else 0.0
        floor = max([m.floor for m in live] or [0.0])
        if floor > fused:
            fused = floor  # e.g. two people fighting: no crowd, but a strong behaviour event
        crowd, vis = src.get("crowd"), src.get("vision")
        h = self.hist.setdefault(cam, deque())
        h.append({"t": now, "count": vis.person_count if vis else (crowd.active_count if crowd else None),
                  "cong": bool(crowd and crowd.congestion), "audio": mods["audio"].score >= 0.5, "sound": self._risk_sound(src, now),
                  "move": bool((crowd and crowd.unusual_movement) or mods["behaviour"].score >= 0.5)})
        while h and now - h[0]["t"] > cfg.window_s:
            h.popleft()
        flags, boost = [], 0.0
        recent = [s for s in h if now - s["t"] <= cfg.congestion_persist_s]
        if len(recent) >= 3 and all(s["cong"] for s in recent) and now - h[0]["t"] >= 0.8 * cfg.congestion_persist_s:
            flags.append("persistent congestion")
            counts = [s["count"] for s in h if s["count"] is not None]
            third = max(len(counts) // 3, 1)
            if len(counts) >= 3 and sum(counts[-third:]) / third >= 1.25 * sum(counts[:third]) / third and counts[-1] - counts[0] >= 2:
                flags.append("potential crowd pressure (density rising while congestion persists)")
                boost += cfg.pressure_boost
        if floor > 0:
            flags.append("possible physical altercation (close contact + sustained fast movement; rule-based)")
        if mods["action"].available and mods["action"].score >= 0.5:
            flags.append("video action model indicates a possible altercation; verify the clip manually")
        near = [s for s in h if now - s["t"] <= cfg.corr_window_s]
        if any(s["audio"] for s in near) and any(s["move"] for s in near):
            kinds = [s["sound"] for s in near if s["audio"] and s.get("sound")]
            flags.append(f"{kinds[-1]} sound together with sudden movement" if kinds
                         else "loud sound together with sudden movement (sound type unknown)")
            boost += cfg.sound_move_boost
        if sum(1 for p, s in zip(list(h), list(h)[1:]) if s["move"] and not p["move"]) >= 3:
            flags.append("repeated unusual-movement episodes")
            boost += cfg.repeat_boost
        score = _clamp(fused + (boost if live else 0.0))
        strong = [m.name for m in live if m.score >= 0.5]
        coverage = total_w / sum(cfg.weights.values()) if sum(cfg.weights.values()) else 0.0
        scores = [m.score for m in live]
        agree = 1 - (max(scores) - min(scores)) if len(scores) > 1 else 0.7
        conf = _clamp(coverage * (0.7 + 0.3 * agree))
        level = "CRITICAL" if score >= cfg.critical else "HIGH" if score >= cfg.high else "MEDIUM" if score >= cfg.medium else "LOW"
        notes = []
        if strong == ["audio"] and level != "LOW":
            level, _ = "MEDIUM", notes.append("capped at MEDIUM: audio alone is not enough for a higher level")
        if level == "CRITICAL" and (len(strong) < 2 or conf < cfg.critical_min_conf):
            level, _ = "HIGH", notes.append("capped at HIGH: CRITICAL needs two independent modalities and enough confidence")
        model_violence = mods["action"].available and mods["action"].score >= 0.6
        pressure = any(x.startswith("potential crowd pressure") for x in flags)
        crowd_abnormal = bool((crowd and mods["crowd"].available and crowd.unusual_movement) or pressure)
        # A large or still crowd is not dangerous by itself: with no abnormal evidence the level stays LOW.
        abnormal = (crowd_abnormal or model_violence or floor > 0
                    or mods["behaviour"].score >= 0.5 or mods["audio"].score >= 0.5)
        if level != "LOW" and not abnormal:
            level = "LOW"
            notes.append("kept at LOW: crowd size or congestion alone is not a risk")
        if model_violence and level in ("LOW", "MEDIUM"):
            level = "HIGH"
            notes.append("raised to HIGH: the video model reports violence; a person must verify it")
        out = self._package(cam, now, mods, w, total_w, score, conf, level, flags, notes, src, strong)
        if level == "LOW" and not abnormal:
            out["explanation"]["summary"] = "No abnormal evidence in the available data."
        out["category"] = categorise(mods["vision"].available or mods["crowd"].available,
                                     model_violence, floor > 0, crowd_abnormal)
        out["explanation"]["category"] = out["category"]  # stored with every event and alert
        out["scene_class"] = None
        if self.scene_model is not None and out["status"] == "ok":
            try:  # the learned label is extra evidence only; it never changes the rule-based level
                out["scene_class"] = sc = self.scene_model.predict(out)
                out["explanation"]["inferred_risk"].append(
                    f"Learned scene class: {sc['label']} (probability {sc['confidence']:.2f}); does not change the risk level")
            except Exception:  # noqa: BLE001
                out["scene_class"] = None
        self.latest = out
        return out

    # ---------- 6.4 explanation ----------
    def _package(self, cam, now, mods, w, total_w, score, conf, level, flags, notes, src, strong):
        missing = [f"{m.name}: {m.reason}" for m in mods.values() if not m.available or m.reliability == 0]
        observed = [f"{m.name}: {e}" for m in mods.values() if m.available for e in m.evidence]
        factors = [f"{m.name} score {m.score:.2f} (weight share {w.get(m.name, 0) / total_w:.0%})"
                   for m in mods.values() if m.name in w and total_w]
        inferred = [f"Risk {level}: fusion score {score:.2f} (thresholds M{self.cfg.medium}/H{self.cfg.high}/C{self.cfg.critical})"
                    ] + flags + notes
        vis, au = src.get("vision"), src.get("audio")
        return {"event_id": "EVT_" + uuid.uuid4().hex[:8].upper(), "camera_id": cam, "timestamp": now,
                "risk_level": level, "fusion_score": round(score, 3), "confidence": round(conf, 3),
                "status": "ok" if w else "insufficient_data",
                "modalities": {m.name: {"available": m.available, "reliability": round(m.reliability, 2),
                                        "score": round(m.score, 2), "evidence": "; ".join(m.evidence) or "none",
                                        "note": m.reason} for m in mods.values()},
                "explanation": {
                    "summary": (f"{level} risk from {', '.join(strong)} evidence." if strong else
                                ("No elevated evidence in the available modalities." if w else "Not enough live data to assess.")),
                    "camera": cam, "modules_contributed": sorted(w),
                    "observed_evidence": observed, "inferred_risk": inferred, "contributing_factors": factors + flags,
                    "missing_evidence": missing,
                    "reasoning": ("Observed evidence comes straight from Modules 2-5; the risk level is an inference "
                                  "from weighted, reliability-adjusted scores. It is not a confirmed incident.")},
                "recommended_action": ACTIONS[level],
                "evidence_refs": {"frame": {"camera_id": cam, "sequence": getattr(vis, "sequence", None), "timestamp": getattr(vis, "timestamp", None)},
                                  "audio": {"timestamp": getattr(au, "last_chunk_timestamp", None), "rms": getattr(au, "level_rms", None),
                                            "event": src["audio_event"].to_dict() if src.get("audio_event") is not None else None}}}


class AlertManager:
    """Turns fusion outputs into alerts with duplicate suppression."""

    def __init__(self, config=None):
        self.cfg = config or FusionConfig()
        self._last = {}  # camera -> (time, level_idx, signature)

    def reset(self):
        self._last.clear()

    def consider(self, out):
        idx = LEVELS.index(out["risk_level"])
        if idx < 1 or out["status"] != "ok":
            return None
        sig = out["risk_level"]
        prev = self._last.get(out["camera_id"])
        if prev and out["timestamp"] - prev[0] < self.cfg.dedupe_s and idx <= prev[1]:
            return None  # same or lower level inside the suppression window (escalations still alert)
        self._last[out["camera_id"]] = (out["timestamp"], idx, sig)
        return {"alert_id": "ALT_" + uuid.uuid4().hex[:8].upper(), "event_id": out["event_id"], "camera_id": out["camera_id"],
                "timestamp": out["timestamp"], "risk_level": out["risk_level"], "fusion_score": out["fusion_score"],
                "confidence": out["confidence"], "contributing_modalities": out["explanation"]["modules_contributed"],
                "evidence_summary": out["explanation"]["observed_evidence"], "reasoning": out["explanation"],
                "recommended_action": out["recommended_action"], "status": "open"}
