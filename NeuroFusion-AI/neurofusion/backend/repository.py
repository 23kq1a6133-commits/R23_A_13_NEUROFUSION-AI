import json
import re
import time

from ..camera_sources.url_utils import mask_stream_url

CAMERA_TYPES = ("smartphone", "rtsp", "nvr", "webcam")
ALERT_STATUSES = ("open", "acknowledged", "resolved")
_NEXT = {"open": ("acknowledged", "resolved"), "acknowledged": ("resolved",), "resolved": ()}
_ID = re.compile(r"^[A-Za-z0-9_\-]{1,40}$")


class Conflict(ValueError):
    pass


class Repository:
    """All reads/writes for Module 7 on the shared SQLite store (parameterized queries only)."""

    def __init__(self, store):
        self.s = store

    # ---------- cameras ----------
    def add_camera(self, camera_id, name, type_, url=None):
        if not _ID.match(camera_id or ""):
            raise ValueError("camera_id must be 1-40 letters, digits, '_' or '-'")
        if type_ not in CAMERA_TYPES:
            raise ValueError(f"type must be one of {CAMERA_TYPES}")
        if url and "://" in url and not url.lower().startswith(("rtsp://", "rtsps://", "http://", "https://")):
            raise ValueError("unsupported URL scheme")
        ref = mask_stream_url(url) if url else None  # credentials are never stored
        if self.s.rows("SELECT 1 FROM cameras WHERE camera_id=?", (camera_id,)):
            raise Conflict(f"camera {camera_id} already exists")
        self.s.execute("INSERT INTO cameras VALUES (?,?,?,?,?,?)", (camera_id, name.strip() or camera_id, type_, ref, "registered", time.time()))
        return self.camera(camera_id)

    def delete_camera(self, camera_id):
        if not self.s.execute("DELETE FROM cameras WHERE camera_id=?", (camera_id,)):
            raise KeyError(camera_id)

    def camera(self, camera_id, now=None):
        rows = self.s.rows("SELECT * FROM cameras WHERE camera_id=?", (camera_id,))
        if not rows:
            raise KeyError(camera_id)
        last = self.s.rows("SELECT MAX(ts) AS t FROM detections WHERE camera_id=?", (camera_id,))[0]["t"]
        now = time.time() if now is None else now
        return {**rows[0], "last_seen": last, "status": "active" if last and now - last <= 5 else "idle"}

    def cameras(self, now=None):
        return [self.camera(r["camera_id"], now) for r in self.s.rows("SELECT camera_id FROM cameras ORDER BY created_ts")]

    # ---------- recorder (called by FusionRunner each tick, from real module outputs) ----------
    def record(self, src, out):
        cam, ts = out["camera_id"], out["timestamp"]
        if cam == "unknown":
            return
        self.s.execute("INSERT OR IGNORE INTO cameras VALUES (?,?,?,?,?,?)", (cam, cam, "live", None, "registered", ts))
        v, c = src.get("vision"), src.get("crowd")
        if v is not None:
            boxes = [[d.x1, d.y1, d.x2, d.y2, round(d.confidence, 3), d.track_id] for d in v.detections]
            mean = sum(b[4] for b in boxes) / len(boxes) if boxes else None
            self.s.execute("INSERT OR IGNORE INTO detections (camera_id, ts, person_count, mean_confidence, boxes) VALUES (?,?,?,?,?)",
                           (cam, ts, v.person_count, mean, json.dumps(boxes)))
        if c is not None:
            self.s.execute("INSERT OR IGNORE INTO crowd_observations (camera_id, ts, active_count, max_density, congestion, overcrowded, unusual, direction, avg_speed) VALUES (?,?,?,?,?,?,?,?,?)",
                           (cam, ts, c.active_count, max((r["density"] for r in c.regions), default=0.0), int(c.congestion),
                            int(c.overcrowded), int(c.unusual_movement), c.dominant_direction, c.avg_speed_px_s))
        a = out["modalities"]["audio"]
        if a["available"] and a["score"] >= 0.5:
            sev = (out["evidence_refs"]["audio"].get("event") or {})
            risky = sev.get("label") in ("shout", "impact")
            self.s.execute("INSERT OR IGNORE INTO audio_events (camera_id, ts, kind, sound_class, confidence, level_rms) VALUES (?,?,?,?,?,?)",
                           (cam, ts, "sound_event" if risky else "loudness_spike", sev.get("label") if risky else None,
                            sev.get("score") if risky else a["score"], out["evidence_refs"]["audio"]["rms"]))
        alive = {"detector": v is not None, "tracker": c is not None, "crowd_analytics": c is not None,
                 "behaviour_pose": bool(src.get("behaviour_alive")), "audio_level": a["available"], "fusion": True}
        for name, on in alive.items():
            self.s.execute("INSERT INTO component_status VALUES (?,?,?,?) ON CONFLICT(name) DO UPDATE SET status=excluded.status, last_run=excluded.last_run, info=excluded.info",
                           (name, "running" if on else "no recent data", ts, ""))

    # ---------- reads ----------
    def detections(self, camera_id=None, limit=50):
        q, a = "SELECT * FROM detections" + (" WHERE camera_id=?" if camera_id else "") + " ORDER BY ts DESC LIMIT ?", ((camera_id,) if camera_id else ()) + (min(limit, 500),)
        return [{**r, "boxes": json.loads(r["boxes"] or "[]")} for r in self.s.rows(q, a)]

    def crowd(self, camera_id=None, limit=100):
        return self.s.rows("SELECT * FROM crowd_observations" + (" WHERE camera_id=?" if camera_id else "") + " ORDER BY ts DESC LIMIT ?",
                           ((camera_id,) if camera_id else ()) + (min(limit, 1000),))

    def audio_events(self, camera_id=None, limit=50):
        return self.s.rows("SELECT * FROM audio_events" + (" WHERE camera_id=?" if camera_id else "") + " ORDER BY ts DESC LIMIT ?",
                           ((camera_id,) if camera_id else ()) + (min(limit, 500),))

    def components(self):
        return self.s.rows("SELECT * FROM component_status ORDER BY name")

    def latest_fusion(self, camera_id=None):
        rows = self.s.rows("SELECT * FROM fusion_events" + (" WHERE camera_id=?" if camera_id else "") + " ORDER BY ts DESC LIMIT 1", (camera_id,) if camera_id else ())
        return self._event(rows[0]) if rows else None

    @staticmethod
    def _event(r):
        ex = json.loads(r["explanation"] or "{}")
        return {**r, "explanation": ex, "category": ex.get("category", "Not recorded")}

    def alerts(self, status=None, level=None, limit=50):
        where, args = [], []
        for col, val in (("status", status), ("risk_level", level)):
            if val:
                where.append(f"{col}=?")
                args.append(val)
        rows = self.s.rows("SELECT * FROM explainable_alerts" + (" WHERE " + " AND ".join(where) if where else "") + " ORDER BY ts DESC LIMIT ?", (*args, min(limit, 500)))
        return [{**self._event(r), "human_review": self.alert_review(r["alert_id"])} for r in rows]

    def alert(self, alert_id):
        rows = self.s.rows("SELECT * FROM explainable_alerts WHERE alert_id=?", (alert_id,))
        if not rows:
            raise KeyError(alert_id)
        return {**self._event(rows[0]), "human_review": self.alert_review(alert_id)}

    def set_alert_status(self, alert_id, status):
        if status not in ALERT_STATUSES:
            raise ValueError(f"status must be one of {ALERT_STATUSES}")
        cur = self.alert(alert_id)["status"]
        if status not in _NEXT[cur]:
            raise Conflict(f"cannot change alert from {cur} to {status}")
        self.s.execute("UPDATE explainable_alerts SET status=? WHERE alert_id=? AND status=?", (status, alert_id, cur))
        return self.alert(alert_id)

    def review_alert(self, alert_id, decision, reviewer, note=""):
        """Record a human verdict separately from the AI risk score and alert lifecycle."""
        if decision not in ("correct", "incorrect"):
            raise ValueError("decision must be 'correct' or 'incorrect'")
        reviewer = str(reviewer or "").strip()[:254]
        if not reviewer:
            raise ValueError("A reviewer identity is required.")
        note = str(note or "").strip()[:2000]
        self.alert(alert_id)  # raises KeyError for an unknown alert
        self.s.execute(
            "INSERT INTO human_alert_reviews(alert_id,decision,reviewer,note,reviewed_at) VALUES(?,?,?,?,?) "
            "ON CONFLICT(alert_id) DO UPDATE SET decision=excluded.decision, reviewer=excluded.reviewer, "
            "note=excluded.note, reviewed_at=excluded.reviewed_at",
            (alert_id, decision, reviewer, note, time.time()),
        )
        return self.alert_review(alert_id)

    def alert_review(self, alert_id):
        rows = self.s.rows("SELECT alert_id,decision,reviewer,note,reviewed_at FROM human_alert_reviews WHERE alert_id=?", (alert_id,))
        return rows[0] if rows else None

    def history(self, camera_id=None, risk=None, since=None, until=None, limit=100):
        where, args = [], []
        for sql, val in (("camera_id=?", camera_id), ("risk_level=?", risk), ("ts>=?", since), ("ts<=?", until)):
            if val is not None:
                where.append(sql)
                args.append(val)
        rows = self.s.rows("SELECT event_id, camera_id, ts, risk_level, fusion_score, confidence, status, explanation FROM fusion_events"
                           + (" WHERE " + " AND ".join(where) if where else "") + " ORDER BY ts DESC LIMIT ?", (*args, min(limit, 1000)))
        return [{k: v for k, v in self._event(r).items() if k != "explanation"} for r in rows]

    def evidence(self, event_id):
        rows = self.s.rows("SELECT * FROM fusion_events WHERE event_id=?", (event_id,))
        if not rows:
            raise KeyError(event_id)
        alerts = self.s.rows("SELECT alert_id, status, action FROM explainable_alerts WHERE event_id=?", (event_id,))
        mods = [{**m, "ref": json.loads(m["ref"] or "{}")} for m in self.s.evidence_for(event_id)]
        return {"event": self._event(rows[0]), "modalities": mods, "alerts": alerts}
