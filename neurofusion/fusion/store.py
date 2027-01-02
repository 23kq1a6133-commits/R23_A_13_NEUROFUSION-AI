import json
import sqlite3
import threading
import time
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS fusion_events (event_id TEXT PRIMARY KEY, camera_id TEXT NOT NULL, ts REAL NOT NULL,
  risk_level TEXT NOT NULL, fusion_score REAL, confidence REAL, status TEXT, explanation TEXT);
CREATE TABLE IF NOT EXISTS multimodal_evidence (id INTEGER PRIMARY KEY AUTOINCREMENT,
  event_id TEXT NOT NULL REFERENCES fusion_events(event_id) ON DELETE CASCADE, modality TEXT NOT NULL,
  available INTEGER, reliability REAL, score REAL, evidence TEXT, ref TEXT);
CREATE TABLE IF NOT EXISTS explainable_alerts (alert_id TEXT PRIMARY KEY,
  event_id TEXT NOT NULL REFERENCES fusion_events(event_id) ON DELETE CASCADE, camera_id TEXT, ts REAL,
  risk_level TEXT, fusion_score REAL, confidence REAL, status TEXT DEFAULT 'open', explanation TEXT, action TEXT);
CREATE TABLE IF NOT EXISTS event_history (id INTEGER PRIMARY KEY AUTOINCREMENT, camera_id TEXT, ts REAL,
  risk_level TEXT, fusion_score REAL, event_id TEXT);
CREATE TABLE IF NOT EXISTS human_alert_reviews (
  alert_id TEXT PRIMARY KEY REFERENCES explainable_alerts(alert_id) ON DELETE CASCADE,
  decision TEXT NOT NULL CHECK(decision IN ('correct','incorrect')),
  reviewer TEXT NOT NULL, note TEXT NOT NULL DEFAULT '', reviewed_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_events_cam_ts ON fusion_events(camera_id, ts);
CREATE TABLE IF NOT EXISTS cameras (camera_id TEXT PRIMARY KEY, name TEXT NOT NULL, type TEXT NOT NULL,
  url_ref TEXT, status TEXT DEFAULT 'registered', created_ts REAL NOT NULL);
CREATE TABLE IF NOT EXISTS detections (id INTEGER PRIMARY KEY AUTOINCREMENT,
  camera_id TEXT NOT NULL REFERENCES cameras(camera_id) ON DELETE CASCADE, ts REAL NOT NULL,
  person_count INTEGER, mean_confidence REAL, boxes TEXT, UNIQUE(camera_id, ts));
CREATE TABLE IF NOT EXISTS crowd_observations (id INTEGER PRIMARY KEY AUTOINCREMENT,
  camera_id TEXT NOT NULL REFERENCES cameras(camera_id) ON DELETE CASCADE, ts REAL NOT NULL,
  active_count INTEGER, max_density REAL, congestion INTEGER, overcrowded INTEGER, unusual INTEGER,
  direction TEXT, avg_speed REAL, UNIQUE(camera_id, ts));
CREATE TABLE IF NOT EXISTS audio_events (id INTEGER PRIMARY KEY AUTOINCREMENT,
  camera_id TEXT NOT NULL REFERENCES cameras(camera_id) ON DELETE CASCADE, ts REAL NOT NULL,
  kind TEXT NOT NULL, sound_class TEXT, confidence REAL, level_rms REAL, UNIQUE(camera_id, ts, kind));
CREATE TABLE IF NOT EXISTS component_status (name TEXT PRIMARY KEY, status TEXT, last_run REAL, info TEXT);
CREATE INDEX IF NOT EXISTS ix_det_cam_ts ON detections(camera_id, ts);
CREATE INDEX IF NOT EXISTS ix_crowd_cam_ts ON crowd_observations(camera_id, ts);
CREATE INDEX IF NOT EXISTS ix_alerts_status ON explainable_alerts(status, ts);
"""


class EvidenceStore:
    """One shared SQLite connection. Stores references and short text, not video or audio."""

    def __init__(self, path):
        if path != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(path, check_same_thread=False)
        self._db.execute("PRAGMA foreign_keys=ON")
        self._lock = threading.Lock()
        with self._lock:
            self._db.executescript(SCHEMA)  # CREATE IF NOT EXISTS: safe on existing data

    def save(self, out, alert=None):
        refs = out["evidence_refs"]
        with self._lock, self._db:
            self._db.execute("INSERT INTO fusion_events VALUES (?,?,?,?,?,?,?,?)",
                             (out["event_id"], out["camera_id"], out["timestamp"], out["risk_level"], out["fusion_score"],
                              out["confidence"], out["status"], json.dumps(out["explanation"])))
            for name, m in out["modalities"].items():
                self._db.execute("INSERT INTO multimodal_evidence (event_id, modality, available, reliability, score, evidence, ref) VALUES (?,?,?,?,?,?,?)",
                                 (out["event_id"], name, int(m["available"]), m["reliability"], m["score"], m["evidence"],
                                  json.dumps(refs["audio"] if name == "audio" else refs["frame"])))
            self._db.execute("INSERT INTO event_history (camera_id, ts, risk_level, fusion_score, event_id) VALUES (?,?,?,?,?)",
                             (out["camera_id"], out["timestamp"], out["risk_level"], out["fusion_score"], out["event_id"]))
            if alert:
                self._db.execute("INSERT INTO explainable_alerts VALUES (?,?,?,?,?,?,?,?,?,?)",
                                 (alert["alert_id"], alert["event_id"], alert["camera_id"], alert["timestamp"], alert["risk_level"],
                                  alert["fusion_score"], alert["confidence"], alert["status"], json.dumps(alert["reasoning"]),
                                  alert["recommended_action"]))

    def execute(self, sql, args=()):
        with self._lock, self._db:
            return self._db.execute(sql, args).rowcount

    def rows(self, sql, args=()):
        with self._lock:
            cur = self._db.execute(sql, args)
            cols = [c[0] for c in cur.description]
            return [dict(zip(cols, r)) for r in cur.fetchall()]

    def recent_alerts(self, limit=20):
        return self.rows("SELECT * FROM explainable_alerts ORDER BY ts DESC LIMIT ?", (limit,))

    def evidence_for(self, event_id):
        return self.rows("SELECT modality, available, reliability, score, evidence, ref FROM multimodal_evidence WHERE event_id=?", (event_id,))

    def purge_older_than(self, days, now=None):
        """Data-retention: delete monitoring records older than `days` (0 disables). Events that still have an
        OPEN alert are kept until someone handles the alert. Returns the number of rows removed."""
        if not days or days <= 0:
            return 0
        cutoff = (time.time() if now is None else now) - days * 86400
        total = 0
        with self._lock, self._db:
            for sql in (
                "DELETE FROM fusion_events WHERE ts<? AND event_id NOT IN (SELECT event_id FROM explainable_alerts WHERE status='open')",
                "DELETE FROM event_history WHERE ts<? AND event_id NOT IN (SELECT event_id FROM explainable_alerts WHERE status='open')",
                "DELETE FROM detections WHERE ts<?",
                "DELETE FROM crowd_observations WHERE ts<?",
                "DELETE FROM audio_events WHERE ts<?",
            ):
                total += self._db.execute(sql, (cutoff,)).rowcount
        return total

    def close(self):
        with self._lock:
            self._db.close()
