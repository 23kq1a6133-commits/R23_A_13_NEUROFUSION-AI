import threading
import time
from collections import deque
from dataclasses import dataclass, field

import cv2

from .config import TrackingConfig
from .movement import analyze


@dataclass
class TrackState:
    """Temporary ID inside this camera stream - not a real-world identity."""
    track_id: int
    bbox: tuple
    confidence: float
    first_seen: float
    last_seen: float
    status: str = "active"  # active | lost
    trail: deque = field(default_factory=deque)

    @property
    def center(self):
        return self.trail[-1][:2]

    @property
    def duration(self):
        return self.last_seen - self.first_seen


class TrackManager:
    def __init__(self, config=None):
        self.config = config or TrackingConfig()
        self._lock = threading.Lock()
        self.reset()

    def reset(self):
        with getattr(self, "_lock", threading.Lock()):
            self._tracks, self._ids = {}, set()
            self._new = self._expired = self._detections = self._new_now = 0
            self._times, self._latency = deque(maxlen=20), deque(maxlen=20)
            self._finished = []

    def update(self, result, now=None):
        """Feed one DetectionResult (Module 2). Detections without a track ID are ignored."""
        now = time.time() if now is None else now
        stamp = result.timestamp or now
        cfg = self.config
        with self._lock:
            self._detections, self._new_now = len(result.detections), 0
            seen = set()
            for d in result.detections:
                if d.track_id is None or d.x2 <= d.x1 or d.y2 <= d.y1:
                    continue
                seen.add(d.track_id)
                centre = ((d.x1 + d.x2) / 2, (d.y1 + d.y2) / 2, stamp)
                track = self._tracks.get(d.track_id)
                if track is None:
                    track = self._tracks[d.track_id] = TrackState(
                        d.track_id, (d.x1, d.y1, d.x2, d.y2), d.confidence, stamp, stamp,
                        trail=deque(maxlen=cfg.trail_length))
                    self._new_now += 1
                    if d.track_id not in self._ids:
                        self._new += 1
                    self._ids.add(d.track_id)
                track.bbox, track.confidence = (d.x1, d.y1, d.x2, d.y2), d.confidence
                track.last_seen, track.status = stamp, "active"
                track.trail.append(centre)
            for tid in list(self._tracks):
                track = self._tracks[tid]
                if tid in seen:
                    continue
                track.status = "lost"
                if stamp - track.last_seen > cfg.expire_seconds:
                    self._finished.append(track.duration)
                    del self._tracks[tid]
                    self._expired += 1
            self._times.append(time.monotonic())
            self._latency.append(max(0.0, (now - stamp) * 1000))

    def snapshot(self):
        """Copies safe to use from the UI thread."""
        with self._lock:
            rows = []
            for t in self._tracks.values():
                rows.append({"track_id": t.track_id, "status": t.status, "bbox": t.bbox,
                             "confidence": t.confidence, "first_seen": t.first_seen,
                             "last_seen": t.last_seen, "duration": t.duration,
                             "position": t.center, "trail": [p[:2] for p in t.trail],
                             **analyze(t.trail, self.config.min_move_px, self.config.speed_window)})
            fps = 0.0
            if len(self._times) > 1:
                fps = (len(self._times) - 1) / max(self._times[-1] - self._times[0], 1e-6)
            return {"tracks": rows, "stats": {
                "detections_in_frame": self._detections,
                "active_tracks": sum(r["status"] == "active" for r in rows),
                "lost_pending": sum(r["status"] == "lost" for r in rows),
                "total_unique_ids": len(self._ids), "new_tracks": self._new,
                "new_this_frame": self._new_now, "expired_tracks": self._expired,
                "avg_finished_duration_s": sum(self._finished) / len(self._finished) if self._finished else 0.0,
                "tracking_fps": fps,
                "latency_ms": sum(self._latency) / len(self._latency) if self._latency else 0.0}}

    def draw(self, image):
        for r in self.snapshot()["tracks"]:
            if r["status"] != "active" or len(r["trail"]) < 2:
                continue
            tid = r["track_id"]
            colour = ((37 * tid) % 200 + 55, (91 * tid) % 200 + 55, (17 * tid) % 200 + 55)
            pts = [(int(x), int(y)) for x, y in r["trail"]]
            for a, b in zip(pts, pts[1:]):
                cv2.line(image, a, b, colour, 2)
        return image
