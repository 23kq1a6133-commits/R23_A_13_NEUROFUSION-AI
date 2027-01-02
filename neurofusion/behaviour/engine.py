import itertools
import time
from collections import Counter, deque
from dataclasses import dataclass, field

import numpy as np

from . import overlay
from .config import BehaviourConfig
from .geometry import associate, observe

UPRIGHT = ("standing", "sitting", "crouching")


@dataclass
class BehaviourResult:
    timestamp: float
    camera_id: str
    tracks: list            # per tracked person: id, bbox, posture, raw_posture, angle, keypoints, kp_conf
    counts: dict
    new_events: list = field(default_factory=list)


class _Person:
    def __init__(self, maxlen):
        self.hist = deque(maxlen=maxlen)   # (t, angle, hip_y, raw posture)
        self.votes = deque(maxlen=8)
        self.sm = None
        self.ref_h = 1.0
        self.stable = "unknown"
        self.changes = deque(maxlen=20)
        self.low_since = self.fall_ev = self.fall_info = self.persist_done = None
        self.unknown_since = self.motion_since = None
        self.motion_last = 0.0
        self.base_motion = None
        self.last_t = 0.0


class BehaviourEngine:
    """Pose -> posture -> possible falls / unusual movement, per Module 3 track ID.
    Events are possibilities with evidence, never confirmed incidents."""

    def __init__(self, config=None, estimator=None):
        self.cfg = config or BehaviourConfig()
        self.estimator = estimator
        self.enabled = True
        self.events = deque(maxlen=self.cfg.max_events)
        self.latest, self.pose_ms, self._n, self._ids = None, 0.0, 0, itertools.count(1)
        self._people, self._cool, self._times = {}, {}, deque(maxlen=10)

    def reset(self):
        self._people.clear(), self._cool.clear(), self.events.clear(), self._times.clear()
        self.latest, self._n = None, 0

    @property
    def pose_fps(self):
        return (len(self._times) - 1) / max(self._times[-1] - self._times[0], 1e-6) if len(self._times) > 1 else 0.0

    def process(self, frame, tracks, camera_id, timestamp, annotated=None, force=False):
        """Called by the inference worker for every processed frame; pose runs every Nth."""
        if not self.enabled:
            return
        self._n += 1
        if force or (self._n - 1) % self.cfg.pose_interval == 0:
            poses = self.estimator.estimate(frame, self.cfg.image_size, self.cfg.device)
            self.pose_ms = self.estimator.last_ms
            self._times.append(time.monotonic())
            self.update(poses, tracks, camera_id, timestamp)
        if annotated is not None and self.latest is not None:
            overlay.draw(annotated, self.latest, self.cfg.kp_conf)

    def _emit(self, st, key, cam, tid, cat, posture, conf, evidence, t, duration=0.0, meas=None, status="active"):
        if t - self._cool.get((cam, tid, cat), -1e9) < self.cfg.event_cooldown_s:
            return None
        self._cool[(cam, tid, cat)] = t
        ev = {"event_id": f"EVT-{next(self._ids):05d}", "timestamp": t, "camera_id": cam, "track_id": tid,
              "category": cat, "posture": posture, "confidence": round(float(min(max(conf, 0), 1)), 2),
              "evidence": evidence, "duration_s": round(duration, 2), "measurements": meas or {}, "status": status}
        self.events.append(ev)
        return ev

    def update(self, poses, tracks, camera_id, timestamp):
        cfg, thr = self.cfg, self.cfg.kp_conf
        live = [t for t in tracks if t.get("status") == "active" and timestamp - t.get("last_seen", timestamp) <= cfg.stale_seconds]
        for key in [k for k, p in self._people.items() if timestamp - p.last_t > cfg.stale_seconds]:
            del self._people[key]  # stale histories
        out, new = [], []
        for ti, pose in associate(poses, live).items():
            trk = live[ti]
            tid = trk["track_id"]
            p = self._people.setdefault((camera_id, tid), _Person(cfg.max_history))
            t_prev = p.last_t
            p.last_t = timestamp
            kps = np.array(pose.keypoints, dtype=float)
            if not np.isfinite(kps).all():
                continue
            prev = p.sm
            p.sm = kps.copy()
            if prev is not None:  # EMA on keypoints that are confident in both frames
                ok = (kps[:, 2] >= thr) & (prev[:, 2] >= thr)
                p.sm[ok, :2] = cfg.smoothing * kps[ok, :2] + (1 - cfg.smoothing) * prev[ok, :2]
            obs = observe(p.sm, thr, cfg)
            bh = max(trk["bbox"][3] - trk["bbox"][1], 1.0)
            p.ref_h = max(bh, 0.995 * p.ref_h)
            p.hist.append((timestamp, obs["angle"], obs["hip_y"], obs["posture"]))
            p.votes.append(obs["posture"])
            top, n = Counter(list(p.votes)[-cfg.posture_votes:]).most_common(1)[0]
            old, p.stable = p.stable, (top if n >= cfg.min_votes else "unknown")
            if p.stable != old and "unknown" not in (old, p.stable):
                p.changes.append(timestamp)
            kc = float(p.sm[p.sm[:, 2] >= thr, 2].mean()) if (p.sm[:, 2] >= thr).any() else 0.0
            meas = {"torso_angle_deg": None if obs["angle"] is None else round(obs["angle"], 1),
                    "hip_y_px": obs["hip_y"], "body_height_px": round(p.ref_h, 1), "valid_keypoints": obs["valid"]}
            for ev in self._rules(p, camera_id, tid, timestamp, t_prev, prev, kc, meas):
                new.append(ev)
            out.append({"track_id": tid, "bbox": trk["bbox"], "posture": p.stable, "raw_posture": obs["posture"],
                        "angle": obs["angle"], "keypoints": p.sm, "kp_conf": kc, "valid_keypoints": obs["valid"]})
        counts = Counter(t["posture"] for t in out)
        self.latest = BehaviourResult(timestamp, camera_id, out, dict(counts), new)
        return self.latest

    def _rules(self, p, cam, tid, t, t_prev, prev, kc, meas):
        cfg, evs = self.cfg, []

        def add(*a, **k):
            if (e := self._emit(p, None, cam, tid, *a, **k)):
                evs.append(e)
        # ---- sudden posture change: large torso-angle swing inside a short window
        recent = [a for (ts, a, _, _) in p.hist if a is not None and t - ts <= cfg.sudden_window_s]
        if len(recent) >= 3 and max(recent) - min(recent) >= cfg.sudden_angle_delta:
            d = max(recent) - min(recent)
            add("SUDDEN_POSTURE_CHANGE", p.stable, min(d / 90, 1) * 0.7 + 0.3 * kc,
                [f"torso angle changed {d:.0f} deg within {cfg.sudden_window_s:.1f}s (limit {cfg.sudden_angle_delta:.0f})"], t, meas=meas)
        # ---- possible fall: upright -> lying drop, then staying low
        if p.stable == "lying":
            if p.low_since is None:
                p.low_since = t
                up = [(ts, a, h) for (ts, a, h, _) in p.hist if a is not None and a <= cfg.bend_angle and t - ts <= cfg.fall_window_s]
                cur = next((h for (_, a, h, _) in reversed(p.hist) if h is not None), None)
                if up and cur is not None:
                    drop = (cur - up[-1][2]) / p.ref_h
                    delta = max(a for (_, a, _, _) in p.hist if a is not None) - up[-1][1]
                    if drop >= cfg.fall_drop_ratio and delta >= cfg.fall_angle_delta:
                        p.fall_info = (drop, delta)
            low_for = t - p.low_since
            if p.fall_info and p.fall_ev is None and low_for >= cfg.low_seconds:
                drop, delta = p.fall_info
                conf = 0.4 * min(delta / 60, 1) + 0.4 * min(drop / 0.4, 1) + 0.2 * kc
                p.fall_ev = self._emit(p, None, cam, tid, "POSSIBLE_FALL", "lying", conf,
                                       [f"torso tilted +{delta:.0f} deg (limit {cfg.fall_angle_delta:.0f})",
                                        f"hips dropped {drop:.2f} body heights (limit {cfg.fall_drop_ratio})",
                                        f"stayed low {low_for:.1f}s (limit {cfg.low_seconds})",
                                        "visual posture only - not a confirmed fall"], t, low_for, meas)
                if p.fall_ev:
                    evs.append(p.fall_ev)
            elif not p.fall_info and not p.persist_done and low_for >= cfg.persistent_low_seconds:
                p.persist_done = True
                add("PERSISTENT_LOW_POSTURE", "lying", 0.5 + 0.5 * kc,
                    [f"lying for {low_for:.0f}s with no preceding upright-to-lying drop (may be intentional)"], t, low_for, meas)
        elif p.stable != "unknown":
            if p.fall_ev:
                p.fall_ev["status"] = "ended"
            p.low_since = p.fall_ev = p.fall_info = None
            p.persist_done = None
        # ---- unusual movement: keypoint motion spike or repeated posture changes
        if prev is not None and t > t_prev and p.sm is not None:
            ok = (p.sm[:, 2] >= cfg.kp_conf) & (prev[:, 2] >= cfg.kp_conf)
            if ok.sum() >= cfg.min_valid_keypoints:
                motion = float(np.linalg.norm(p.sm[ok, :2] - prev[ok, :2], axis=1).mean() / p.ref_h / (t - t_prev))
                spike = motion >= cfg.unusual_min_motion and (p.base_motion is not None and motion >= cfg.unusual_ratio * max(p.base_motion, 0.05))
                if spike:
                    p.motion_since = p.motion_since or t
                    p.motion_last = t
                    if t - p.motion_since >= cfg.unusual_seconds:
                        add("UNUSUAL_MOVEMENT", p.stable, min(motion / 3, 1) * 0.7 + 0.3 * kc,
                            [f"body motion {motion:.1f} body-heights/s vs usual {p.base_motion:.2f} (x{cfg.unusual_ratio:.0f} needed)"], t, t - p.motion_since, meas)
                else:
                    if p.motion_since is not None and t - p.motion_last > 0.5:
                        p.motion_since = None  # short dips inside a burst do not reset it
                    if motion < cfg.unusual_min_motion:  # learn "usual" only from calm frames
                        p.base_motion = motion if p.base_motion is None else 0.1 * motion + 0.9 * p.base_motion
        if sum(t - c <= 5.0 for c in p.changes) >= cfg.repeated_changes:
            add("UNUSUAL_MOVEMENT", p.stable, 0.6, [f"{cfg.repeated_changes}+ posture changes within 5s"], t, meas=meas)
        # ---- insufficient evidence
        if p.stable == "unknown":
            p.unknown_since = p.unknown_since or t
            if t - p.unknown_since >= cfg.unknown_seconds:
                add("UNKNOWN_BEHAVIOUR", "unknown", 0.3, ["too few confident keypoints to judge posture"], t,
                    t - p.unknown_since, meas, status="insufficient_evidence")
        else:
            p.unknown_since = None
        return evs
