"""Possible physical altercation between nearby people (works with just 2-3 people).

Rule-based, NOT a trained fight classifier: it flags two tracked people who stay in close contact
while the pixels inside and around them move fast for a sustained time. Dancing, sport and hugging
can still look similar, so every event is a *possibility* for a human to review.
It needs no pose model, so it also works when people are small or far from the camera.

False-alarm reduction (v5.2) - the motion test is made relative to the rest of the scene:
  * camera shake: the previous frame is aligned to the current one (phase correlation) before differencing;
  * lighting changes / auto-exposure / flicker: the median frame-to-frame brightness change is removed;
  * busy backgrounds: motion outside the people is measured and subtracted; if too much of the scene
    moves the frame is treated as unreliable and gives no evidence;
  * walking together: pairs travelling in the same direction at similar speed are not flagged;
  * a bystander walking past a stationary person: BOTH people must show their own motion.
Sport / dancing tuning (v5.4):
  * rhythmic motion: dancing, sparring drills and team sport move in repeating cycles, while a struggle is
    erratic. An event therefore waits ~2 s (rhythm_confirm_s) so a cycle can be ruled out. When the pair's motion over the last few seconds repeats with a clear period (autocorrelation
    peak at a 0.3-1.2 s lag and a strongly varying signal) the pair is ignored and counted as "rhythmic_motion".
    Switch off with NF_INT_REJECT_RHYTHMIC=false (a real fight can occasionally look rhythmic).
These filters are untested on real footage; validate with tools/evaluate_altercation.py.
"""
import itertools
import os
import time
from collections import deque
from dataclasses import dataclass, fields

import cv2
import numpy as np

CATEGORY = "POSSIBLE_PHYSICAL_ALTERCATION"


@dataclass(frozen=True)
class InteractionConfig:
    enabled: bool = True
    close_ratio: float = 0.7      # centre distance / mean body height that counts as close contact
    motion_thr: float = 0.10      # share of moving pixels in the pair region (minus background) that counts as "hot"
    pixel_delta: int = 22         # grey-level change that counts as a moving pixel
    window_s: float = 2.5         # evidence window
    min_hits: int = 4             # hot samples needed inside the window
    hit_fraction: float = 0.6     # ...and this share of samples must be hot
    cooldown_s: float = 6.0
    active_s: float = 3.0         # how long the on-screen marker stays after an event
    work_width: int = 320         # frames are shrunk to this width for the motion test (cheap)
    max_tracks: int = 8           # pairs are only tested among the largest N tracks
    # --- false-alarm filters (v5.2) ---
    compensate_shake: bool = True  # align the previous frame to the current one before differencing
    min_bg_area: float = 0.30     # camera shake is only estimated when this much of the frame is NOT people
    max_shift_px: float = 12.0    # camera moved more than this (work pixels) in one step -> frame is unreliable
    bg_motion_max: float = 0.30   # share of non-person area moving above which the scene is unreliable
    min_each_ratio: float = 0.04  # each person's own box must show at least this much motion
    walk_speed: float = 0.25      # body-heights/s: both people travelling at least this fast ...
    walk_cos: float = 0.80        # ... in (nearly) the same direction ...
    walk_speed_ratio: float = 0.50  # ... at similar speeds is "walking together", not a struggle
    velocity_window_s: float = 1.0
    # --- sport / dancing tuning (v5.4) ---
    reject_rhythmic: bool = True   # ignore pairs whose motion repeats in a regular cycle (dancing, drills, sport)
    rhythm_window_s: float = 4.0   # how much motion history is tested for a cycle
    rhythm_min_samples: int = 10   # samples needed before a cycle can be judged
    rhythm_confirm_s: float = 2.0  # an event waits until this much motion history exists, so a cycle can be ruled out
    rhythm_corr: float = 0.55      # autocorrelation peak that counts as "repeating"
    rhythm_min_lag_s: float = 0.3  # shortest cycle considered
    rhythm_max_lag_s: float = 1.2  # longest cycle considered
    rhythm_min_cv: float = 0.25    # motion must actually rise and fall (std / mean) - steady struggling is not a cycle

    @classmethod
    def from_env(cls, env=None):
        env = os.environ if env is None else env
        kw = {}
        for f in fields(cls):
            raw = env.get("NF_INT_" + f.name.upper())
            if raw is None or not raw.strip():
                continue
            kw[f.name] = (raw.lower() in ("1", "true", "yes")) if f.type in (bool, "bool") else \
                (int(raw) if f.type in (int, "int") else float(raw))
        return cls(**kw)


def is_rhythmic(times, values, cfg):
    """True when ``values`` (pair motion over ``times``) repeats with a regular period.

    Resamples to an even grid, removes the mean and looks for an autocorrelation peak between
    ``rhythm_min_lag_s`` and ``rhythm_max_lag_s``. A flat or one-off burst of motion does not qualify.
    """
    t, v = np.asarray(times, float), np.asarray(values, float)
    if len(t) < cfg.rhythm_min_samples or t[-1] - t[0] < 1.5:
        return False
    dt = float(np.median(np.diff(t)))
    if dt <= 0:
        return False
    grid = np.arange(t[0], t[-1], dt)
    x = np.interp(grid, t, v)
    mean = float(x.mean())
    if mean <= 1e-6 or float(x.std()) / mean < cfg.rhythm_min_cv:
        return False
    x = x - mean
    denom = float(np.dot(x, x))
    if denom <= 1e-12:
        return False
    lo, hi = max(1, int(round(cfg.rhythm_min_lag_s / dt))), min(len(x) - 3, int(round(cfg.rhythm_max_lag_s / dt)))
    if hi < lo:
        return False
    peak = max(float(np.dot(x[:-k], x[k:])) / denom * len(x) / (len(x) - k) for k in range(lo, hi + 1))
    return peak >= cfg.rhythm_corr


def _box_ratio(moving, box, scale):
    x1, y1, x2, y2 = (int(max(0, v * scale)) for v in box)
    roi = moving[y1:max(y2, y1 + 1), x1:max(x2, x1 + 1)]
    return float(roi.mean()) if roi.size else 0.0


class InteractionDetector:
    def __init__(self, config=None):
        self.cfg = config or InteractionConfig()
        self.events = deque(maxlen=100)
        self.active = []            # [(x1, y1, x2, y2, until)] markers for the overlay
        self.last_update = 0.0
        self.motion_level = 0.0     # strongest pair motion in the latest frame (for the UI)
        self.reset()

    def reset(self):
        self._prev = self._prev_t = self._prev_cam = None
        self._hist, self._cool, self._cent, self._series = {}, {}, {}, {}
        self.events.clear()
        self.active = []
        self._n = 0
        self.debug = {"tracks": 0, "pairs": [], "bg_motion": 0.0, "scene_unreliable": False, "warming_up": True}
        self.bg_coverage = 1.0
        self.bg_motion = 0.0        # share of non-person pixels that moved in the latest frame
        self.scene_unreliable = False  # True while camera shake / lighting / busy scene hides the evidence
        self.suppressed = {"walking_together": 0, "unreliable_scene": 0, "rhythmic_motion": 0}  # counters for the UI / evaluation

    @property
    def alive(self):
        return self.cfg.enabled and time.time() - self.last_update < 3.0

    def explain(self):
        """One line saying what the detector is doing right now (shown in the dashboard) - why it is quiet."""
        cfg, d = self.cfg, self.debug
        if not cfg.enabled:
            return "Altercation check is switched off (NF_INT_ENABLED=false)."
        if d["warming_up"]:
            return "Waiting for frames."
        if d["tracks"] < 2:
            return f"Needs 2+ tracked people (currently {d['tracks']}). If people are visible but this stays low, person tracking is not producing IDs."
        if d["scene_unreliable"]:
            return f"Ignoring frames: camera moving or busy scene ({d['bg_motion']:.0%} of the background is moving)."
        close = [p for p in d["pairs"] if p["close"]]
        if not close:
            r = min((p["dist_ratio"] for p in d["pairs"]), default=None)
            return f"No two people in close contact (nearest pair {r} body-heights apart; needs <= {cfg.close_ratio})."
        p = max(close, key=lambda q: q["net"])
        if p["walking"]:
            return "Close pair is walking together in one direction (ignored)."
        if p.get("rhythmic"):
            return "Close pair moves in a regular, repeating rhythm (dancing or sport-like; ignored)."
        if p["net"] < cfg.motion_thr:
            return f"Close contact, but motion {p['net']:.0%} is below the {cfg.motion_thr:.0%} threshold."
        if min(p["each"]) < cfg.min_each_ratio:
            return "Close contact and motion, but only one person is moving."
        return f"Close contact + fast motion: building evidence ({p['hits']}/{cfg.min_hits} hits)."

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _people_mask(shape, tracks, scale):
        people = np.zeros(shape, bool)
        for t in tracks:
            x1, y1, x2, y2 = (int(max(0, v * scale)) for v in t["bbox"])
            people[y1:max(y2, y1 + 1) + 2, x1:max(x2, x1 + 1) + 2] = True
        return people

    def _motion_mask(self, gray, prev, people):
        """Boolean map of pixels that really moved: shake-aligned, brightness-change removed.

        Camera motion is estimated from BACKGROUND pixels only (people masked out) and only when enough
        background is visible. In a close-up where people fill the frame, their own movement would otherwise
        be mistaken for camera shake and cancelled - so then no alignment is attempted."""
        cfg = self.cfg
        outside = ~people
        bg_frac = float(outside.mean())
        cur, old = gray.astype(np.float32), prev.astype(np.float32)
        if cfg.compensate_shake and bg_frac >= cfg.min_bg_area:
            a, b = cur - cur[outside].mean(), old - old[outside].mean()
            a[people] = 0.0
            b[people] = 0.0
            (dx, dy), response = cv2.phaseCorrelate(b, a)
            if response >= 0.05:                      # only trust a clear correlation peak
                if np.hypot(dx, dy) > cfg.max_shift_px:
                    return None                       # camera jumped: no reliable evidence this frame
                if np.hypot(dx, dy) >= 0.5:
                    m = np.float32([[1, 0, dx], [0, 1, dy]])
                    old = cv2.warpAffine(old, m, (old.shape[1], old.shape[0]), borderMode=cv2.BORDER_REPLICATE)
        diff = cur - old
        diff -= float(np.median(diff[outside] if bg_frac >= 0.15 else diff))  # global exposure / flicker change
        return np.abs(diff) > cfg.pixel_delta

    def _track_velocity(self, key, now):
        """(vx, vy) in body-heights per second over the last velocity window, or None if unknown."""
        h = self._cent.get(key)
        if not h or len(h) < 2:
            return None
        t1, x1, y1, bh = h[-1]
        old = next((s for s in h if t1 - s[0] <= self.cfg.velocity_window_s), None)
        if old is None or t1 - old[0] < 0.4 * self.cfg.velocity_window_s:
            return None
        dt = t1 - old[0]
        return ((x1 - old[1]) / dt / bh, (y1 - old[2]) / dt / bh)

    def _walking_together(self, ka, kb, now):
        va, vb = self._track_velocity(ka, now), self._track_velocity(kb, now)
        if va is None or vb is None:
            return False
        sa, sb = float(np.hypot(*va)), float(np.hypot(*vb))
        cfg = self.cfg
        if min(sa, sb) < cfg.walk_speed:
            return False
        cos = (va[0] * vb[0] + va[1] * vb[1]) / (sa * sb)
        return cos >= cfg.walk_cos and min(sa, sb) / max(sa, sb) >= cfg.walk_speed_ratio

    # ------------------------------------------------------------------ main
    def update(self, frame, tracks, camera_id, timestamp, annotated=None):
        cfg = self.cfg
        if not cfg.enabled or frame is None:
            return []
        h, w = frame.shape[:2]
        scale = min(1.0, cfg.work_width / w)
        small = cv2.resize(frame, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA) if scale < 1 else frame
        gray = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (5, 5), 0)
        prev, prev_t, prev_cam = self._prev, self._prev_t, self._prev_cam
        self._prev, self._prev_t, self._prev_cam = gray, timestamp, camera_id
        self.last_update = time.time()
        self.active = [a for a in self.active if a[4] > timestamp]
        live_all = [t for t in tracks if t.get("status") == "active"]
        self.debug = {"tracks": len(live_all), "pairs": [], "bg_motion": 0.0, "scene_unreliable": False, "warming_up": True}
        for t in live_all:  # centre-point history for the walking-together test
            bb = t["bbox"]
            self._cent.setdefault((camera_id, t["track_id"]), deque(maxlen=30)).append(
                (timestamp, (bb[0] + bb[2]) / 2, (bb[1] + bb[3]) / 2, max(bb[3] - bb[1], 1.0)))
        if prev is None or prev_cam != camera_id or prev.shape != gray.shape or not 0.02 <= timestamp - prev_t <= 1.0:
            return []
        people = self._people_mask(gray.shape, live_all, scale)
        moving = self._motion_mask(gray, prev, people)
        # --- how much of the scene OUTSIDE people moves (trees, screens, passing cars, residual shake)
        outside = ~people
        self.bg_coverage = float(outside.mean())
        self.bg_motion, self.scene_unreliable = 0.0, moving is None
        if moving is not None:
            if self.bg_coverage >= 0.15:              # too little background left = no meaningful estimate
                self.bg_motion = float(moving[outside].mean())
            self.scene_unreliable = self.bg_motion > cfg.bg_motion_max
        dbg_pairs = []
        live = sorted(live_all, key=lambda t: -(t["bbox"][2] - t["bbox"][0]) * (t["bbox"][3] - t["bbox"][1]))[:cfg.max_tracks]
        new, best = [], 0.0
        for a, b in itertools.combinations(live, 2):
            ba, bb = a["bbox"], b["bbox"]
            ha, hb = max(ba[3] - ba[1], 1.0), max(bb[3] - bb[1], 1.0)
            dist = float(np.hypot((ba[0] + ba[2]) / 2 - (bb[0] + bb[2]) / 2, (ba[1] + ba[3]) / 2 - (bb[1] + bb[3]) / 2))
            close = dist / ((ha + hb) / 2) <= cfg.close_ratio
            ux1, uy1 = min(ba[0], bb[0]), min(ba[1], bb[1])
            ux2, uy2 = max(ba[2], bb[2]), max(ba[3], bb[3])
            key = (camera_id, min(a["track_id"], b["track_id"]), max(a["track_id"], b["track_id"]))
            hist = self._hist.setdefault(key, deque(maxlen=64))
            net = ra = rb = 0.0
            hot = walking = rhythmic = False
            if moving is not None and not self.scene_unreliable:
                net = max(0.0, _box_ratio(moving, (ux1, uy1, ux2, uy2), scale) - self.bg_motion)
                ra = _box_ratio(moving, ba, scale) - self.bg_motion
                rb = _box_ratio(moving, bb, scale) - self.bg_motion
                hot = close and net >= cfg.motion_thr and min(ra, rb) >= cfg.min_each_ratio
                ser = self._series.setdefault(key, deque(maxlen=96))
                ser.append((timestamp, net))
                while ser and timestamp - ser[0][0] > cfg.rhythm_window_s:
                    ser.popleft()
                if hot and self._walking_together((camera_id, a["track_id"]), (camera_id, b["track_id"]), timestamp):
                    hot, walking = False, True
                    self.suppressed["walking_together"] += 1
                elif hot and cfg.reject_rhythmic and is_rhythmic([s[0] for s in ser], [s[1] for s in ser], cfg):
                    hot, rhythmic = False, True
                    self.suppressed["rhythmic_motion"] += 1
                    hist_old = list(hist)  # earlier "hot" samples of this cycle must not add up to an event later
                    hist.clear()
                    hist.extend((t_, False, n_) for t_, _, n_ in hist_old)
            elif close:
                self.suppressed["unreliable_scene"] += 1
            hist.append((timestamp, hot, net))
            dbg_pairs.append({"ids": (key[1], key[2]), "close": close, "dist_ratio": round(dist / ((ha + hb) / 2), 2),
                              "net": round(net, 3), "each": (round(ra, 3), round(rb, 3)), "hot": hot, "walking": walking, "rhythmic": rhythmic,
                              "hits": sum(1 for _, h_, _ in hist if h_)})
            while hist and timestamp - hist[0][0] > cfg.window_s:
                hist.popleft()
            if close:
                best = max(best, net)
            hits = sum(1 for _, hot_, _ in hist if hot_)
            ser = self._series.get(key)
            judged = (not cfg.reject_rhythmic) or bool(ser and ser[-1][0] - ser[0][0] >= cfg.rhythm_confirm_s)
            if judged and hits >= cfg.min_hits and hits / len(hist) >= cfg.hit_fraction and timestamp - self._cool.get(key, -1e9) >= cfg.cooldown_s:
                self._cool[key] = timestamp
                mean_ratio = float(np.mean([r for _, hot_, r in hist if hot_]))
                conf = round(min(0.5 + 0.5 * min(mean_ratio / (3 * cfg.motion_thr), 1.0), 0.95), 2)
                ev = {"event_id": f"INT-{int(timestamp * 1000) % 10**8:08d}", "timestamp": timestamp, "camera_id": camera_id,
                      "track_id": f"{key[1]}+{key[2]}", "category": CATEGORY, "posture": "close contact",
                      "confidence": conf,
                      "evidence": [f"tracks {key[1]} and {key[2]} stayed in close contact for {timestamp - hist[0][0]:.1f}s",
                                   f"{mean_ratio:.0%} of pixels around them moved fast beyond the background (limit {cfg.motion_thr:.0%}); "
                                   f"camera shake and lighting changes were compensated",
                                   "rule-based motion check - not a confirmed fight"],
                      "duration_s": round(timestamp - hist[0][0], 2),
                      "measurements": {"motion_ratio": round(mean_ratio, 3), "background_motion": round(self.bg_motion, 3)},
                      "status": "active"}
                self.events.append(ev)
                new.append(ev)
                self.active.append((ux1, uy1, ux2, uy2, timestamp + cfg.active_s))
        self.motion_level = best
        self.debug = {"tracks": len(live_all), "pairs": dbg_pairs[:6], "bg_motion": round(self.bg_motion, 3),
                      "bg_coverage": round(self.bg_coverage, 2), "scene_unreliable": self.scene_unreliable, "warming_up": False}
        for k in [k for k, hq in self._hist.items() if not hq or timestamp - hq[-1][0] > 10.0]:
            self._hist.pop(k, None)
        for k in [k for k, hq in self._cent.items() if not hq or timestamp - hq[-1][0] > 10.0]:
            self._cent.pop(k, None)
        for k in [k for k, hq in self._series.items() if not hq or timestamp - hq[-1][0] > 10.0]:
            self._series.pop(k, None)
        if annotated is not None:
            draw(annotated, self.active)
        return new


def draw(image, active):
    for x1, y1, x2, y2, _ in active:
        cv2.rectangle(image, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 255), 3)
        cv2.putText(image, "POSSIBLE ALTERCATION", (int(x1), max(18, int(y1) - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    return image
