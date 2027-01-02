import math
import time
from collections import deque
from dataclasses import asdict, dataclass, field

from .config import AnalyticsConfig
from .regions import RegionManager


@dataclass
class CrowdAnalytics:
    """Stable output format for later modules. Speeds are image-space (pixels/second)."""
    timestamp: float
    camera_id: str
    active_count: int
    total_observed_ids: int
    regions: list            # dicts: name, count, smoothed, density, crowded, avg_speed_px_s, congested
    dominant_direction: str
    avg_speed_px_s: float
    consistency: float
    overcrowded: bool
    congestion: bool
    congested_regions: list
    unusual_movement: bool   # "possible", never a confirmed emergency
    evidence: list = field(default_factory=list)
    processing_ms: float = 0.0
    new_events: list = field(default_factory=list)

    def to_dict(self):
        return asdict(self)


class _Persist:
    def __init__(self):
        self.since, self.active = None, False

    def update(self, cond, t, min_s):
        self.since = (t if self.since is None else self.since) if cond else None
        now = cond and t - self.since >= min_s
        rising, self.active = now and not self.active, now
        return now, rising


class _Cam:
    def __init__(self):
        self.ema, self.total_ema = {}, None
        self.base_speed, self.base_dir = None, None
        self.over, self.unusual = _Persist(), _Persist()
        self.cong = {}


def _direction(vx, vy):
    if abs(vx) >= abs(vy):
        return "right" if vx > 0 else "left"
    return "down" if vy > 0 else "up"


class CrowdAnalyticsEngine:
    def __init__(self, config=None, regions=None):
        self.cfg = config or AnalyticsConfig()
        self.regions = regions or RegionManager.grid(self.cfg.grid_rows, self.cfg.grid_cols)
        self.events = deque(maxlen=self.cfg.max_events)
        self.latest = None
        self._cams = {}

    def reset(self):
        self._cams.clear()
        self.events.clear()
        self.latest = None

    @staticmethod
    def _valid(t, now, stale):
        try:
            x1, y1, x2, y2 = t["bbox"]
            ok = t["status"] == "active" and now - t["last_seen"] <= stale
            return ok and all(map(math.isfinite, (x1, y1, x2, y2))) and x2 > x1 and y2 > y1
        except (KeyError, TypeError, ValueError):
            return False

    def update(self, tracks, total_ids, camera_id, timestamp, frame_size):
        t0, cfg = time.perf_counter(), self.cfg
        st = self._cams.setdefault(camera_id, _Cam())
        w, h = frame_size
        live = [t for t in tracks if self._valid(t, timestamp, cfg.stale_seconds)]
        evidence, new_events = [], []

        def event(kind, region, text):
            e = {"time": timestamp, "camera_id": camera_id, "type": kind, "region": region, "evidence": text}
            self.events.append(e)
            new_events.append(e)

        # --- per-track movement (only tracks with enough history) ---
        sampled, by_region, counts = [], {}, {r.name: 0 for r in self.regions.regions}
        for t in live:
            x1, y1, x2, y2 = t["bbox"]
            name = self.regions.locate((x1 + x2) / 2, y2, w, h)  # feet position
            if name:
                counts[name] += 1
            trail, speed = t.get("trail") or [], t.get("speed_px_s", 0.0)
            if len(trail) >= cfg.min_samples and math.isfinite(speed):
                pts = trail[-cfg.min_samples:]
                dx, dy = pts[-1][0] - pts[0][0], pts[-1][1] - pts[0][1]
                net = math.hypot(dx, dy)
                vec = (dx / net, dy / net) if net >= cfg.min_move_px else None
                sampled.append((name, speed, vec))
                by_region.setdefault(name, []).append(speed)

        # --- density with temporal smoothing ---
        regions_out, congested = [], []
        for r in self.regions.regions:
            n = counts[r.name]
            prev = st.ema.get(r.name)
            ema = n if prev is None else cfg.smoothing * n + (1 - cfg.smoothing) * prev
            st.ema[r.name] = ema
            speeds = by_region.get(r.name, [])
            avg = sum(speeds) / len(speeds) if len(speeds) >= cfg.min_region_samples else None
            crowded = ema >= cfg.region_capacity
            cond = crowded and avg is not None and avg <= cfg.slow_speed_px_s
            on, rising = st.cong.setdefault(r.name, _Persist()).update(cond, timestamp, cfg.congestion_seconds)
            if on:
                congested.append(r.name)
                evidence.append(f"{r.name}: ~{ema:.1f} people (limit {cfg.region_capacity}), "
                                f"avg speed {avg:.0f}px/s <= {cfg.slow_speed_px_s:.0f} for {timestamp - st.cong[r.name].since:.1f}s")
            if rising:
                event("congestion", r.name, evidence[-1])
            regions_out.append({"name": r.name, "count": n, "smoothed": round(ema, 2),
                                "density": round(ema / cfg.region_capacity, 2), "crowded": crowded,
                                "avg_speed_px_s": avg, "congested": on})

        # --- overcrowding (whole view) ---
        total = len(live)
        st.total_ema = total if st.total_ema is None else cfg.smoothing * total + (1 - cfg.smoothing) * st.total_ema
        over, rising = st.over.update(st.total_ema >= cfg.overcrowd_total, timestamp, cfg.overcrowd_seconds)
        if over:
            evidence.append(f"~{st.total_ema:.1f} people in view (limit {cfg.overcrowd_total})")
        if rising:
            event("overcrowding", None, evidence[-1])

        # --- crowd flow and sudden movement ---
        speeds = [s for _, s, _ in sampled]
        avg_speed = sum(speeds) / len(speeds) if speeds else 0.0
        vecs = [v for _, _, v in sampled if v]
        mx = sum(v[0] for v in vecs) / len(vecs) if vecs else 0.0
        my = sum(v[1] for v in vecs) / len(vecs) if vecs else 0.0
        consistency = math.hypot(mx, my)
        direction = _direction(mx, my) if len(vecs) >= cfg.min_moving_people and consistency > 0 else "none"
        raw = False
        if len(vecs) >= cfg.min_moving_people and consistency >= cfg.min_consistency:
            speed_jump = (st.base_speed is not None and avg_speed >= cfg.sudden_min_speed_px_s
                          and avg_speed >= cfg.sudden_speed_ratio * max(st.base_speed, 1.0))
            turned = False
            if st.base_dir is not None:
                bn = math.hypot(*st.base_dir)
                cos = (mx * st.base_dir[0] + my * st.base_dir[1]) / (consistency * bn) if bn else 1
                turned = cos < math.cos(math.radians(cfg.dir_change_deg))
            raw = speed_jump or turned
            if raw:
                evidence.append(f"possible unusual movement: {len(vecs)} people, consistency {consistency:.2f}, "
                                f"speed {avg_speed:.0f}px/s vs baseline {st.base_speed or 0:.0f}px/s"
                                + (", direction reversed" if turned else ""))
        if not raw and sampled:  # learn the normal flow only from calm frames
            a = cfg.baseline_alpha
            st.base_speed = avg_speed if st.base_speed is None else a * avg_speed + (1 - a) * st.base_speed
            if len(vecs) >= cfg.min_moving_people and consistency >= cfg.min_consistency:
                st.base_dir = (mx, my) if st.base_dir is None else (a * mx + (1 - a) * st.base_dir[0],
                                                                    a * my + (1 - a) * st.base_dir[1])
        unusual, rising = st.unusual.update(raw, timestamp, cfg.unusual_seconds)
        if rising:
            event("unusual_movement", None, evidence[-1])

        out = CrowdAnalytics(timestamp, camera_id, total, total_ids, regions_out, direction, avg_speed,
                             consistency, over, bool(congested), congested, unusual, evidence,
                             (time.perf_counter() - t0) * 1000, new_events)
        self.latest = out
        return out
