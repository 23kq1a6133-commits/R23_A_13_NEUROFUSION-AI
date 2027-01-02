import os
from dataclasses import dataclass, fields


@dataclass(frozen=True)
class AnalyticsConfig:
    grid_rows: int = 3
    grid_cols: int = 3
    region_capacity: int = 3         # persons in one region that count as "crowded"
    overcrowd_total: int = 10        # smoothed persons in the whole view
    overcrowd_seconds: float = 2.0
    congestion_seconds: float = 3.0  # crowded + slow must persist this long
    slow_speed_px_s: float = 20.0
    min_region_samples: int = 2      # tracks with enough history needed for a region speed
    min_samples: int = 5             # trail points before a track's movement is used
    min_move_px: float = 4.0
    smoothing: float = 0.4           # EMA weight of the newest count (1 = no smoothing)
    min_moving_people: int = 3
    min_consistency: float = 0.6     # 0..1, how aligned the movers are
    sudden_speed_ratio: float = 2.5
    sudden_min_speed_px_s: float = 80.0
    dir_change_deg: float = 90.0
    unusual_seconds: float = 0.5
    baseline_alpha: float = 0.1
    stale_seconds: float = 2.0
    max_events: int = 50

    def __post_init__(self):
        if self.grid_rows < 1 or self.grid_cols < 1 or self.region_capacity < 1:
            raise ValueError("grid and region_capacity must be >= 1")
        if not 0 < self.smoothing <= 1 or not 0 < self.baseline_alpha <= 1:
            raise ValueError("smoothing values must be in (0, 1]")
        if self.min_samples < 2:
            raise ValueError("min_samples must be >= 2")

    @classmethod
    def from_env(cls, env=None):
        env = os.environ if env is None else env
        kwargs = {}
        for f in fields(cls):
            raw = env.get("NF_CRD_" + f.name.upper())
            if raw is not None:
                kwargs[f.name] = f.type(raw) if callable(f.type) else float(raw)
        return cls(**kwargs)
