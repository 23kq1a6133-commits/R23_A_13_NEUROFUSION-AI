import os
from dataclasses import dataclass, fields


@dataclass(frozen=True)
class BehaviourConfig:
    model: str = "yolo26n-pose.pt"   # name or path to pose weights
    device: str = "cpu"
    kp_conf: float = 0.40            # keypoint confidence threshold
    image_size: int = 416
    pose_interval: int = 3           # run pose on every Nth processed frame
    smoothing: float = 0.5           # EMA weight of the newest keypoints
    posture_votes: int = 5           # frames voted over for a stable posture
    min_votes: int = 3
    min_valid_keypoints: int = 6
    lying_angle: float = 60.0        # torso angle from vertical (deg)
    bend_angle: float = 30.0
    fall_window_s: float = 2.0
    fall_angle_delta: float = 40.0
    fall_drop_ratio: float = 0.20    # hip drop / body height
    low_seconds: float = 2.0         # event persistence: stay low this long after the drop
    persistent_low_seconds: float = 10.0
    sudden_angle_delta: float = 45.0
    sudden_window_s: float = 1.0
    unusual_ratio: float = 3.0
    unusual_min_motion: float = 1.0  # body-heights per second
    unusual_seconds: float = 0.5
    repeated_changes: int = 4        # posture changes within 5 s
    unknown_seconds: float = 5.0
    event_cooldown_s: float = 5.0
    max_history: int = 30
    stale_seconds: float = 3.0
    max_events: int = 100

    def __post_init__(self):
        if self.device != "cpu":
            raise ValueError("Only CPU inference is supported")
        if not 0 < self.kp_conf < 1 or not 0 < self.smoothing <= 1:
            raise ValueError("kp_conf and smoothing must be in (0, 1)")
        if self.image_size < 32 or self.image_size % 32 or self.pose_interval < 1 or self.max_history < 5:
            raise ValueError("invalid image_size, pose_interval or max_history")

    @classmethod
    def from_env(cls, env=None):
        env = os.environ if env is None else env
        kw = {f.name: f.type(env["NF_BHV_" + f.name.upper()]) for f in fields(cls)
              if "NF_BHV_" + f.name.upper() in env}
        return cls(**kw)
