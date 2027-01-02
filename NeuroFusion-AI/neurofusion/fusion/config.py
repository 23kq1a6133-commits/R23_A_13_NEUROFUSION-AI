import os
from dataclasses import dataclass, fields


@dataclass(frozen=True)
class FusionConfig:
    w_vision: float = 0.20
    w_audio: float = 0.15
    w_crowd: float = 0.35
    w_behaviour: float = 0.30
    w_action: float = 0.0             # optional ONNX clip classifier; opt in explicitly
    stale_s: float = 3.0              # a modality older than this counts as unavailable
    window_s: float = 30.0            # temporal history length
    corr_window_s: float = 5.0        # "at the same time" for sound + movement
    congestion_persist_s: float = 10.0
    crowd_ref_people: int = 10        # people count that maps to a vision score of 1.0
    behaviour_recent_s: float = 10.0
    audio_min_rms: float = 0.01
    audio_spike_ratio: float = 4.0    # loudness vs recent baseline that maps to score 1.0
    audio_warmup: int = 20            # samples before the loudness baseline is trusted
    audio_reliability_cap: float = 0.6  # loudness alone is not a sound classification
    audio_event_min_score: float = 0.50   # a classified shout/impact must reach this strength to count
    audio_event_reliability: float = 0.70  # reliability of a classified sound (higher than loudness alone)
    pressure_boost: float = 0.15
    sound_move_boost: float = 0.15
    repeat_boost: float = 0.05
    medium: float = 0.35
    high: float = 0.60
    critical: float = 0.80
    critical_min_conf: float = 0.60
    dedupe_s: float = 60.0
    event_interval_s: float = 5.0     # how often a non-alert event row may be stored
    interval_s: float = 1.0
    db_path: str = ""
    scene_model_path: str = ""        # optional trained 4-class scene model (see tools/train_four_class.py)

    def __post_init__(self):
        if not 0 < self.medium < self.high < self.critical <= 1:
            raise ValueError("thresholds must satisfy 0 < medium < high < critical <= 1")
        if min(self.w_vision, self.w_audio, self.w_crowd, self.w_behaviour, self.w_action) < 0 or self.interval_s <= 0:
            raise ValueError("weights must be >= 0 and interval_s > 0")

    @property
    def weights(self):
        return {"vision": self.w_vision, "audio": self.w_audio, "crowd": self.w_crowd,
                "behaviour": self.w_behaviour, "action": self.w_action}

    @classmethod
    def from_env(cls, env=None):
        env = os.environ if env is None else env
        return cls(**{f.name: f.type(env["NF_FUS_" + f.name.upper()]) for f in fields(cls)
                      if "NF_FUS_" + f.name.upper() in env})
