import os
from dataclasses import dataclass


@dataclass(frozen=True)
class TrackingConfig:
    trail_length: int = 30      # centre points kept per track
    expire_seconds: float = 2.0  # lost this long -> track record removed
    min_move_px: float = 4.0     # below this net movement = stationary
    speed_window: int = 5        # trailing points used for direction/speed

    def __post_init__(self):
        if self.trail_length < 2 or self.speed_window < 2:
            raise ValueError("trail_length and speed_window must be at least 2")
        if self.expire_seconds <= 0 or self.min_move_px < 0:
            raise ValueError("expire_seconds must be > 0 and min_move_px >= 0")

    @classmethod
    def from_env(cls, env=None):
        env = os.environ if env is None else env
        return cls(trail_length=int(env.get("NF_TRK_TRAIL_LENGTH", cls.trail_length)),
                   expire_seconds=float(env.get("NF_TRK_EXPIRE_S", cls.expire_seconds)),
                   min_move_px=float(env.get("NF_TRK_MIN_MOVE_PX", cls.min_move_px)))
