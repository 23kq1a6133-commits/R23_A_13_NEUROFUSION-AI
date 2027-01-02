import os
from dataclasses import dataclass


@dataclass(frozen=True)
class DetectionConfig:
    model: str = "yolo26n.pt"
    confidence: float = 0.40
    image_size: int = 416
    device: str = "cpu"
    frame_interval: int = 1  # process every Nth camera frame
    enabled: bool = True
    tracking: bool = True

    def __post_init__(self):
        if not self.model.strip():
            raise ValueError("Model name must not be empty")
        if not 0.0 < self.confidence <= 1.0:
            raise ValueError("Confidence must be in (0, 1]")
        if self.image_size < 32 or self.image_size % 32:
            raise ValueError("Image size must be a multiple of 32")
        if self.device != "cpu":
            raise ValueError("Only CPU inference is supported")
        if self.frame_interval < 1:
            raise ValueError("Frame interval must be at least 1")

    @classmethod
    def from_env(cls, env=None):
        env = os.environ if env is None else env
        return cls(
            model=env.get("NF_DET_MODEL", cls.model),
            confidence=float(env.get("NF_DET_CONFIDENCE", cls.confidence)),
            image_size=int(env.get("NF_DET_IMAGE_SIZE", cls.image_size)),
            device=env.get("NF_DET_DEVICE", cls.device).lower(),
            frame_interval=int(env.get("NF_DET_FRAME_INTERVAL", cls.frame_interval)),
            tracking=env.get("NF_DET_TRACKING", "true").lower() in ("1", "true", "yes"),
            enabled=env.get("NF_DET_ENABLED", "true").lower() in ("1", "true", "yes"),
        )
