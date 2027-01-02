import time
from dataclasses import dataclass

import numpy as np

from ..camera_sources.base_camera import validate_frame

NAMES = ["nose", "l_eye", "r_eye", "l_ear", "r_ear", "l_shoulder", "r_shoulder", "l_elbow", "r_elbow",
         "l_wrist", "r_wrist", "l_hip", "r_hip", "l_knee", "r_knee", "l_ankle", "r_ankle"]
SKELETON = [(5, 7), (7, 9), (6, 8), (8, 10), (5, 6), (5, 11), (6, 12), (11, 12), (11, 13), (13, 15),
            (12, 14), (14, 16), (0, 5), (0, 6)]


@dataclass
class Pose:
    bbox: tuple            # x1, y1, x2, y2
    keypoints: np.ndarray  # (17, 3): x, y, confidence


class PoseEstimator:
    """Runs a pretrained pose model (loaded once by ModelHolder). No training here."""

    def __init__(self, holder):
        self.holder = holder
        self.last_ms = 0.0

    def estimate(self, frame, image_size=416, device="cpu"):
        frame = validate_frame(frame)
        model = self.holder.model
        if model is None:
            raise RuntimeError("Pose model is not initialized")
        start = time.perf_counter()
        out = model.predict(frame, imgsz=image_size, device=device, verbose=False)
        self.last_ms = (time.perf_counter() - start) * 1000
        poses = []
        if not out or out[0].keypoints is None or out[0].boxes is None:
            return poses
        xy = np.asarray(out[0].keypoints.xy.tolist(), dtype=float)
        cf = out[0].keypoints.conf
        cf = np.asarray(cf.tolist(), dtype=float) if cf is not None else np.ones(xy.shape[:2])
        for box, pts, conf in zip(out[0].boxes.xyxy.tolist(), xy, cf):
            if pts.shape != (17, 2):
                continue  # unexpected keypoint layout
            poses.append(Pose(tuple(float(v) for v in box), np.column_stack([pts, conf])))
        return poses
