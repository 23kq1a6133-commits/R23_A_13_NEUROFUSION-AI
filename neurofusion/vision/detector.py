import logging
import threading
import time
from dataclasses import asdict, dataclass

import cv2

from ..camera_sources.base_camera import validate_frame

log = logging.getLogger("neurofusion.detection")
PERSON_CLASS_ID = 0
FALLBACK_ID_BASE = 1_000_000   # fallback IDs can never collide with ByteTrack IDs
TRACK_FAIL_LIMIT = 3           # consecutive ByteTrack failures before it is switched off for the session


def _iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


class IoUTracker:
    """Minimal fallback tracker (greedy box-overlap matching) used only when ByteTrack is unavailable or
    returns no IDs, so crowd analytics, pose and the altercation check keep working instead of going silent."""

    def __init__(self, iou_min=0.2, max_age_s=1.0):
        self.iou_min, self.max_age_s = iou_min, max_age_s
        self.reset()

    def reset(self):
        self._tracks, self._next = {}, FALLBACK_ID_BASE

    def assign(self, boxes, now=None):
        """boxes: list of (x1, y1, x2, y2). Returns one ID per box."""
        now = time.monotonic() if now is None else now
        self._tracks = {i: t for i, t in self._tracks.items() if now - t[1] <= self.max_age_s}
        pairs = sorted(((_iou(b, t[0]), bi, tid) for bi, b in enumerate(boxes) for tid, t in self._tracks.items()), reverse=True)
        ids, used = [None] * len(boxes), set()
        for score, bi, tid in pairs:
            if score < self.iou_min:
                break
            if ids[bi] is None and tid not in used:
                ids[bi] = tid
                used.add(tid)
        for bi, b in enumerate(boxes):
            if ids[bi] is None:
                ids[bi], self._next = self._next, self._next + 1
            self._tracks[ids[bi]] = (b, now)
        return ids


@dataclass(frozen=True)
class Detection:
    class_id: int
    class_name: str
    confidence: float
    x1: int
    y1: int
    x2: int
    y2: int
    track_id: int | None = None


@dataclass(frozen=True)
class DetectionResult:
    """Stable hand-off format for Module 3."""
    detections: tuple
    inference_ms: float
    frame_width: int
    frame_height: int
    camera_id: str = ""
    sequence: int = -1
    timestamp: float = 0.0

    @property
    def person_count(self):
        return len(self.detections)

    def to_dict(self):
        return {**asdict(self), "person_count": self.person_count}


def _default_factory(path):
    from ultralytics import YOLO  # imported only when the user initializes

    from .runtime import limit_torch_threads
    limit_torch_threads()
    return YOLO(path)


class ModelHolder:
    """Loads one model once; safe to call from several sessions."""

    def __init__(self, config, factory=_default_factory):
        self.config, self._factory = config, factory
        self._lock = threading.Lock()
        self.model = None
        self.error = None

    def load(self):
        with self._lock:
            if self.model is None:
                try:
                    self.model = self._factory(self.config.model)
                    self.error = None
                except Exception as exc:
                    self.error = f"{type(exc).__name__}: {exc}"
                    raise RuntimeError(f"Could not load {self.config.model}: {self.error}") from exc
            return self.model


class PersonDetector:
    def __init__(self, holder):
        self.holder = holder
        self.tracking_error = None      # shown in the dashboard when ByteTrack had to be replaced
        self.tracker_mode = "bytetrack" if holder.config.tracking else "off"
        self._fails = 0
        self._fallback = IoUTracker()

    def reset(self):
        """Forget track IDs (new session or different camera)."""
        predictor = getattr(self.holder.model, "predictor", None)
        for tracker in getattr(predictor, "trackers", []):
            tracker.reset()
        self._fallback.reset()

    def _run_model(self, model, frame, cfg, args):
        """ByteTrack when possible; a tracker failure must never stop person detection."""
        if cfg.tracking and self.tracker_mode == "bytetrack":
            try:
                # ByteTrack also uses weak boxes to keep IDs, so filter by confidence afterwards.
                out = model.track(frame.copy(), conf=min(0.1, cfg.confidence), persist=True, tracker="bytetrack.yaml", **args)
                self._fails = 0
                return out
            except Exception as exc:
                self._fails += 1
                self.tracking_error = f"ByteTrack failed ({type(exc).__name__}: {exc}); using simple built-in tracking"
                log.warning(self.tracking_error)
                if self._fails >= TRACK_FAIL_LIMIT:
                    self.tracker_mode = "iou-fallback"
                    log.error("ByteTrack disabled after %d failures - install the 'lap' package and restart", self._fails)
        return model.predict(frame.copy(), conf=cfg.confidence, **args)

    def detect(self, frame, **meta):
        frame = validate_frame(frame)
        model, cfg = self.holder.model, self.holder.config
        if model is None:
            raise RuntimeError("Model is not initialized")
        height, width = frame.shape[:2]
        start = time.perf_counter()
        # Ultralytics does the resize/letterbox preprocessing itself.
        args = dict(imgsz=cfg.image_size, classes=[PERSON_CLASS_ID], device=cfg.device, verbose=False)
        output = self._run_model(model, frame, cfg, args)
        elapsed = (time.perf_counter() - start) * 1000
        found = []
        boxes = output[0].boxes if output else None
        if boxes is not None:
            raw = getattr(boxes, "id", None)
            ids = raw.tolist() if raw is not None else [None] * len(boxes.conf.tolist())
            for xyxy, conf, cls, tid in zip(boxes.xyxy.tolist(), boxes.conf.tolist(), boxes.cls.tolist(), ids):
                if int(cls) != PERSON_CLASS_ID or conf < cfg.confidence:
                    continue
                x1, y1, x2, y2 = (int(round(v)) for v in xyxy)
                x1, x2 = max(0, x1), min(width - 1, x2)
                y1, y2 = max(0, y1), min(height - 1, y2)
                if x2 > x1 and y2 > y1:
                    found.append(Detection(0, "person", float(conf), x1, y1, x2, y2,
                                           None if tid is None else int(tid)))
        if cfg.tracking and found and all(d.track_id is None for d in found):
            # no IDs came back (ByteTrack missing/failed/silent): give people temporary IDs ourselves
            if self.tracker_mode == "bytetrack" and self.tracking_error is None:
                self.tracking_error = "ByteTrack returned no track IDs; using simple built-in tracking"
            new_ids = self._fallback.assign([(d.x1, d.y1, d.x2, d.y2) for d in found])
            found = [Detection(d.class_id, d.class_name, d.confidence, d.x1, d.y1, d.x2, d.y2, i) for d, i in zip(found, new_ids)]
        return DetectionResult(tuple(found), elapsed, width, height, **meta)


def draw(frame, result):
    image = frame.copy()
    for d in result.detections:
        cv2.rectangle(image, (d.x1, d.y1), (d.x2, d.y2), (0, 220, 0), 2)
        cv2.putText(image, ("person" if d.track_id is None else f"ID {d.track_id}") + f" {d.confidence:.2f}", (d.x1, max(15, d.y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 220, 0), 2)
    cv2.putText(image, f"Persons: {result.person_count}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
    return image
