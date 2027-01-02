"""Optional clip-level action recognition adapters (VideoMAE and ONNX).

The VideoMAE adapter loads Hugging Face video-classification checkpoints; the
ONNX adapter remains available for user-supplied ONNX models.

Expected ONNX model contract: float32 input [1, 3, T, H, W], RGB in [0, 1],
output [1, num_classes] (logits or probabilities). Supply the class order with
NF_ACTION_LABELS. No trained action-recognition weights are distributed.
"""
from __future__ import annotations

import logging
import os
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

log = logging.getLogger("neurofusion.action")


@dataclass(frozen=True)
class ActionEvent:
    label: str
    score: float
    timestamp: float
    source: str = "onnx"

    def to_dict(self) -> dict:
        return {"label": self.label, "score": round(float(self.score), 4),
                "timestamp": float(self.timestamp), "source": self.source}


def preprocess_clip(frames, clip_length: int = 16, image_size: int = 224) -> np.ndarray:
    """Convert BGR frames to a normalized ONNX input tensor [1,3,T,H,W]."""
    if clip_length < 2 or image_size < 16:
        raise ValueError("clip_length must be >= 2 and image_size must be >= 16")
    frames = list(frames)
    if not frames:
        raise ValueError("at least one frame is required")
    picks = np.linspace(0, len(frames) - 1, clip_length).round().astype(int)
    clip = []
    for idx in picks:
        frame = np.asarray(frames[idx])
        if frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError("each frame must be a BGR HxWx3 image")
        resized = cv2.resize(frame, (image_size, image_size), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        clip.append(rgb.astype(np.float32) / 255.0)
    # T,H,W,C -> 1,C,T,H,W
    return np.transpose(np.stack(clip, axis=0), (3, 0, 1, 2))[None, ...].astype(np.float32)


class ONNXActionClassifier:
    """CPU ONNX Runtime wrapper. The model and label mapping are user supplied."""

    def __init__(self, model_path: str, labels: list[str], clip_length: int = 16,
                 image_size: int = 224, providers=None):
        if not model_path or not Path(model_path).is_file():
            raise FileNotFoundError(f"action model not found: {model_path!r}")
        if len(labels) < 2 or any(not str(x).strip() for x in labels):
            raise ValueError("at least two non-empty action labels are required")
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise RuntimeError("Install optional dependency: pip install onnxruntime") from exc
        self.session = ort.InferenceSession(model_path, providers=providers or ["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        self.labels = [str(x).strip() for x in labels]
        self.clip_length, self.image_size = int(clip_length), int(image_size)
        self.model_path = str(model_path)

    def predict(self, frames) -> ActionEvent:
        tensor = preprocess_clip(frames, self.clip_length, self.image_size)
        raw = np.asarray(self.session.run(None, {self.input_name: tensor})[0], dtype=np.float64).reshape(-1)
        if raw.size != len(self.labels) or not np.isfinite(raw).all():
            raise ValueError(f"model returned {raw.size} scores for {len(self.labels)} labels")
        # Accept either normalized probabilities or raw logits.
        if np.any(raw < 0) or not np.isclose(raw.sum(), 1.0, atol=1e-3):
            raw = np.exp(raw - np.max(raw))
            raw = raw / max(float(raw.sum()), 1e-12)
        idx = int(np.argmax(raw))
        return ActionEvent(self.labels[idx], float(raw[idx]), time.time(), Path(self.model_path).name)


class ActionRecognitionMonitor:
    """Polls the latest annotated camera frame and classifies rolling clips off-thread."""

    def __init__(self, frame_provider: Callable, classifier: ONNXActionClassifier,
                 sample_interval_s: float = 0.25, classify_interval_s: float = 2.0,
                 min_score: float = 0.65):
        if sample_interval_s <= 0 or classify_interval_s <= 0 or not 0 <= min_score <= 1:
            raise ValueError("invalid action monitor timing or threshold")
        self.frame_provider, self.classifier = frame_provider, classifier
        self.sample_interval_s, self.classify_interval_s, self.min_score = sample_interval_s, classify_interval_s, min_score
        self._frames = deque(maxlen=max(classifier.clip_length * 4, classifier.clip_length))
        self._stop = threading.Event()
        self._thread = None
        self._lock = threading.Lock()
        self.latest: ActionEvent | None = None
        self.error: str | None = None

    @property
    def is_running(self):
        return self._thread is not None and self._thread.is_alive()

    def start(self):
        if self.is_running:
            return False
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="nf-action", daemon=True)
        self._thread.start()
        return True

    def stop(self, timeout: float = 3.0):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout)

    def _run(self):
        last_sample = last_classify = 0.0
        while not self._stop.is_set():
            now = time.monotonic()
            try:
                packet = self.frame_provider()
                if packet is not None:
                    frame = packet[0] if isinstance(packet, tuple) else getattr(packet, "frame", None)
                    packet_ts = getattr(packet, "timestamp", None)
                    fresh = packet_ts is None or (time.time() - float(packet_ts) <= 2.0)
                    if frame is not None and fresh and now - last_sample >= self.sample_interval_s:
                        self._frames.append(np.asarray(frame).copy())
                        last_sample = now
                    if len(self._frames) >= self.classifier.clip_length and now - last_classify >= self.classify_interval_s:
                        event = self.classifier.predict(list(self._frames))
                        with self._lock:
                            self.latest = event if event.score >= self.min_score else None
                            self.error = None
                        last_classify = now
            except Exception as exc:  # optional model failures never stop camera/fusion
                self.error = f"{type(exc).__name__}: {exc}"
                log.warning("Action recognition unavailable: %s", self.error)
                last_classify = now
            self._stop.wait(self.sample_interval_s)



class VideoMAEViolenceClassifier:
    """VideoMAE classifier supporting Normal, Violence and Weaponized."""

    def __init__(self, model_id: str, device: str | None = None,
                 clip_length: int = 16):
        try:
            import torch
            from transformers import AutoModelForVideoClassification, AutoProcessor
        except ImportError as exc:
            raise RuntimeError(
                "VideoMAE dependencies are missing. Install with: "
                "pip install -r requirements-violence.txt"
            ) from exc

        self.torch = torch
        self.device = (
            "cuda" if torch.cuda.is_available() else "cpu"
        ) if device in (None, "", "auto") else device

        local_only = (
            os.getenv("NF_ACTION_LOCAL_FILES_ONLY", "false")
            .strip().lower() in {"1", "true", "yes", "on"}
        )

        self.processor = AutoProcessor.from_pretrained(
            model_id, local_files_only=local_only
        )
        self.model = AutoModelForVideoClassification.from_pretrained(
            model_id, local_files_only=local_only
        )

        self.model.to(self.device)
        self.model.eval()

        self.clip_length = int(clip_length)
        if self.clip_length < 2:
            raise ValueError("clip_length must be at least 2")

        self.model_path = model_id

        id2label = getattr(self.model.config, "id2label", {}) or {}
        self.labels = {
            int(k): str(v) for k, v in id2label.items()
        }

    def predict(self, frames) -> ActionEvent:
        if len(frames) < 2:
            raise ValueError(
                "at least two frames are required for video classification"
            )

        picks = np.linspace(
            0, len(frames) - 1, self.clip_length
        ).round().astype(int)

        rgb_frames = [
            cv2.cvtColor(np.asarray(frames[i]), cv2.COLOR_BGR2RGB)
            for i in picks
        ]

        inputs = self.processor(
            rgb_frames, return_tensors="pt"
        )
        inputs = {
            k: v.to(self.device) for k, v in inputs.items()
        }

        with self.torch.inference_mode():
            logits = self.model(**inputs).logits
            probs = self.torch.softmax(
                logits, dim=-1
            )[0].detach().cpu().numpy()

        idx = int(np.argmax(probs))
        raw_label = self.labels.get(idx, str(idx))

        normalized = (
            raw_label.strip().lower()
            .replace("_", "-")
            .replace(" ", "-")
        )

        # Preserve the three SCVD class labels.
        if normalized in {"normal", "non-violent", "nonviolent"}:
            label = "Normal"

        elif normalized in {
            "violence", "violent", "fight", "assault"
        }:
            label = "Violence"

        elif normalized in {
            "weaponized", "weaponised", "weapon"
        }:
            label = "Weaponized"

        else:
            # Preserve compatibility with older binary checkpoints.
            label = raw_label

        return ActionEvent(
            label=label,
            score=float(probs[idx]),
            timestamp=time.time(),
            source=self.model_path,
        )
def monitor_from_env(frame_provider, env=None):
    """Build an action-recognition monitor from environment settings."""
    env = os.environ if env is None else env

    model_id = env.get("NF_ACTION_MODEL_ID", "").strip()
    model_path = env.get("NF_ACTION_MODEL_PATH", "").strip()

    if not model_id and not model_path:
        return None

    clip_length = int(env.get("NF_ACTION_CLIP_LENGTH", "16"))
    sample_interval = float(env.get("NF_ACTION_SAMPLE_INTERVAL_S", "0.25"))
    classify_interval = float(env.get("NF_ACTION_CLASSIFY_INTERVAL_S", "2.0"))
    min_score = float(env.get("NF_ACTION_MIN_SCORE", "0.65"))

    if model_id:
        classifier = VideoMAEViolenceClassifier(
            model_id=model_id,
            device=env.get("NF_ACTION_DEVICE", "auto"),
            clip_length=clip_length,
        )
    else:
        labels = [
            label.strip()
            for label in env.get("NF_ACTION_LABELS", "normal,fight").split(",")
            if label.strip()
        ]
        image_size = int(env.get("NF_ACTION_IMAGE_SIZE", "224"))

        classifier = ONNXActionClassifier(
            model_path=model_path,
            labels=labels,
            clip_length=clip_length,
            image_size=image_size,
        )

    return ActionRecognitionMonitor(
        frame_provider=frame_provider,
        classifier=classifier,
        sample_interval_s=sample_interval,
        classify_interval_s=classify_interval,
        min_score=min_score,
    )