"""Optional Hugging Face audio classifier adapter. No model weights are bundled."""

from dataclasses import dataclass
from typing import Any


@dataclass
class AudioPrediction:
    label: str
    score: float


class AudioEventClassifier:
    def __init__(self, model_id: str, device: int = -1):
        if not model_id or not model_id.strip():
            raise ValueError("model_id is required; no model is bundled")
        try:
            from transformers import pipeline
        except ImportError as exc:
            raise RuntimeError("Install optional packages from requirements-upgrade.txt") from exc
        self._pipeline = pipeline("audio-classification", model=model_id, device=device)
        self.model_id = model_id

    def classify(self, audio: Any, top_k: int = 5) -> list[AudioPrediction]:
        if top_k < 1:
            raise ValueError("top_k must be >= 1")
        return [AudioPrediction(str(p["label"]), float(p["score"])) for p in self._pipeline(audio, top_k=top_k)]
