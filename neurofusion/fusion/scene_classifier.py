"""Learned four-class scene label on top of the fusion output: normal / crowd / altercation / loud_only.

The label is *additional* evidence for the operator. It never changes the rule-based risk level, the
alerts or the audit trail - those stay deterministic and explainable.

Train it with ``python -m tools.train_four_class`` on your own labelled rows. No trained weights are
bundled with this project, so ``FusionConfig.scene_model_path`` is empty by default.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

CLASSES = ("normal", "crowd", "altercation", "loud_only")
FEATURES = ("vision_score", "crowd_score", "behaviour_score", "audio_score", "altercation_flag", "risk_sound_flag")


def features_from_output(out: dict[str, Any]) -> list[float]:
    """Numeric feature vector (same order as ``FEATURES``) from one ``FusionEngine.analyze`` output."""
    mods = out.get("modalities") or {}

    def score(name: str) -> float:
        m = mods.get(name) or {}
        return float(m.get("score") or 0.0) if m.get("available") else 0.0

    factors = " ".join((out.get("explanation") or {}).get("contributing_factors") or []).lower()
    audio_ev = str((mods.get("audio") or {}).get("evidence") or "").lower()
    return [score("vision"), score("crowd"), score("behaviour"), score("audio"),
            1.0 if "physical altercation" in factors else 0.0,
            1.0 if ("classified as shout" in audio_ev or "classified as impact" in audio_ev) else 0.0]


class SceneClassifier:
    """Thin wrapper around a saved scikit-learn estimator plus its metadata."""

    def __init__(self, estimator, classes, features, metadata: dict[str, Any] | None = None):
        self.estimator, self.classes, self.features = estimator, list(classes), tuple(features)
        self.metadata = metadata or {}
        if self.features != FEATURES:
            raise ValueError("model was trained with a different feature set; retrain with tools/train_four_class.py")

    @classmethod
    def load(cls, path: str | Path) -> "SceneClassifier":
        import joblib  # optional dependency (requirements-upgrade.txt)
        blob = joblib.load(path)
        return cls(blob["estimator"], blob["classes"], blob["features"], blob.get("metadata"))

    def save(self, path: str | Path) -> None:
        import joblib
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"estimator": self.estimator, "classes": self.classes, "features": list(self.features),
                     "metadata": self.metadata}, path)

    def predict(self, out: dict[str, Any]) -> dict[str, Any]:
        x = [features_from_output(out)]
        probs = self.estimator.predict_proba(x)[0]
        pairs = sorted(zip(self.estimator.classes_, (float(p) for p in probs)), key=lambda kv: -kv[1])
        return {"label": str(pairs[0][0]), "confidence": round(pairs[0][1], 3),
                "probabilities": {str(k): round(v, 3) for k, v in pairs},
                "synthetic_training_data": bool(self.metadata.get("synthetic", False))}


def load_scene_model(path: str):
    """Load the configured model, or return None (with a log line) so fusion keeps working without it."""
    if not path:
        return None
    try:
        return SceneClassifier.load(path)
    except Exception as exc:  # noqa: BLE001 - a missing/old model file must never stop monitoring
        logger.warning("Scene model %r could not be loaded (%s); continuing without it.", path, exc)
        return None


def dump_metrics(path: str | Path, metrics: dict[str, Any]) -> None:
    Path(path).write_text(json.dumps(metrics, indent=2), encoding="utf-8")
