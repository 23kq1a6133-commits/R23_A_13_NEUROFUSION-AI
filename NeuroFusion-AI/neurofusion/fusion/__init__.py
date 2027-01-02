"""Module 6 - adaptive multimodal fusion, explainability, evidence storage and alerts."""
from .config import FusionConfig
from .engine import AlertManager, FusionEngine
from .runner import FusionRunner
from .scene_classifier import CLASSES as SCENE_CLASSES
from .scene_classifier import FEATURES as SCENE_FEATURES
from .scene_classifier import SceneClassifier, features_from_output
from .store import EvidenceStore

__all__ = ["AlertManager", "EvidenceStore", "FusionConfig", "FusionEngine", "FusionRunner", "SCENE_CLASSES",
           "SCENE_FEATURES", "SceneClassifier", "features_from_output"]
