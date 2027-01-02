"""Module 2 - vision processing (YOLO, person detection, ByteTrack)."""
from .config import DetectionConfig
from .detector import Detection, DetectionResult, ModelHolder, PersonDetector, draw
from .engine import InferenceEngine
