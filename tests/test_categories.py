from types import SimpleNamespace as N

from neurofusion.fusion.categories import CROWD, NORMAL, NOT_ASSESSED, SUSPICIOUS, VIOLENCE, categorise
from neurofusion.fusion.config import FusionConfig
from neurofusion.fusion.engine import FusionEngine


def test_category_rules():
    assert categorise(False, True, True, True) == NOT_ASSESSED
    assert categorise(True, True, True, True) == VIOLENCE
    assert categorise(True, False, True, False) == SUSPICIOUS
    assert categorise(True, False, False, True) == CROWD
    assert categorise(True, False, False, False) == NORMAL


def test_large_still_crowd_is_normal():
    v = N(camera_id="c", timestamp=100.0, person_count=15, sequence=1, detections=[N(confidence=0.8)] * 15)
    c = N(camera_id="c", timestamp=100.0, active_count=15, regions=[{"density": 1.0}], overcrowded=True,
          congestion=True, congested_regions=["full"], unusual_movement=False)
    out = FusionEngine(FusionConfig()).analyze({"vision": v, "crowd": c, "behaviour_alive": True}, 100.0)
    assert (out["category"], out["risk_level"]) == (NORMAL, "LOW")


def test_model_violence_is_high_risk():
    v = N(camera_id="c", timestamp=100.0, person_count=2, sequence=1, detections=[N(confidence=0.8)] * 2)
    event = N(label="violent", score=0.9, timestamp=100.0)
    out = FusionEngine(FusionConfig(w_action=0.15)).analyze({"vision": v, "action_event": event}, 100.0)
    assert (out["category"], out["risk_level"]) == (VIOLENCE, "HIGH")
