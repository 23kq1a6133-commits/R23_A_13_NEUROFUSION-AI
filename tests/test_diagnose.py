import numpy as np

from tests.test_detection import FRAME, FakeModel
from tests.test_interaction import _fight, _pair, _people
from tools.diagnose import FAIL, check_environment, explain_video, sensitivity


class StrictModel(FakeModel):
    """Finds the second person only when the confidence threshold is low (like a far-away person)."""

    def predict(self, frame, **kw):
        conf = kw.get("conf", 0.4)
        self.rows = [r for r in ALL if r[1] >= conf]
        return super().predict(frame, **kw)


ALL = [([10, 20, 50, 90], 0.9, 0), ([120, 20, 170, 90], 0.3, 0)]


def test_sensitivity_shows_when_default_settings_are_too_strict():
    rows = sensitivity(StrictModel(), FRAME)
    by = {(r["confidence"], r["image_size"]): r["persons"] for r in rows}
    assert by[(0.40, 416)] == 1 and by[(0.25, 640)] == 2


def test_environment_check_flags_missing_weights(tmp_path):
    rows = check_environment(root=tmp_path)
    assert any(status == FAIL and name == "yolo26n.pt" for status, name, _ in rows)


def test_explain_video_reports_reasons_and_events():
    fight = ((i / 8, _fight(i)) for i in range(48))
    lines, events = explain_video(fight, lambda f, t: _pair(), every_s=1.0)
    assert events and len(lines) >= 4
    still = ((i / 8, _people()) for i in range(24))
    lines2, events2 = explain_video(still, lambda f, t: _pair(), every_s=1.0)
    assert not events2 and any("below" in text for _, text in lines2)
    far = ((i / 8, np.zeros((480, 640, 3), np.uint8)) for i in range(16))
    lines3, _ = explain_video(far, lambda f, t: _pair()[:1], every_s=1.0)
    assert any("2+ tracked people" in text for _, text in lines3)
