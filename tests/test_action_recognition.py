import numpy as np
import pytest

from neurofusion.behaviour.action_recognition import ActionEvent, preprocess_clip


def test_preprocess_clip_returns_expected_onnx_layout_and_rgb_range():
    frames = [np.zeros((32, 48, 3), dtype=np.uint8) for _ in range(20)]
    frames[0][:, :, 2] = 255  # red in BGR memory
    x = preprocess_clip(frames, clip_length=8, image_size=24)
    assert x.shape == (1, 3, 8, 24, 24)
    assert x.dtype == np.float32
    assert float(x.min()) >= 0 and float(x.max()) <= 1
    assert x[0, 0, 0].mean() > 0.99  # RGB red channel is first


def test_preprocess_rejects_empty_or_invalid_frames():
    with pytest.raises(ValueError):
        preprocess_clip([])
    with pytest.raises(ValueError):
        preprocess_clip([np.zeros((10, 10), dtype=np.uint8)])


def test_action_event_serializes():
    ev = ActionEvent("fight", 0.91, 123.0)
    assert ev.to_dict() == {"label": "fight", "score": 0.91, "timestamp": 123.0, "source": "onnx"}
