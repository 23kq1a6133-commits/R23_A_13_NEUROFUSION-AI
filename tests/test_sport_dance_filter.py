import numpy as np

from neurofusion.behaviour import InteractionConfig, InteractionDetector
from neurofusion.behaviour.interaction import is_rhythmic
from tests.test_interaction import _events, _fight, _pair, _people, _tex


def _dance(i, big=76, small=44, per=3):
    """Two people moving hard in a steady 0.75 s cycle at 8 fps (big/small movement alternating)."""
    f = _people()
    s = big if (i // per) % 2 == 0 else small
    for x in (205, 270):
        y = 150 + (i * 37) % 90
        f[y:y + s, x:x + s] = _tex(s, s, 10)
    return f


def _run(cfg, frames):
    det, ev = InteractionDetector(cfg), []
    for i, fr in enumerate(frames):
        ev += det.update(fr, _pair(), "c", i / 8)
    return ev, det


def test_rhythmic_pair_motion_is_ignored_when_the_filter_is_on():
    frames = [_dance(i) for i in range(56)]
    off, _ = _run(InteractionConfig(reject_rhythmic=False), frames)
    on, det = _run(InteractionConfig(), frames)
    assert off, "without the filter this looks like an altercation"
    assert not on and det.suppressed["rhythmic_motion"] > 0
    assert "rhythm" in det.explain().lower()


def test_steady_struggle_is_still_flagged_with_the_filter_on():
    ev, _ = _events([_fight(i) for i in range(48)], lambda i: _pair())
    assert len(ev) == 1


def test_is_rhythmic_separates_cycles_from_noise_bursts_and_flat_motion():
    t, cfg = np.arange(0, 4, 0.125), InteractionConfig()
    rng = np.random.default_rng(3)
    assert is_rhythmic(t, 0.3 + 0.2 * np.sin(2 * np.pi * t / 0.8), cfg)
    assert not is_rhythmic(t, 0.3 + 0.2 * rng.standard_normal(len(t)), cfg)
    assert not is_rhythmic(t, np.full(len(t), 0.3), cfg)
    assert not is_rhythmic(t, np.where((t > 1) & (t < 1.5), 0.5, 0.02), cfg)
    assert not is_rhythmic(t[:6], np.sin(t[:6]), cfg)  # too little history to judge


def test_filter_settings_come_from_env():
    cfg = InteractionConfig.from_env({"NF_INT_REJECT_RHYTHMIC": "false", "NF_INT_RHYTHM_CORR": "0.7"})
    assert cfg.reject_rhythmic is False and cfg.rhythm_corr == 0.7
