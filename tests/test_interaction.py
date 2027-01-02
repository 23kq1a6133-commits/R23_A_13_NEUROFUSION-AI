import numpy as np

from neurofusion.behaviour import InteractionConfig, InteractionDetector
from neurofusion.fusion import FusionConfig, FusionEngine
from tests.test_fusion import T, audio, crowd, src, vision


def trk(i, x):
    return {"track_id": i, "status": "active", "bbox": (x, 40, x + 60, 200)}


def run(det, close, moving, n=12):
    rng, events = np.random.default_rng(1), []
    for k in range(n):
        f = np.zeros((240, 320, 3), np.uint8)
        if moving:
            f[40:200, 80:200] = rng.integers(0, 255, (160, 120, 3), dtype=np.uint8)  # churning pixels
        a, b = trk(1, 100), trk(2, 130 if close else 290)
        events += det.update(f, [a, b], "c", T + k * 0.2)
    return events


def test_close_contact_with_fast_motion_is_flagged():
    ev = run(InteractionDetector(), close=True, moving=True)
    assert ev and ev[0]["category"] == "POSSIBLE_PHYSICAL_ALTERCATION" and "not a confirmed fight" in ev[0]["evidence"][-1]


def test_far_apart_or_still_people_are_not_flagged():
    assert not run(InteractionDetector(), close=False, moving=True)
    assert not run(InteractionDetector(), close=True, moving=False)


def test_two_people_altercation_reaches_high_risk_despite_quiet_crowd_and_vision():
    ev = {"event_id": "x", "timestamp": T, "camera_id": "CAM_01", "track_id": "1+2", "category": "POSSIBLE_PHYSICAL_ALTERCATION",
          "confidence": 0.8, "evidence": [], "status": "active"}
    s = src(vision(t=T), crowd(t=T), audio(0.0, T), alive=True, ev=[ev]) if "ev" in src.__code__.co_varnames else None
    if s is None:
        s = src(vision(t=T), crowd(t=T), audio(0.0, T), alive=True)
        s["behaviour_events"] = [ev]
    out = FusionEngine(FusionConfig()).analyze(s, T)
    assert out["risk_level"] in ("HIGH", "CRITICAL")
    assert any("altercation" in x for x in out["explanation"]["contributing_factors"])


# ---------------------------------------------------------------- v5.2 false-alarm filters
_RNG = np.random.default_rng(7)


def _tex(h, w, b=16):
    return np.kron(_RNG.integers(0, 255, (h // b + 1, w // b + 1, 1), dtype=np.uint8), np.ones((b, b, 3), np.uint8))[:h, :w]


_BG, _P1, _P2 = _tex(480, 640), _tex(300, 100, 10), _tex(300, 100, 10)


def _pair(x1=200, x2=260):
    return [{"track_id": 1, "status": "active", "bbox": (x1, 100, x1 + 100, 400)},
            {"track_id": 2, "status": "active", "bbox": (x2, 100, x2 + 100, 400)}]


def _people(x1=200, x2=260):
    f = _BG.copy()
    f[100:400, x1:x1 + 100], f[100:400, x2:x2 + 100] = _P1, _P2
    return f


def _fight(i):
    f = _people()
    for x in (205, 270):
        y = 150 + (i * 37) % 120
        f[y:y + 60, x:x + 60] = _tex(60, 60, 10)
    return f


def _events(frames, tracks, fps=8):
    det, ev = InteractionDetector(), []
    for i, fr in enumerate(frames):
        ev += det.update(fr, tracks(i), "c", i / fps)
    return ev, det


def test_real_struggle_is_still_flagged_with_textured_scene():
    ev, _ = _events([_fight(i) for i in range(48)], lambda i: _pair())
    assert len(ev) == 1 and ev[0]["measurements"]["motion_ratio"] > 0.1


def test_lighting_flicker_is_not_flagged():
    frames = [np.clip(_people().astype(int) + (35 if i % 2 else -35), 0, 255).astype(np.uint8) for i in range(48)]
    assert not _events(frames, lambda i: _pair())[0]


def test_camera_shake_is_not_flagged_but_fight_during_shake_is():
    shaky = [np.roll(_people(), ((i % 2) * 8, (i % 3) * 3), axis=(1, 0)) for i in range(48)]
    assert not _events(shaky, lambda i: _pair())[0]
    assert _events([np.roll(_fight(i), (i % 2) * 6, axis=1) for i in range(48)], lambda i: _pair())[0]


def test_two_people_walking_together_are_not_flagged():
    xs = [(40 + 12 * i, 100 + 12 * i) for i in range(34)]
    ev, det = _events([_people(*x) for x in xs], lambda i: _pair(*xs[i]))
    assert not ev and det.suppressed["walking_together"] > 0


def test_bystander_approaching_a_still_person_is_not_flagged():
    bx = lambda i: max(540 - 12 * i, 300)  # noqa: E731

    def frame(i):
        f = _BG.copy()
        f[100:400, 200:300], f[100:400, bx(i):bx(i) + 100] = _P1, _P2
        return f
    assert not _events([frame(i) for i in range(60)], lambda i: _pair(200, bx(i)))[0]


def test_busy_background_makes_the_scene_unreliable_instead_of_alerting():
    def frame(i):
        f = _people()
        f[0:90], f[390:480] = (_tex(90, 640, 8), _tex(90, 640, 8)) if i % 2 else (_BG[0:90], _BG[390:480])
        return f
    ev, det = _events([frame(i) for i in range(48)], lambda i: _pair())
    assert not ev and det.suppressed["unreliable_scene"] > 0


def test_filters_can_be_switched_off_via_env():
    cfg = InteractionConfig.from_env({"NF_INT_COMPENSATE_SHAKE": "false", "NF_INT_WALK_SPEED": "0.4"})
    assert cfg.compensate_shake is False and cfg.walk_speed == 0.4


# ---------------------------------------------------------------- close-ups and explanations
def _closeup(amp):
    """Two people filling ~90% of the frame (laptop-webcam demo) swaying hard together."""
    a, b = _tex(470, 300, 12), _tex(470, 300, 12)

    def frame(i):
        s = amp if i % 2 else -amp
        f = _BG.copy()
        f[5:475, 10 + s:310 + s], f[5:475, 320 + s:620 + s] = a, b
        return f
    return frame, lambda i: [{"track_id": 1, "status": "active", "bbox": (5, 5, 315, 475)},
                             {"track_id": 2, "status": "active", "bbox": (315, 5, 625, 475)}]


def test_closeup_people_motion_is_not_mistaken_for_camera_shake():
    for amp in (4, 8):  # regression: v5.2.0 cancelled this motion as "camera shake" and missed the event
        frame, tracks = _closeup(amp)
        ev, det = _events([frame(i) for i in range(48)], tracks)
        assert ev, f"close-up motion of {amp}px was missed"
        assert det.bg_coverage < 0.30  # little background visible: no camera-motion estimate was attempted


def test_explain_says_why_the_detector_is_quiet():
    det = InteractionDetector()
    assert "Waiting" in det.explain()
    det.update(_people(), [_pair()[0]], "c", 0.0)
    det.update(_people(), [_pair()[0]], "c", 0.125)
    assert "2+ tracked people" in det.explain()
    det.update(_people(300, 520), [_pair()[0], {"track_id": 2, "status": "active", "bbox": (520, 100, 620, 400)}], "c", 0.25)
    assert "No two people in close contact" in det.explain()
    det2 = InteractionDetector()
    for i in range(3):
        det2.update(_people(), _pair(), "c", i / 8)
    assert "below" in det2.explain()  # close contact but no motion
    for i in range(6):
        det2.update(_fight(i), _pair(), "c", 0.5 + i / 8)
    assert "building evidence" in det2.explain() or det2.events
