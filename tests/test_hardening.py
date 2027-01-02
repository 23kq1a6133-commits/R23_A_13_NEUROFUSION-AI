import pytest

from neurofusion import auth
from neurofusion.agents import NeuroFusionSupervisor, evidence_from_fusion
from neurofusion.backend.context import Context
from neurofusion.fusion import FusionConfig, FusionRunner
from tests.test_fusion import T, audio, crowd, src, vision


@pytest.fixture(autouse=True)
def tmp_db(tmp_path, monkeypatch):
    monkeypatch.setattr(auth, "AUTH_DB", tmp_path / "accounts.db")


def test_lockout_after_repeated_failures():
    auth.register("lock@example.com", "a-very-long-password")
    for _ in range(auth.MAX_FAILURES):
        assert auth.authenticate("lock@example.com", "wrong-password") is None
    with pytest.raises(auth.LockedOut):
        auth.authenticate("lock@example.com", "a-very-long-password")


def test_success_clears_failures_and_unknown_email_fails():
    auth.register("ok@example.com", "a-very-long-password")
    assert auth.authenticate("ok@example.com", "bad-password-x") is None
    assert auth.authenticate("ok@example.com", "a-very-long-password")
    assert auth.authenticate("nobody@example.com", "whatever-123") is None


def test_api_thread_without_login_sees_no_live_session(monkeypatch):
    from neurofusion.backend import context as c
    ctx = Context()
    monkeypatch.setattr(c, "_session_key", lambda: "sess-1")
    ctx.open_store(":memory:")
    ctx.attach("m", "e", type("R", (), {"recorder": None})())
    monkeypatch.setattr(c, "_session_key", lambda: "default")  # uvicorn thread
    assert ctx.manager is None


def test_agents_review_from_real_fusion_output():
    runner = FusionRunner(FusionConfig(medium=0.1), lambda: src(vision(t=T), crowd(cong=True, t=T), audio(0.02, T), alive=False))
    out = runner.tick(now=T)
    ev = evidence_from_fusion(out)
    assert ev["vision"]["person_count"] == 8
    review = NeuroFusionSupervisor().run(ev)
    assert review["human_review_required"] and len(review["agents"]) == 6
    assert evidence_from_fusion(None)["fusion"]["risk_level"] is None


def test_async_pose_worker_does_not_block_detection():
    import threading
    import time as _t
    from types import SimpleNamespace as NS

    from neurofusion.vision.engine import InferenceEngine
    gate, done = threading.Event(), threading.Event()

    class SlowBehaviour:
        cfg = NS(pose_interval=1, kp_conf=0.4)
        latest = None
        def reset(self): pass
        def process(self, frame, tracks, cam, ts, annotated=None, force=False):
            assert force and annotated is None
            gate.wait(2); done.set()

    class Det:
        holder = NS(config=NS(frame_interval=1))
        def reset(self): pass
        def detect(self, frame, **meta):
            from neurofusion.vision.detector import DetectionResult
            return DetectionResult((), 1.0, 8, 8, **meta)

    class Trk:
        def update(self, r): pass
        def draw(self, f): pass
        def reset(self): pass
        def snapshot(self): return {"tracks": [], "stats": {"total_unique_ids": 0}}

    import numpy as np
    pk = lambda n: NS(frame=np.zeros((8, 8, 3), np.uint8), timestamp=_t.time(), camera_id="c", sequence=n)
    eng = InferenceEngine(Det(), lambda: None)
    eng.tracker, eng.behaviour, eng.behaviour_async = Trk(), SlowBehaviour(), True
    for n in range(1, 4):
        eng._get_frame = lambda n=n: pk(n)
        t0 = _t.perf_counter()
        assert eng.process_once()
        assert _t.perf_counter() - t0 < 1.0  # pose worker is blocked on `gate`, detection is not
    gate.set(); assert done.wait(2)
    eng.stop()


def test_mjpeg_stream_yields_jpeg_chunks_and_token_lookup():
    import time as _t
    from types import SimpleNamespace as NS

    import numpy as np

    from neurofusion.backend import stream
    pkt = NS(frame=np.zeros((20, 30, 3), np.uint8), timestamp=_t.time(), sequence=1, camera_id="c")
    mgr = NS(get_latest_frame=lambda: pkt)
    token = stream.register(mgr, None)
    assert stream.lookup(token) and stream.lookup("nope") is None
    chunk = next(stream.mjpeg(stream.lookup(token)))
    assert chunk.startswith(b"--frame") and b"image/jpeg" in chunk and b"\xff\xd8" in chunk


def test_stream_route_rejects_unknown_token():
    from fastapi.testclient import TestClient

    from neurofusion.backend.app import create_app
    assert TestClient(create_app()).get("/stream/bogus.mjpg").status_code == 404


def test_stream_uses_raw_camera_frames_with_ai_overlay():
    import time as _t
    from types import SimpleNamespace as NS

    import numpy as np

    from neurofusion.backend import stream
    from neurofusion.vision.detector import Detection, DetectionResult
    raw = np.zeros((60, 80, 3), np.uint8)
    pkt = NS(frame=raw, timestamp=_t.time(), sequence=7, camera_id="c")
    res = DetectionResult((Detection(0, "person", 0.9, 5, 5, 40, 50),), 1.0, 80, 60, "c", 7, _t.time())
    eng = NS(is_running=True, latest=lambda: (raw, res), tracker=None, analytics=None, behaviour=None)
    img, key = stream._pick_frame(NS(get_latest_frame=lambda: pkt), eng)
    assert key == (7, "c") and img.any() and not raw.any()  # boxes drawn on a copy, raw untouched
    img2, _ = stream._pick_frame(NS(get_latest_frame=lambda: pkt), None)
    assert not img2.any()
