import unittest
from types import SimpleNamespace as NS

import numpy as np

from neurofusion.behaviour import BehaviourConfig, BehaviourEngine, Pose, PoseEstimator, overlay
from neurofusion.behaviour.geometry import associate, observe
from neurofusion.vision import ModelHolder

CAM = "cam"
BBOX = (60, 90, 140, 280)


def col(v):
    return NS(tolist=lambda: v)


def kps(S, H, K, A, conf=0.9):
    a = np.zeros((17, 3))
    for idx, p, dx in ((5, S, -10), (6, S, 10), (11, H, -8), (12, H, 8), (13, K, -8), (14, K, 8), (15, A, -8), (16, A, 8)):
        if p is not None:
            a[idx] = (p[0] + dx, p[1], conf)
    return a


STAND = lambda: kps((100, 100), (100, 160), (100, 215), (100, 270))
SIT = lambda: kps((100, 100), (100, 160), (140, 160), (140, 215))
BEND = lambda: kps((130, 120), (100, 160), (100, 215), (100, 270))
CROUCH = lambda: kps((100, 150), (100, 200), (100, 235), (100, 255))
LYING = lambda: kps((60, 240), (120, 240), (170, 240), (230, 240))


def run(engine, frames, track=1, bbox=BBOX):
    for t, k in frames:
        engine.update([Pose(bbox, k)], [{"track_id": track, "status": "active", "bbox": bbox, "last_seen": t}], CAM, t)


def seq(*parts):
    out, t = [], 0.0
    for fn, n in parts:
        for _ in range(n):
            out.append((round(t, 2), fn()))
            t += 0.2
    return out


class BehaviourTests(unittest.TestCase):
    cfg = BehaviourConfig()

    def test_config(self):
        self.assertEqual(BehaviourConfig.from_env({"NF_BHV_POSE_INTERVAL": "5"}).pose_interval, 5)
        for bad in ({"device": "cuda"}, {"kp_conf": 1.5}, {"image_size": 100}):
            with self.assertRaises(ValueError):
                BehaviourConfig(**bad)

    def test_model_init_and_failure(self):
        calls = []
        h = ModelHolder(self.cfg, lambda p: calls.append(p) or object())
        h.load(), h.load()
        self.assertEqual(calls, ["yolo26n-pose.pt"])
        def boom(p): raise OSError("offline")
        with self.assertRaises(RuntimeError):
            ModelHolder(self.cfg, boom).load()

    def test_keypoint_extraction_and_missing(self):
        pts = np.zeros((17, 2)).tolist()
        model = NS(predict=lambda f, **k: [NS(boxes=NS(xyxy=col([[1, 2, 30, 90]])),
                                              keypoints=NS(xy=col([pts]), conf=col([[0.8] * 17])))])
        h = ModelHolder(self.cfg, lambda p: model)
        h.load()
        poses = PoseEstimator(h).estimate(np.zeros((100, 100, 3), np.uint8))
        self.assertEqual((len(poses), poses[0].keypoints.shape, poses[0].keypoints[0, 2]), (1, (17, 3), 0.8))
        empty = NS(predict=lambda f, **k: [NS(boxes=None, keypoints=None)])
        h2 = ModelHolder(self.cfg, lambda p: empty)
        h2.load()
        self.assertEqual(PoseEstimator(h2).estimate(np.zeros((100, 100, 3), np.uint8)), [])
        with self.assertRaises(Exception):
            PoseEstimator(h).estimate(None)
        with self.assertRaises(RuntimeError):
            PoseEstimator(ModelHolder(self.cfg)).estimate(np.zeros((100, 100, 3), np.uint8))

    def test_confidence_validation(self):
        low = STAND()
        low[:, 2] = 0.1
        self.assertEqual(observe(low, 0.4, self.cfg)["posture"], "unknown")
        nolegs = kps((100, 100), (100, 160), None, None)
        self.assertEqual(observe(nolegs, 0.4, self.cfg)["valid"], 4)

    def test_postures(self):
        got = {n: observe(f(), 0.4, self.cfg)["posture"] for n, f in
               [("standing", STAND), ("sitting", SIT), ("bending", BEND), ("crouching", CROUCH), ("lying", LYING)]}
        self.assertEqual(got, {n: n for n in got})

    def test_association_and_overlay(self):
        poses = [Pose((0, 0, 50, 100), STAND()), Pose((200, 0, 260, 100), STAND())]
        tracks = [{"bbox": (205, 0, 262, 100)}, {"bbox": (2, 0, 52, 100)}, {"bbox": (500, 500, 540, 590)}]
        self.assertEqual({k: poses.index(v) for k, v in associate(poses, tracks).items()}, {0: 1, 1: 0})
        e = BehaviourEngine()
        run(e, seq((STAND, 3)))
        img = np.zeros((300, 300, 3), np.uint8)
        overlay.draw(img, e.latest, 0.4)
        self.assertTrue(img.any())

    def test_temporal_smoothing_needs_votes(self):
        e = BehaviourEngine()
        run(e, seq((STAND, 2)))
        self.assertEqual(e.latest.tracks[0]["posture"], "unknown")  # not enough frames yet
        run(e, [(0.4, STAND())])
        self.assertEqual(e.latest.tracks[0]["posture"], "standing")
        run(e, [(0.6, LYING())])  # one odd frame does not flip the stable posture
        self.assertEqual(e.latest.tracks[0]["posture"], "standing")

    def test_possible_fall(self):
        e = BehaviourEngine()
        run(e, seq((STAND, 6), (LYING, 18)))
        cats = [x["category"] for x in e.events]
        self.assertIn("POSSIBLE_FALL", cats)
        self.assertIn("SUDDEN_POSTURE_CHANGE", cats)
        fall = next(x for x in e.events if x["category"] == "POSSIBLE_FALL")
        self.assertEqual((fall["track_id"], fall["camera_id"], fall["posture"]), (1, CAM, "lying"))
        self.assertTrue(any("not a confirmed fall" in s for s in fall["evidence"]))

    def test_false_positives(self):
        for frames in (seq((STAND, 6), (SIT, 20)), seq((STAND, 6), (BEND, 20)), seq((STAND, 6), (CROUCH, 20))):
            e = BehaviourEngine()
            run(e, frames)
            self.assertNotIn("POSSIBLE_FALL", [x["category"] for x in e.events])
        e = BehaviourEngine(BehaviourConfig(persistent_low_seconds=3))  # lying from the start
        run(e, seq((LYING, 30)))
        cats = [x["category"] for x in e.events]
        self.assertNotIn("POSSIBLE_FALL", cats)
        self.assertIn("PERSISTENT_LOW_POSTURE", cats)

    def test_fall_event_ends_when_person_gets_up(self):
        e = BehaviourEngine()
        run(e, seq((STAND, 6), (LYING, 18), (STAND, 6)))
        self.assertEqual(next(x for x in e.events if x["category"] == "POSSIBLE_FALL")["status"], "ended")

    def test_unknown_behaviour_insufficient_evidence(self):
        e = BehaviourEngine(BehaviourConfig(unknown_seconds=1))
        weak = lambda: np.zeros((17, 3))
        run(e, seq((weak, 12)))
        ev = [x for x in e.events if x["category"] == "UNKNOWN_BEHAVIOUR"]
        self.assertEqual(ev[0]["status"], "insufficient_evidence")

    def test_unusual_motion_spike(self):
        e = BehaviourEngine()
        run(e, seq((STAND, 8)))
        flail = []
        for i in range(6):
            k = STAND()
            k[:, 0] += 120 * (i % 2)  # whole body jumping sideways
            flail.append((1.6 + i * 0.2, k))
        run(e, flail)
        self.assertIn("UNUSUAL_MOVEMENT", [x["category"] for x in e.events])

    def test_history_cleanup_and_isolation(self):
        e = BehaviourEngine()
        run(e, seq((STAND, 4)))
        self.assertEqual(len(e._people), 1)
        e.update([], [], CAM, 50.0, )
        self.assertEqual(len(e._people), 0)  # stale record removed
        run(e, seq((STAND, 3)), track=1)
        e.update([Pose(BBOX, STAND())], [{"track_id": 1, "status": "active", "bbox": BBOX, "last_seen": 1.0}], "other", 1.0)
        self.assertEqual(len(e._people), 2)
        e.reset()
        self.assertEqual((len(e._people), len(e.events)), (0, 0))

    def test_max_history_bounded(self):
        e = BehaviourEngine(BehaviourConfig(max_history=10))
        run(e, seq((STAND, 60)))
        self.assertEqual(len(e._people[(CAM, 1)].hist), 10)


if __name__ == "__main__":
    unittest.main()
