import time
import unittest
from types import SimpleNamespace as NS

import numpy as np

from neurofusion.tracking import TrackingConfig, TrackManager
from neurofusion.tracking.movement import analyze
from neurofusion.vision import Detection, DetectionResult, InferenceEngine

T0 = 1000.0


def res(boxes, t):
    dets = tuple(Detection(0, "person", 0.9, *b[1:], b[0]) for b in boxes)
    return DetectionResult(dets, 5.0, 200, 100, timestamp=t)


def box(tid, x=10, y=10, w=20, h=40):
    return (tid, x, y, x + w, y + h)


class TrackingTests(unittest.TestCase):
    def test_config(self):
        self.assertEqual(TrackingConfig.from_env({}).trail_length, 30)
        with self.assertRaises(ValueError):
            TrackingConfig(trail_length=1)

    def test_id_consistency_and_first_seen(self):
        m = TrackManager()
        m.update(res([box(1)], T0), now=T0)
        m.update(res([box(1, x=20)], T0 + 1), now=T0 + 1)
        snap = m.snapshot()
        self.assertEqual(snap["stats"]["total_unique_ids"], 1)
        self.assertEqual(snap["tracks"][0]["first_seen"], T0)
        self.assertEqual(snap["tracks"][0]["duration"], 1)

    def test_filters_missing_ids_and_bad_boxes(self):
        m = TrackManager()
        bad = DetectionResult((Detection(0, "person", .9, 5, 5, 5, 9, 3), Detection(0, "person", .9, 1, 1, 9, 9, None)), 1, 50, 50, timestamp=T0)
        m.update(bad, now=T0)
        s = m.snapshot()["stats"]
        self.assertEqual((s["active_tracks"], s["total_unique_ids"], s["detections_in_frame"]), (0, 0, 2))

    def test_empty_new_lost_expire_reset(self):
        m = TrackManager(TrackingConfig(expire_seconds=2))
        m.update(res([], T0), now=T0)
        m.update(res([box(1)], T0 + 1), now=T0 + 1)
        self.assertEqual(m.snapshot()["stats"]["new_this_frame"], 1)
        m.update(res([], T0 + 2), now=T0 + 2)
        self.assertEqual(m.snapshot()["tracks"][0]["status"], "lost")
        m.update(res([box(1)], T0 + 2.5), now=T0 + 2.5)  # recovered, same ID
        s = m.snapshot()
        self.assertEqual((s["stats"]["active_tracks"], s["stats"]["new_tracks"]), (1, 1))
        m.update(res([], T0 + 6), now=T0 + 6)
        s = m.snapshot()["stats"]
        self.assertEqual((s["expired_tracks"], s["active_tracks"], s["total_unique_ids"]), (1, 0, 1))
        m.reset()
        self.assertEqual(m.snapshot()["stats"]["total_unique_ids"], 0)

    def test_trail_limit_and_stats_separation(self):
        m = TrackManager(TrackingConfig(trail_length=3))
        for i in range(6):
            m.update(res([box(1, x=i * 10), box(2)], T0 + i), now=T0 + i)
        snap = m.snapshot()
        self.assertEqual(len(snap["tracks"][0]["trail"]), 3)
        self.assertEqual(snap["stats"]["active_tracks"], 2)
        self.assertEqual(snap["stats"]["latency_ms"], 0)

    def test_movement(self):
        up = lambda pts: analyze([(x, y, i) for i, (x, y) in enumerate(pts)])
        self.assertEqual(up([(0, 0), (10, 0)])["direction"], "right")
        self.assertEqual(up([(10, 0), (0, 0)])["direction"], "left")
        self.assertEqual(up([(0, 10), (0, 0)])["direction"], "up")
        self.assertEqual(up([(0, 0), (0, 10)])["direction"], "down")
        self.assertEqual(up([(0, 0), (1, 1)])["direction"], "stationary")
        out = up([(0, 0), (3, 4)])
        self.assertEqual((out["net_px"], out["step_px"], out["speed_px_s"]), (5, 5, 5))
        self.assertEqual(analyze([(0, 0, 0)])["direction"], "unknown")

    def test_engine_tracking_error_does_not_crash(self):
        class Boom:
            def update(self, r): raise RuntimeError("x")
            def draw(self, i): return i
            def reset(self): pass
        det = NS(holder=NS(config=NS(frame_interval=1)), detect=lambda f, **k: res([box(1)], T0),
                 reset=lambda: None)
        pkt = NS(frame=np.zeros((100, 200, 3), np.uint8), timestamp=time.time(), sequence=1, camera_id="c")
        eng = InferenceEngine(det, lambda: pkt)
        eng.tracker = Boom()
        self.assertTrue(eng.process_once())
        self.assertIn("RuntimeError", eng.tracking_error)
        self.assertIsNotNone(eng.latest())


if __name__ == "__main__":
    unittest.main()
