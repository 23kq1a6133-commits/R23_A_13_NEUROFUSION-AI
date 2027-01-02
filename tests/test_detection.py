import threading
import time
import unittest
from types import SimpleNamespace as NS

import numpy as np

from neurofusion.vision import DetectionConfig, InferenceEngine, ModelHolder, PersonDetector, draw

FRAME = np.zeros((100, 200, 3), np.uint8)


def column(values):
    return NS(tolist=lambda: values)


class FakeModel:
    def __init__(self, rows=()):
        self.rows = rows

    def track(self, frame, **kwargs):
        out = self.predict(frame)
        out[0].boxes.id = column([7] * len(self.rows))
        return out

    def predict(self, frame, **kwargs):
        return [NS(boxes=NS(xyxy=column([r[0] for r in self.rows]),
                            conf=column([r[1] for r in self.rows]),
                            cls=column([r[2] for r in self.rows])))]


def detector(rows=(), **cfg):
    holder = ModelHolder(DetectionConfig(**cfg), lambda path: FakeModel(rows))
    holder.load()
    return PersonDetector(holder)


def packet(seq=1, age=0.0):
    return NS(frame=FRAME, timestamp=time.time() - age, sequence=seq, camera_id="c")


class TrackingTests(unittest.TestCase):
    def test_ids_and_unique_count(self):
        engine = InferenceEngine(detector([([10, 20, 50, 90], 0.9, 0)]), lambda: packet())
        engine.process_once()
        self.assertEqual(engine.latest()[1].detections[0].track_id, 7)
        self.assertEqual(engine.unique_count, 1)

    def test_tracking_off(self):
        result = detector([([10, 20, 50, 90], 0.9, 0)], tracking=False).detect(FRAME)
        self.assertIsNone(result.detections[0].track_id)


class DetectionTests(unittest.TestCase):
    def test_config(self):
        self.assertEqual(DetectionConfig.from_env({}).image_size, 416)
        for bad in ({"confidence": 0}, {"image_size": 100}, {"device": "cuda"}, {"frame_interval": 0}):
            with self.assertRaises(ValueError):
                DetectionConfig(**bad)

    def test_loads_once(self):
        calls = []
        holder = ModelHolder(DetectionConfig(), lambda p: calls.append(p) or FakeModel())
        threads = [threading.Thread(target=holder.load) for _ in range(5)]
        [t.start() for t in threads]
        [t.join() for t in threads]
        self.assertEqual(len(calls), 1)

    def test_load_failure(self):
        def fail(path):
            raise OSError("offline")
        holder = ModelHolder(DetectionConfig(), fail)
        with self.assertRaises(RuntimeError):
            holder.load()
        self.assertIn("offline", holder.error)

    def test_filtering_boxes_scores_count(self):
        rows = [([10, 20, 50, 90], 0.9, 0), ([0, 0, 40, 40], 0.9, 2), ([1, 1, 9, 9], 0.2, 0)]
        result = detector(rows).detect(FRAME)
        d = result.detections[0]
        self.assertEqual((result.person_count, d.x1, d.y1, d.x2, d.y2, d.confidence),
                         (1, 10, 20, 50, 90, 0.9))
        self.assertTrue(draw(FRAME, result).any())
        self.assertFalse(FRAME.any())

    def test_empty_and_invalid(self):
        self.assertEqual(detector().detect(FRAME).person_count, 0)
        with self.assertRaises(Exception):
            detector().detect(None)

    def test_skips_duplicate_stale_and_interval(self):
        current = [packet(1)]
        engine = InferenceEngine(detector(frame_interval=3), lambda: current[0])
        self.assertTrue(engine.process_once())
        self.assertFalse(engine.process_once())
        current[0] = packet(3)
        self.assertFalse(engine.process_once())
        current[0] = packet(4)
        self.assertTrue(engine.process_once())
        current[0] = packet(9, age=10)
        self.assertFalse(engine.process_once())
        self.assertIsNone(engine.latest())

    def test_start_stop_single_worker(self):
        engine = InferenceEngine(detector(), lambda: packet())
        self.assertTrue(engine.start())
        self.assertFalse(engine.start())
        deadline = time.time() + 2
        while engine.latest() is None and time.time() < deadline:
            time.sleep(0.01)
        self.assertIsNotNone(engine.latest())
        engine.stop()
        self.assertFalse(engine.is_running)
        self.assertIsNone(engine.latest())


if __name__ == "__main__":
    unittest.main()


class BrokenTrackModel(FakeModel):
    """ByteTrack unavailable (e.g. the 'lap' package is missing): track() raises, predict() works."""

    def track(self, frame, **kwargs):
        raise ModuleNotFoundError("No module named 'lap'")


class SilentTrackModel(FakeModel):
    """track() works but returns no IDs."""

    def track(self, frame, **kwargs):
        return self.predict(frame)


def _det(model_cls, rows, **cfg):
    holder = ModelHolder(DetectionConfig(**cfg), lambda path: model_cls(rows))
    holder.load()
    return PersonDetector(holder)


class TrackerFallbackTests(unittest.TestCase):
    ROWS = [([10, 20, 50, 90], 0.9, 0), ([120, 20, 170, 90], 0.8, 0)]

    def test_people_are_still_detected_when_bytetrack_fails(self):
        det = _det(BrokenTrackModel, self.ROWS)
        first = det.detect(FRAME)
        self.assertEqual(first.person_count, 2)                         # detection did not die
        self.assertTrue(all(d.track_id is not None for d in first.detections))  # and people got IDs
        self.assertIn("ByteTrack failed", det.tracking_error)
        for _ in range(3):
            det.detect(FRAME)
        self.assertEqual(det.tracker_mode, "iou-fallback")              # switched off after repeated failures

    def test_fallback_ids_are_stable_across_frames_and_new_for_new_people(self):
        det = _det(SilentTrackModel, self.ROWS)
        a = [d.track_id for d in det.detect(FRAME).detections]
        det.holder.model.rows = [([12, 22, 52, 92], 0.9, 0), ([120, 20, 170, 90], 0.8, 0), ([60, 5, 99, 60], 0.7, 0)]
        b = [d.track_id for d in det.detect(FRAME).detections]
        self.assertEqual(a, b[:2])                                      # slightly moved boxes keep their IDs
        self.assertNotIn(b[2], a)                                       # a new person gets a new ID
        self.assertIn("no track IDs", det.tracking_error)

    def test_fallback_ids_never_collide_with_bytetrack_ids(self):
        from neurofusion.vision.detector import FALLBACK_ID_BASE
        det = _det(SilentTrackModel, self.ROWS)
        self.assertTrue(all(d.track_id >= FALLBACK_ID_BASE for d in det.detect(FRAME).detections))

    def test_working_bytetrack_is_left_alone_and_tracking_off_gives_no_ids(self):
        det = _det(FakeModel, self.ROWS)
        self.assertEqual({d.track_id for d in det.detect(FRAME).detections}, {7})
        self.assertIsNone(det.tracking_error)
        off = _det(SilentTrackModel, self.ROWS, tracking=False)
        self.assertTrue(all(d.track_id is None for d in off.detect(FRAME).detections))

    def test_tracking_engine_gets_tracks_from_fallback_ids(self):
        from neurofusion.tracking import TrackManager
        tm = TrackManager()
        tm.update(_det(BrokenTrackModel, self.ROWS).detect(FRAME, timestamp=time.time()))
        self.assertEqual(tm.snapshot()["stats"]["active_tracks"], 2)    # analytics / altercation check have tracks to work with
