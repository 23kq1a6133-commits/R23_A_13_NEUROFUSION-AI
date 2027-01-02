import unittest

import numpy as np

from neurofusion.analytics import AnalyticsConfig, CrowdAnalyticsEngine, RegionManager, overlay

T, SIZE = 100.0, (300, 300)


def trk(i, x, y, speed=0.0, net=0.0, n=5, status="active", seen=T, dx=1):
    trail = [(x + dx * net * k / 4, y) for k in range(n)]
    return {"track_id": i, "status": status, "last_seen": seen, "bbox": (x - 10, y - 40, x + 10, y),
            "trail": trail, "speed_px_s": speed, "net_px": net}


def eng(**kw):
    return CrowdAnalyticsEngine(AnalyticsConfig(**{"stale_seconds": 50, **kw}))


class AnalyticsTests(unittest.TestCase):
    def test_config(self):
        self.assertEqual(AnalyticsConfig.from_env({"NF_CRD_GRID_ROWS": "2"}).grid_rows, 2)
        with self.assertRaises(ValueError):
            AnalyticsConfig(smoothing=0)

    def test_active_count_ignores_lost_stale_invalid(self):
        tracks = [trk(1, 50, 50), trk(2, 60, 60, status="lost"), trk(3, 70, 70, seen=T - 100),
                  {"track_id": 4}, trk(5, 80, 80)]
        tracks[-1]["bbox"] = (5, 5, 5, 9)
        out = eng().update(tracks, 5, "c", T, SIZE)
        self.assertEqual((out.active_count, out.total_observed_ids), (1, 5))

    def test_regions_and_boundaries(self):
        rm = RegionManager.grid(3, 3)
        self.assertEqual(rm.locate(0, 0, 300, 300), "R1C1")
        self.assertEqual(rm.locate(100, 100, 300, 300), "R2C2")
        self.assertEqual(rm.locate(300, 300, 300, 300), "R3C3")  # edge clamps in
        self.assertEqual(rm.locate(-5, 999, 300, 300), "R3C1")
        out = eng().update([trk(1, 20, 40), trk(2, 25, 45)], 2, "c", T, SIZE)
        counts = {r["name"]: r["count"] for r in out.regions}
        self.assertEqual((counts["R1C1"], counts["R2C2"], sum(counts.values())), (2, 0, 2))
        self.assertEqual(len(out.regions), 9)

    def test_density_and_empty(self):
        out = eng(region_capacity=4).update([trk(i, 20, 40) for i in range(2)], 2, "c", T, SIZE)
        self.assertEqual(out.regions[0]["density"], 0.5)
        empty = eng().update([], 0, "c", T, SIZE)
        self.assertEqual((empty.active_count, empty.dominant_direction, empty.avg_speed_px_s), (0, "none", 0.0))

    def test_flow_direction_speed_and_min_samples(self):
        moving = [trk(i, 20 + i * 30, 100, speed=50, net=40) for i in range(3)]
        out = eng().update(moving, 3, "c", T, SIZE)
        self.assertEqual((out.dominant_direction, round(out.avg_speed_px_s), round(out.consistency, 2)), ("right", 50, 1.0))
        short = [trk(i, 20 + i * 30, 100, speed=50, net=40, n=3) for i in range(3)]
        self.assertEqual(eng().update(short, 3, "c", T, SIZE).avg_speed_px_s, 0.0)
        left = [trk(i, 200, 100 + i * 5, speed=50, net=40, dx=-1) for i in range(3)]
        self.assertEqual(eng().update(left, 3, "c", T, SIZE).dominant_direction, "left")

    def test_congestion_needs_persistence(self):
        e = eng(congestion_seconds=3)
        group = [trk(i, 20 + i * 5, 40) for i in range(3)]
        flags = [e.update(group, 3, "c", T + s, SIZE).congestion for s in (0, 1, 2, 3)]
        self.assertEqual(flags, [False, False, False, True])
        self.assertEqual(e.events[-1]["type"], "congestion")
        self.assertIn("R1C1", e.events[-1]["evidence"])
        self.assertEqual(len(e.events), 1)  # no duplicate events while it persists

    def test_single_noisy_frame_no_congestion(self):
        e = eng(congestion_seconds=3)
        group = [trk(i, 20 + i * 5, 40) for i in range(3)]
        e.update(group, 3, "c", T, SIZE)
        e.update([], 0, "c", T + 1, SIZE)
        self.assertFalse(e.update(group, 3, "c", T + 4, SIZE).congestion)

    def test_fast_regions_not_congested(self):
        e = eng(congestion_seconds=1)
        group = [trk(i, 20 + i * 5, 40, speed=90, net=40) for i in range(3)]
        e.update(group, 3, "c", T, SIZE)
        self.assertFalse(e.update(group, 3, "c", T + 2, SIZE).congestion)

    def test_smoothing(self):
        e = eng(smoothing=0.5)
        e.update([trk(1, 20, 40), trk(2, 25, 45)], 2, "c", T, SIZE)
        out = e.update([], 0, "c", T + 1, SIZE)
        self.assertEqual(out.regions[0]["smoothed"], 1.0)

    def test_overcrowding_event(self):
        e = eng(overcrowd_total=4, overcrowd_seconds=1)
        crowd = [trk(i, 20 + i * 40, 100) for i in range(5)]
        e.update(crowd, 5, "c", T, SIZE)
        out = e.update(crowd, 5, "c", T + 1, SIZE)
        self.assertTrue(out.overcrowded)
        self.assertEqual(e.events[-1]["type"], "overcrowding")

    def test_sudden_movement(self):
        e = eng(unusual_seconds=0.5)
        calm = [trk(i, 20 + i * 30, 100, speed=5, net=6) for i in range(3)]
        for s in range(3):
            self.assertFalse(e.update(calm, 3, "c", T + s, SIZE).unusual_movement)
        fast = [trk(i, 20 + i * 30, 100, speed=150, net=120) for i in range(3)]
        self.assertFalse(e.update(fast, 3, "c", T + 3, SIZE).unusual_movement)  # needs persistence
        out = e.update(fast, 3, "c", T + 3.6, SIZE)
        self.assertTrue(out.unusual_movement)
        self.assertEqual(e.events[-1]["type"], "unusual_movement")

    def test_single_runner_is_not_crowd_event(self):
        e = eng(unusual_seconds=0)
        e.update([trk(1, 20, 100, speed=5, net=6)], 1, "c", T, SIZE)
        self.assertFalse(e.update([trk(1, 20, 100, speed=300, net=200)], 1, "c", T + 1, SIZE).unusual_movement)

    def test_camera_isolation(self):
        e = eng(congestion_seconds=1)
        group = [trk(i, 20 + i * 5, 40) for i in range(3)]
        e.update(group, 3, "A", T, SIZE)
        e.update(group, 3, "A", T + 2, SIZE)
        self.assertTrue(e.latest.congestion)
        other = e.update([], 0, "B", T + 2, SIZE)
        self.assertEqual((other.congestion, other.active_count), (False, 0))

    def test_overlay_draws(self):
        e = eng()
        out = e.update([trk(i, 20 + i * 5, 40) for i in range(3)], 3, "c", T, SIZE)
        img = np.zeros((300, 300, 3), np.uint8)
        overlay.draw(img, out, e.regions)
        self.assertTrue(img.any())


if __name__ == "__main__":
    unittest.main()
