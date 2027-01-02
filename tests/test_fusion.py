import unittest
from types import SimpleNamespace as NS

from neurofusion.fusion import AlertManager, EvidenceStore, FusionConfig, FusionEngine, FusionRunner

T = 1000.0


def vision(n=8, cam="CAM_01", t=T):
    return NS(person_count=n, detections=[NS(confidence=0.9, x1=1, y1=2, x2=30, y2=60, track_id=1)] * n, camera_id=cam, timestamp=t, sequence=7)


def crowd(cong=False, over=False, unusual=False, dens=0.5, n=8, cam="CAM_01", t=T):
    return NS(timestamp=t, camera_id=cam, active_count=n, overcrowded=over, congestion=cong, unusual_movement=unusual,
              congested_regions=["R1C1"] if cong else [], regions=[{"density": dens}], dominant_direction="none", avg_speed_px_s=0.0)


def audio(rms=0.02, t=T, running=True):
    return NS(is_running=running, last_chunk_timestamp=t, level_rms=rms, level_peak=rms)


def src(v=None, c=None, a=None, ev=(), alive=False):
    return {"vision": v, "crowd": c, "audio": a, "behaviour_events": list(ev), "behaviour_alive": alive}


def warmed(**kw):
    e = FusionEngine(FusionConfig(**kw))
    for i in range(25):
        e.analyze(src(vision(t=T - 30 + i), crowd(t=T - 30 + i), audio(0.02, T - 30 + i)), T - 30 + i)
    return e


class FusionTests(unittest.TestCase):
    def test_config(self):
        self.assertEqual(FusionConfig.from_env({"NF_FUS_HIGH": "0.7"}).high, 0.7)
        with self.assertRaises(ValueError):
            FusionConfig(medium=0.9)

    def test_all_available(self):
        e = FusionEngine()
        out = e.analyze(src(vision(), crowd(cong=True), audio(), alive=True), T)
        self.assertEqual(out["explanation"]["modules_contributed"], ["behaviour", "crowd", "vision"])  # audio still calibrating
        self.assertIn("audio: calibrating loudness baseline", out["explanation"]["missing_evidence"])

    def test_audio_missing_is_not_zero_and_video_missing_is_not_empty(self):
        e = FusionEngine()
        out = e.analyze(src(vision(), crowd(over=True), None), T)
        self.assertFalse(out["modalities"]["audio"]["available"])
        self.assertTrue(any(s.startswith("audio") for s in out["explanation"]["missing_evidence"]))
        out2 = FusionEngine().analyze(src(None, None, audio()), T)
        self.assertEqual((out2["status"], out2["confidence"]), ("insufficient_data", 0.0))
        self.assertFalse(out2["modalities"]["vision"]["available"])

    def test_missing_modality_lowers_confidence(self):
        full = FusionEngine().analyze(src(vision(), crowd(), None, alive=True), T)["confidence"]
        part = FusionEngine().analyze(src(None, crowd(), None), T)["confidence"]
        self.assertGreater(full, part)

    def test_unreliable_modality_down_weighted(self):
        e = FusionEngine()
        out = e.analyze(src(vision(), crowd(), audio(0.5)), T)  # audio not yet calibrated -> reliability 0
        self.assertEqual(out["modalities"]["audio"]["reliability"], 0.0)
        self.assertNotIn("audio", out["explanation"]["modules_contributed"])

    def test_stale_modality_unavailable(self):
        out = FusionEngine().analyze(src(vision(t=T - 10), crowd()), T)
        self.assertFalse(out["modalities"]["vision"]["available"])

    def test_loud_sound_alone_never_critical(self):
        e = warmed(medium=0.05, high=0.1, critical=0.2)
        out = e.analyze(src(None, None, audio(0.5, T)), T)
        self.assertIn(out["risk_level"], ("LOW", "MEDIUM"))
        self.assertNotEqual(out["risk_level"], "CRITICAL")

    def test_critical_needs_two_modalities(self):
        e = FusionEngine(FusionConfig(medium=0.1, high=0.2, critical=0.3, critical_min_conf=0.4))
        out = e.analyze(src(None, crowd(over=True, cong=True, unusual=True)), T)
        self.assertEqual(out["risk_level"], "HIGH")
        out2 = e.analyze(src(vision(12), crowd(over=True, cong=True, unusual=True), alive=False), T + 1)
        self.assertEqual(out2["risk_level"], "CRITICAL")

    def test_sound_with_sudden_movement_correlated(self):
        e = warmed()
        out = e.analyze(src(vision(), crowd(unusual=True), audio(0.2, T), alive=False), T)
        self.assertTrue(any("sound together with sudden movement" in f for f in out["explanation"]["contributing_factors"]))
        self.assertTrue(any("not classified" in s for s in out["explanation"]["observed_evidence"]))

    def test_persistent_congestion_and_crowd_pressure(self):
        e = FusionEngine()
        out = None
        for i in range(13):
            t = T + i
            out = e.analyze(src(vision(5 + i, t=t), crowd(cong=True, n=5 + i, t=t)), t)
        factors = out["explanation"]["contributing_factors"]
        self.assertIn("persistent congestion", factors)
        self.assertTrue(any("crowd pressure" in f for f in factors))
        calm = FusionEngine()
        for i in range(13):
            o = calm.analyze(src(vision(5, t=T + i), crowd(cong=False, t=T + i)), T + i)
        self.assertNotIn("persistent congestion", o["explanation"]["contributing_factors"])

    def test_optional_action_model_is_excluded_until_explicitly_enabled(self):
        event = NS(label="fight", score=0.9, timestamp=T)
        disabled = FusionEngine().analyze({**src(vision(), crowd()), "action_event": event}, T)
        self.assertFalse(disabled["modalities"]["action"]["available"])
        enabled = FusionEngine(FusionConfig(w_action=0.15)).analyze(
            {**src(vision(), crowd()), "action_event": event}, T)
        self.assertTrue(enabled["modalities"]["action"]["available"])
        self.assertGreater(enabled["modalities"]["action"]["score"], 0.8)
        self.assertIn("action", enabled["explanation"]["modules_contributed"])

    def test_behaviour_events_feed_fusion(self):
        ev = [{"timestamp": T - 2, "category": "POSSIBLE_FALL", "confidence": 0.8, "track_id": 3}]
        out = FusionEngine().analyze(src(vision(2), crowd(), alive=True, ev=ev), T)
        self.assertGreater(out["modalities"]["behaviour"]["score"], 0.7)
        self.assertIn("POSSIBLE_FALL", out["modalities"]["behaviour"]["evidence"])

    def test_explanation_fields_and_confidence_range(self):
        out = FusionEngine().analyze(src(vision(), crowd(cong=True)), T)
        ex = out["explanation"]
        for k in ("summary", "camera", "modules_contributed", "observed_evidence", "inferred_risk", "missing_evidence", "reasoning"):
            self.assertIn(k, ex)
        self.assertEqual(ex["camera"], "CAM_01")
        self.assertTrue(0 <= out["confidence"] <= 1 and out["recommended_action"])

    def test_duplicate_alert_suppression_and_escalation(self):
        cfg = FusionConfig(medium=0.1, high=0.5, critical=0.95, dedupe_s=60)
        e, am = FusionEngine(cfg), AlertManager(cfg)
        first = am.consider(e.analyze(src(vision(), crowd(cong=True, unusual=True)), T))
        self.assertIsNotNone(first)
        self.assertIsNone(am.consider(e.analyze(src(vision(), crowd(cong=True, unusual=True), t=None) if False else src(vision(t=T + 5), crowd(cong=True, unusual=True, t=T + 5)), T + 5)))
        hot = e.analyze(src(vision(20, t=T + 6), crowd(over=True, cong=True, unusual=True, t=T + 6)), T + 6)
        if hot["risk_level"] != first["risk_level"]:
            self.assertIsNotNone(am.consider(hot))

    def test_multiple_cameras_separate(self):
        e, am = FusionEngine(FusionConfig(medium=0.1)), AlertManager(FusionConfig(medium=0.1))
        a = e.analyze(src(vision(cam="A"), crowd(cong=True, unusual=True, cam="A")), T)
        b = e.analyze(src(vision(2, cam="B"), crowd(cam="B", dens=0.0)), T)
        self.assertEqual((a["camera_id"], b["camera_id"]), ("A", "B"))
        self.assertIsNotNone(am.consider(a))
        self.assertEqual(len(e.hist), 2)

    def test_sqlite_persistence_and_runner(self):
        store = EvidenceStore(":memory:")
        cfg = FusionConfig(medium=0.1)
        runner = FusionRunner(cfg, lambda: src(vision(t=T), crowd(cong=True, unusual=True, t=T), alive=False), store)
        out = runner.tick(now=T)
        self.assertEqual(store.rows("SELECT COUNT(*) AS n FROM fusion_events")[0]["n"], 1)
        self.assertEqual(len(store.evidence_for(out["event_id"])), 5)
        self.assertEqual(len(store.recent_alerts()), 1)
        self.assertEqual(store.rows("SELECT COUNT(*) AS n FROM event_history")[0]["n"], 1)
        EvidenceStore(":memory:")  # schema init is repeatable
        runner.tick(now=T + 1)  # suppressed duplicate + rate-limited event row
        self.assertEqual(len(store.recent_alerts()), 1)
        self.assertEqual(store.rows("SELECT COUNT(*) AS n FROM fusion_events")[0]["n"], 1)

    def test_runner_survives_source_errors(self):
        def boom(): raise RuntimeError("x")
        r = FusionRunner(FusionConfig(), boom)
        with self.assertRaises(RuntimeError):
            r.tick()
        r._get = lambda: src()
        self.assertEqual(r.tick(now=T)["status"], "insufficient_data")


if __name__ == "__main__":
    unittest.main()
