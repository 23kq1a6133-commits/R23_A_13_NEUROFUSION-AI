from neurofusion.fusion.runner import FusionRunner


class FakeConfig:
    event_interval_s = 60
    interval_s = 1


class FakeEngine:
    def analyze(self, src, now):
        return {
            "camera_id": "test-camera",
            "risk_level": "LOW",
            "fusion_score": 0.1,
            "modalities": {"vision": {"available": True, "evidence": "Persons detected: 2"}},
            "explanation": {},
        }


class FakeAlerts:
    def consider(self, out):
        return None


def test_fusion_tick_attaches_live_agent_review(monkeypatch):
    import neurofusion.fusion.runner as runner_module
    monkeypatch.setattr(runner_module, "FusionEngine", lambda config: FakeEngine())
    monkeypatch.setattr(runner_module, "AlertManager", lambda config: FakeAlerts())
    runner = FusionRunner(FakeConfig(), lambda: {})
    out = runner.tick(now=100.0)
    assert out["agent_review"]["status"] == "completed"
    assert out["agent_review"]["human_review_required"] is True
    assert len(out["agent_review"]["agents"]) == 6
