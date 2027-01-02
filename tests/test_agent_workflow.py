from neurofusion.agents import NeuroFusionSupervisor


def test_supervisor_runs_six_specialists_and_requires_human_review():
    result=NeuroFusionSupervisor().run({"vision":{"person_count":4},"audio":{"rms":0.2},"crowd":{"congestion":True},"fusion":{"risk_level":"MEDIUM","fusion_score":0.4,"explanation":{"observed_evidence":["congestion"]}}})
    assert result["status"]=="completed"
    assert result["human_review_required"] is True
    assert len(result["agents"])==6
    assert result["agents"][0]["agent"]=="VisionAnalysisAgent"
