"""Seven-role evidence workflow: six specialists plus a supervisor."""

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Any


@dataclass
class AgentResult:
    agent: str
    status: str
    observations: list[str]
    limitations: list[str]

    def to_dict(self):
        return asdict(self)


class VisionAnalysisAgent:
    name = "VisionAnalysisAgent"

    def run(self, e):
        v = e.get("vision") or {}
        obs = [f"Person count: {v['person_count']}"] if isinstance(v.get("person_count"), int) else []
        return AgentResult(self.name, "completed" if v else "no_data", obs, ["Person detection is not violence classification."])


class AudioAnalysisAgent:
    name = "AudioAnalysisAgent"

    def run(self, e):
        a = e.get("audio") or {}
        obs = [f"RMS level: {a['rms']:.4f}"] if isinstance(a.get("rms"), (int, float)) else []
        if a.get("sound_class"):
            obs.append(f"Sound class: {a['sound_class']} (strength {a.get('sound_score', 0):.2f}, {a.get('sound_source', 'unknown source')})")
            limits = ["A sound class is a rule or model estimate on a short window; it does not prove a scream, fight or emergency."]
        else:
            limits = ["RMS measures loudness; it does not identify speech, screams, or sound source."]
        return AgentResult(self.name, "completed" if a else "no_data", obs, limits)


class CrowdBehaviourAgent:
    name = "CrowdBehaviourAgent"

    def run(self, e):
        c = e.get("crowd") or {}
        obs = [k for k in ("overcrowded", "congestion", "unusual_movement") if c.get(k) is True]
        return AgentResult(
            self.name, "completed" if c else "no_data", obs, ["Crowd indicators are context-dependent and require human review."]
        )


class RiskAssessmentAgent:
    name = "RiskAssessmentAgent"

    def run(self, e):
        f = e.get("fusion") or {}
        level = f.get("risk_level")
        score = f.get("fusion_score")
        return AgentResult(
            self.name,
            "completed" if f else "no_data",
            [f"Existing fusion output: {level}, score={score}"] if level else [],
            ["Risk score is not a probability or confirmed incident."],
        )


class ExplainabilityAgent:
    name = "ExplainabilityAgent"

    def run(self, e):
        x = (e.get("fusion") or {}).get("explanation") or {}
        obs = list(x.get("observed_evidence") or []) + list(x.get("missing_evidence") or [])
        return AgentResult(self.name, "completed" if x else "no_data", obs, ["Explanation is limited to supplied upstream evidence."])


class AlertManagementAgent:
    name = "AlertManagementAgent"

    def run(self, e):
        level = (e.get("fusion") or {}).get("risk_level", "UNKNOWN")
        obs = (
            [f"Operator review recommendation for {level}."]
            if level in {"MEDIUM", "HIGH", "CRITICAL"}
            else ["Continue routine monitoring or collect more evidence."]
        )
        return AgentResult(self.name, "completed", obs, ["Never take punitive action solely from automated output."])


class NeuroFusionSupervisor:
    """Runs specialist agents in a fixed, auditable order."""

    def __init__(self):
        self.agents = [
            VisionAnalysisAgent(),
            AudioAnalysisAgent(),
            CrowdBehaviourAgent(),
            RiskAssessmentAgent(),
            ExplainabilityAgent(),
            AlertManagementAgent(),
        ]

    def run(self, evidence: dict[str, Any]) -> dict[str, Any]:
        return {
            "workflow": "NeuroFusion multi-agent evidence review",
            "supervisor": "NeuroFusionSupervisor",
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "status": "completed",
            "agents": [a.run(evidence).to_dict() for a in self.agents],
            "human_review_required": True,
            "decision_notice": "Summarizes supplied evidence; does not establish violence, intent, or an emergency.",
        }
