# Agent workflow

Runnable deterministic workflow: six specialist agents and one supervisor role. It summarizes evidence passed by the caller; it is not an LLM and does not independently prove an incident.

```python
from neurofusion.agents import NeuroFusionSupervisor
result = NeuroFusionSupervisor().run({"vision": {"person_count": 12}, "crowd": {"congestion": True}})
print(result)
```

Connect to live module outputs only after mapping schemas and adding integration tests.
