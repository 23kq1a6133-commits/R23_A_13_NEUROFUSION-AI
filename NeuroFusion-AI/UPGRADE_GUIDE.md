# NeuroFusion-AI Upgrade Bundle

This archive preserves the existing Python 3.12 project and adds extension points. It is not a claim that every research-grade model or a finished Android APK is included.

## Included
- Existing camera, YOLO person detection, tracking, crowd analytics, pose rules, audio RMS, weighted fusion, FastAPI and Streamlit dashboard.
- `neurofusion/agents/`: runnable deterministic workflow with six specialist evidence agents and a supervisor. These are software agents, not LLM agents.
- `neurofusion/audio/event_classifier.py` and `sound_events.py`: optional Hugging Face adapter plus a built-in rule-based sound classifier wired into live fusion (v5.4). No model weights are included.
- `neurofusion/behaviour/action_recognition.py`: optional ONNX video-action adapter, wired to the active camera and fusion as an opt-in modality. No model weights are included.
- `requirements-upgrade.txt`: optional audio/AI/evaluation dependencies, including ONNX Runtime.
- `mobile-starter/`: Kotlin/Jetpack Compose Android starter source, not a ready APK.
- Security, privacy and model-evaluation checklist.

## Windows PowerShell setup
```powershell
py -3.12 -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
Copy-Item .env.example .env
python -m pytest
```
Optional audio packages: `pip install -r requirements-upgrade.txt`
Start dashboard: `py -m streamlit run dashboard/app.py`

## Try the agent workflow
```powershell
python -c "from neurofusion.agents import NeuroFusionSupervisor; print(NeuroFusionSupervisor().run({'vision': {'person_count': 8}, 'crowd': {'congestion': True}}))"
```
This workflow accepts evidence dictionaries. It is not wired into the live camera pipeline yet; connect it after mapping real output schemas and adding integration tests.

## Audio classification
Choose a compatible model ID for `AudioEventClassifier`. Verify model card, licence, labels, sample rate and performance on representative consented recordings. Generic audio models may not reliably distinguish screams or crowd distress. One prediction is not proof of an emergency.

## Mobile starter
See `mobile-starter/README.md`. It is source code, not a signed APK. Android Studio/Gradle setup and proper authentication are still required. Do not embed a permanent API key in an APK.

## Security before network deployment
- Keep `NF_API_HOST=127.0.0.1` for local development. Set a long random `NF_API_KEY`; never commit it.
- From v5.2 the API fails closed: without `NF_API_KEY` a temporary key is generated for the run (shown on the console), and `NF_API_ALLOW_ANON=true` is the only way to disable the check (local development only).
- REST endpoints are still operator-level and not account-scoped: one shared key sees the active live session. With several users live at once, session-less API calls get no live data. Do not offer the API to multiple remote users until per-user API tokens and ownership checks are added to every endpoint and WebSocket.
- Restrict CORS to exact trusted origins; use HTTPS.
- Use consented camera/audio sources, visible notice, access controls, minimal retention and deletion policies.
- The distributable contains no monitoring records. Fresh SQLite databases are created at runtime.

## Evaluation required before claiming accuracy
Use a consented, representative, held-out dataset. Define annotation rules and split by source/video/location to avoid leakage. Report per-class precision, recall, F1, confusion matrix, false-alert rate, latency and modality-ablation results across lighting, crowd density, camera angles, noise and devices. No accuracy figure is claimed in this bundle.

## Version 2 final-release assessment
See `FINAL_RELEASE_ASSESSMENT.md` for the complete capability and limitation matrix, and run `python -m tools.assess_release --run-tests` for a local report. The agent workflow is integrated into live fusion as an advisory review.

## Limitations
No custom-trained violence/fight classifier or project-trained model is bundled. YOLO weights detect people/poses, not violence. Live audio classification is a rule-based heuristic (or your own Hugging Face model via NF_AUDIO_MODEL_ID); it is not validated on real recordings. Fusion scores are not calibrated probabilities. Human review is required.


## v5.5 optional video action adapter

- `neurofusion/behaviour/action_recognition.py` adds ONNX Runtime inference for short video clips, including BGR-to-RGB preprocessing, rolling frame sampling, freshness checks and a background monitor.
- `NF_ACTION_MODEL_PATH` enables the optional adapter; `NF_ACTION_LABELS` defines output class order. The model contract is float32 `[1,3,T,H,W]` RGB in `[0,1]` and one output score per label.
- `NF_FUS_W_ACTION` defaults to `0`, so action output cannot silently affect risk scoring. Set a positive value only after validating the model on representative, consented data.
- No action-recognition model is bundled. The model's output is supporting evidence and must be reviewed by an operator; it is not a determination that violence occurred.
- The action monitor reads the original camera frame, not the annotated preview, and runs independently from the camera inference loop.
