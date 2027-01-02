
## Windows 10/11 + VS Code quick start (Python 3.12)

1. Extract the complete `NeuroFusion-AI` folder (do not run the ZIP in place).
2. Open that exact folder in VS Code: **File → Open Folder**. It must directly contain `dashboard`, `neurofusion`, `requirements.txt` and `setup_project.bat`.
3. Install 64-bit Python 3.12 and the Python Launcher (`py`).
4. In the VS Code PowerShell terminal, run:

   ```powershell
   .\setup_project.bat
   ```

5. Start the app with:

   ```powershell
   .\run_project.ps1
   ```

   Or double-click `run_project.bat`. The launchers set the project root and `PYTHONPATH`, check dashboard imports, then run Streamlit using the virtual-environment interpreter.
6. On first launch, choose **Create account**. Each account uses a separate SQLite database under `data/users/<user_id>/`; credentials are stored in `data/accounts.db` as Argon2 password hashes.

For diagnostics, run `.\.venv\Scripts\python.exe verify_setup.py` from the project root. If starting manually:

```powershell
Set-Location "C:\path\to\NeuroFusion-AI"
$env:PYTHONPATH = (Get-Location).Path
.\.venv\Scripts\python.exe -m streamlit run .\dashboard\app.py
```

### `ModuleNotFoundError: No module named 'dashboard'`

The `dashboard` directory is a Python package (`dashboard/__init__.py`). This error normally means Streamlit was launched with the wrong project root/interpreter, or the extracted folder structure was changed. Open the folder that directly contains `dashboard` and use `run_project.bat` or `run_project.ps1`; both explicitly set the working directory and `PYTHONPATH` and check imports before starting Streamlit. Confirm VS Code selected `.venv\Scripts\python.exe`. Do not move `dashboard` out of the project root or launch an individual page directly.

### Verified scope (do not overstate)

- **Implemented in source:** email/password registration and login, logout, Argon2 password hashing, per-account SQLite stores, person detection, optional tracking, pose-based heuristic observations, crowd analytics, camera source abstractions, audio capture/event heuristics, weighted evidence fusion, four risk levels, alert history, human alert review, and API endpoints.
- **Partially implemented / needs local validation:** sound classification, suspicious movement/altercation heuristics, RTSP/mobile streams, alert thresholds, and multimodal fusion. Scores are advisory, not calibrated probabilities.
- **Not included or not verified:** a bundled custom violence classifier/checkpoint, a weapon detector, a labelled violence dataset, real-world accuracy metrics, a complete recorded-video upload workflow, real CCTV acceptance testing, and production-grade remote deployment. YOLO person/pose weights are not weapon or violence classifiers. The optional scene classifier labels `normal`, `crowd`, `altercation`, and `loud_only`; these are scene classes, not four validated violence categories.
- **Testing boundary:** automated tests are separate from hardware acceptance. Passing tests do not establish microphone availability, webcam operation on a particular laptop, RTSP/CCTV compatibility, model accuracy, or real-world false-alarm rates.

## 8 GB laptop quick start

For an Intel Iris Xe / CPU-only laptop, see [LAPTOP_8GB_SETUP.md](LAPTOP_8GB_SETUP.md) and run `setup_laptop_8gb.ps1` from PowerShell in this folder. This uses conservative single-webcam settings and does not train models.

# NeuroFusion AI — Version 2.0.0 (Final Release)

Version 2 is the final consolidated academic/demo release. It retains the Version 1 live evidence-review integration and adds a release-readiness assessment tool plus final model-validation, security/privacy, multi-camera/Android acceptance and academic project documentation. See `FINAL_RELEASE_ASSESSMENT.md` and run `python -m tools.assess_release --run-tests` for a local readiness report. No untrained model or unverified deployment is represented as complete.

A modular, CPU-oriented crowd monitoring research/demo prototype built with Python 3.12, OpenCV,
Ultralytics YOLO, Streamlit, FastAPI and SQLite.

## What is implemented

- Camera acquisition through laptop webcam and RTSP-compatible camera sources.
- Person detection using the supplied YOLO model (`yolo26n.pt`).
- Optional ByteTrack person tracking and movement trails.
- Region-based crowd density, congestion and movement analytics.
- Pretrained pose estimation (`yolo26n-pose.pt`) with rule-based posture/event
  observations such as possible falls or unusual movement. These are indicators,
  not confirmed incidents.
- Microphone capture, loudness/RMS monitoring and sound-event classification (shout / impact / loud noise / speech / calm). The default classifier is
  rule-based; an optional Hugging Face model can be plugged in with `NF_AUDIO_MODEL_ID`.
- Weighted fusion of available vision, crowd, behaviour and loudness evidence.
  Unavailable or stale modalities are excluded from the weighted score.
- Optional learned four-class scene label (normal / crowd / altercation / loud_only) trained with `tools/train_four_class.py` on your own labelled rows.
- Risk explanations, alert review, SQLite event history and a FastAPI REST/
  WebSocket interface.
- Streamlit dashboard with individual email registration/login and monitoring pages.

## Close-contact motion check (possible altercation)
A rule-based check flags two or more tracked people who stay in close contact while the pixels around
them move fast for a couple of seconds. It is **not** a trained fight classifier: sport, dancing and
hugging can still trigger it, and a real fight can be missed (small/far people, occlusion, lost track IDs).
Treat it as a prompt for human review. Tune with `NF_INT_*` variables in `.env`.

Sport and dancing (v5.4): motion that repeats in a regular cycle is ignored (`NF_INT_REJECT_RHYTHMIC`), and an event waits about 2 s so a cycle can be
ruled out. Checked on synthetic frames only; tune on real clips.

v5.2 reduces common false alarms (verified on synthetic frames only, **not** on real footage):
camera shake is aligned away (phase correlation), lighting changes/flicker are removed (median brightness
shift), motion outside the people is subtracted and a busy scene is treated as "unreliable" instead of
alerting, two people walking together in the same direction are ignored, and **both** people must show
their own motion (a bystander walking past a stationary person does not count).
Measure the real error rates on your own labelled clips with `python -m tools.evaluate_altercation manifest.csv`
(precision/recall/F1 with confidence intervals, false alerts per hour).

## Important scope limitations (final release assessment)

This is a research/demo prototype, not a certified safety system. No custom-trained violence/fight checkpoint or labelled video dataset is bundled. YOLO person/pose weights do not classify violence. Close-contact motion cues are heuristic; the optional VideoMAE/ONNX adapters require compatible model weights and validation on representative consented footage. The default sound-event classifier is heuristic and is not a validated scream, gunshot or emergency detector. Fusion scores are not calibrated probabilities. The six specialist agents are deterministic advisory evidence summarizers, not autonomous LLM agents. Multi-camera scale and cross-camera identity continuity are not validated. The Android directory is starter source, not a signed APK. Production cloud deployment and complete per-user API authorization require additional security engineering. No real-world accuracy figure is claimed.

Read `FINAL_RELEASE_ASSESSMENT.md` for the complete capability/gap matrix, `MODEL_TRAINING_AND_VALIDATION_FINAL.md` for dataset and evaluation protocol, `SECURITY_PRIVACY_DEPLOYMENT_FINAL.md` for deployment safeguards, `MULTICAMERA_AND_ANDROID_ACCEPTANCE_FINAL.md` for acceptance tests, and `ACADEMIC_PROJECT_PACK_FINAL.md` for the report outline. The assessment tool inventories local files/configuration only; it does not validate model accuracy, camera operation, remote security or Android runtime behaviour.

Do not present a possible-fall, unusual-movement, high-risk or sound-event alert as proof that violence or an emergency occurred. A trained operator must review the evidence before any consequential action.

## Trained violence-classifier setup

See [`models-violence-README.md`](models-violence-README.md) for download and offline setup. See [`VIOLENCE_MODEL_SETUP.md`](VIOLENCE_MODEL_SETUP.md) for the reproducible VideoMAE fine-tuning workflow, grouped holdout evaluation, and validation commands. A custom trained checkpoint is not included because no labelled training videos were supplied.

## Windows PowerShell setup

Use Python 3.12 (the project and dependency stack are targeted at Python 3.12).
From the folder containing this README:

```powershell
py -3.12 -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
Copy-Item .env.example .env
```

Edit `.env` before starting the app:

- Accounts are created in the dashboard (email + password); no admin/analyst passwords are needed.
- For webcam use, set `NEUROFUSION_CAMERA_TYPE=webcam` and normally
  `NEUROFUSION_WEBCAM_INDEX=0`.
- For RTSP use, set the camera type and `NEUROFUSION_RTSP_URL` yourself.
- Keep `NF_API_HOST=127.0.0.1` for local demonstrations. If exposing the API
  beyond localhost, configure a strong `NF_API_KEY` and appropriate CORS origins.

Never share `.env`, camera credentials, API keys or real camera URLs. The `.env`
file is excluded by `.gitignore`; the example file intentionally contains no
working passwords.

## User accounts and data isolation

- Registration validates email syntax, normalizes addresses, and enforces unique email addresses.
- Passwords are stored as Argon2id hashes (never plaintext); passwords must be at least 8 characters.
- Login errors do not reveal whether an email is registered.
- Each account gets its own SQLite database file under `data/users/<user-id>/`, so cameras, detections, alerts, and event history are not shared through the dashboard repository.
- The Streamlit session is tied to the browser session and expires after 30 minutes idle or 12 hours total. Logging out clears the Streamlit session. "Keep me signed in" (off by default) issues a revocable token valid for `NF_REMEMBER_DAYS` days (default 14); **My account -> Sign out on all devices** revokes every saved token. After 5 failed logins an email is locked for 15 minutes.
- **API access is locked by default.** Every `/api` call and the WebSocket need the `X-API-Key` header. If `NF_API_KEY` is not set, the dashboard generates a temporary key for that run and prints it to the console only (never to the log file). Set `NF_API_ALLOW_ANON=true` only for local development to switch the check off. With several people logged in at once, API calls that carry no session get no live data rather than someone else's. Live-video stream links expire after 12 hours (`NF_STREAM_TOKEN_TTL_S`).
- **Data retention:** monitoring records older than `NF_RETENTION_DAYS` (default 30, `0` = keep forever) are deleted when a workspace opens. Events that still have an open alert are kept until the alert is handled. No video or audio is stored.
- Keep the dashboard bound to localhost or place it behind HTTPS when used over a network. Protect and back up the `data/` folder.

## Run tests

```powershell
python -m pytest
```

Tests use fakes/mocks for hardware-dependent components. A passing test suite
checks software logic; it does not prove that a physical camera, microphone or
real-time model inference works on a particular laptop.

## Run the dashboard

```powershell
py -m streamlit run dashboard/app.py
```

Open the local Streamlit URL printed in the terminal (normally
`http://localhost:8501`) and create an account using your email address and a password of at least 8 characters. Log in with that email and password. Each account has a separate SQLite monitoring database under `data/users/<user-id>/`; account records and Argon2 password hashes are stored in `data/accounts.db`. Sessions expire after 30 minutes of inactivity or 12 hours maximum.
Open **Camera console** to connect a webcam or RTSP source. The application can
start detection/tracking/analytics and fusion from the camera workflow. The API
is embedded in the dashboard process when fusion is initialized; its local docs
are normally at `http://127.0.0.1:8000/docs`.

## Main source layout

- `dashboard/` — Streamlit application and monitoring pages.
- `neurofusion/camera_sources/` — webcam, RTSP and camera lifecycle handling.
- `neurofusion/audio/` — microphone acquisition and loudness measurement.
- `neurofusion/vision/` — YOLO person detection and inference worker.
- `neurofusion/tracking/` — temporary per-stream tracking IDs and movement.
- `neurofusion/analytics/` — crowd density, regions and congestion analytics.
- `neurofusion/behaviour/` — pretrained pose estimation, posture/event rules, and optional ONNX clip-level action recognition.
- `neurofusion/fusion/` — multimodal risk scoring, explanations and evidence store.
- `neurofusion/backend/` — FastAPI endpoints and SQLite repository.
- `tests/` — automated unit and dashboard smoke tests.
- `tools/evaluate_altercation.py` — accuracy measurement on your own labelled clips.
- `data/neurofusion.db` — SQLite event/history database.

## Suggested demonstration flow

1. Start the dashboard and sign in.
2. Open Camera console and connect a working webcam.
3. Confirm a fresh camera frame is visible.
4. Confirm YOLO person detections and tracking are updating.
5. Open Crowd Behaviour and inspect the live region/movement observations.
6. If a microphone is available, enable audio and show its RMS level. Explain
   clearly that it measures loudness only, not speech or scream categories.
7. Start fusion and show modality availability, evidence, risk score and
   explanation. If a modality is unavailable, show it as unavailable rather than
   claiming it is active.
8. Open Alerts and Event History to show stored events.

## Troubleshooting

### "Nothing is detected" (no people, or no altercation alerts)

Run the built-in diagnosis on the machine that has the problem - it checks packages, model files, model loading,
detection at several confidence/size settings, tracking, and (with `--video`) why the altercation rules stay quiet:

```powershell
python -m tools.diagnose --camera 0            # stand in view of the webcam
python -m tools.diagnose --video my_clip.mp4   # also explains the altercation check second by second
```

Common causes: `ultralytics` older than 8.4 (YOLO26 weights), the `lap` package missing (ByteTrack - the app then
falls back to a simple built-in tracker and shows a warning), people too small/far/dark for `NF_DET_CONFIDENCE=0.40`
at `NF_DET_IMAGE_SIZE=416` (try `0.25` and `640`; slower), a camera index in use by another app, or models still
loading (the first start can take minutes). The Fusion page shows a live line "Altercation check: ..." that says what
the rule check is waiting for.

**Without `NF_ACTION_MODEL_ID` or `NF_ACTION_MODEL_PATH`, no video action model is loaded.** The rule-based altercation signal is: two tracked people close
together with fast movement for ~2.5 s. Acting a fight in front of a laptop webcam may not satisfy it (people too
close to the lens, only half-bodies visible, motion too gentle or too brief). For close-up demos try
`NF_INT_MOTION_THR=0.06` and `NF_INT_CLOSE_RATIO=1.0`, expecting more false alarms.

- If `py -3.12` is not found, install Python 3.12 and recreate the virtual
  environment with that interpreter.
- If the webcam cannot open, close other apps using it and check the device index.
- If a model fails to load, confirm both `.pt` files are present in the project
  root and that `pip install -r requirements.txt` completed successfully.
- If the microphone is unavailable, continue with video-only monitoring; audio
  is optional and the fusion engine excludes unavailable modalities.
- If port 8000 is already in use, change `NF_API_PORT` in `.env` and restart.


## Sign-in, saved sessions and "My account"

- **Email + password** (Argon2) and **Continue with Google** both map to one account per email, so cameras, alerts and history are the same whichever way you sign in.
- **Stay signed in:** tick "Keep me signed in" (unticked by default). A random token is stored in a browser cookie (`nf_session`, `NF_REMEMBER_DAYS` days, default 14); only its SHA-256 is kept in `data/accounts.db`. Refreshing or reopening the browser logs you straight back in. Log out revokes the token.
- **My account** page shows name, email, photo (Google), sign-in method, member-since, last login, and a summary of what is saved in your workspace.
- **Enable Google:** `pip install -r requirements.txt`, copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml`, fill in your Google OAuth client ID/secret, restart. Without that file the Google button is hidden.
- Note: the remember-me cookie is set from the page, so it **cannot** be HttpOnly (a Streamlit limitation). That is why the default lifetime is short; use a trusted device and HTTPS on a network.


## Optional video action model (v5.5 extension)

The optional ONNX adapter remains available as an alternative and expects a user-supplied model with input tensor
`float32 [1, 3, T, H, W]` (RGB values in `[0, 1]`) and one output score per
configured class. Install `onnxruntime` with `pip install onnxruntime`, then set
`NF_ACTION_MODEL_PATH`, `NF_ACTION_LABELS`, and the clip dimensions in `.env`.
The model is polled from the active camera on a background thread. To include its
output in multimodal fusion, explicitly set `NF_FUS_W_ACTION` (for example `0.15`)
and validate the exact model and label mapping on consented, representative clips.
Keep the fusion weight at `0` until validation is complete. This is an inference
adapter, not a bundled or pretrained violence detector.

## Upgrade bundle
See `UPGRADE_GUIDE.md` for optional adapters and starter source. The final release assessment, model validation protocol, security/privacy checklist, multi-camera/Android acceptance plan and academic report pack are documented in the `*_FINAL.md` files. Hardware-dependent behavior and any user-supplied model
must be validated on the target machine before operational use.


## Quick Windows start

1. Install Python 3.12 and extract this folder.
2. Double-click `setup_project.bat` once (or run it from PowerShell).
3. Double-click `run_project.bat`.
4. The dashboard opens in your browser. Choose **Create account** on first use, then sign in with your email and password. The password is never stored as plain text.

The equivalent manual command is `python -m streamlit run dashboard/app.py`. The terminal starts the web app; sign-in is performed in the browser, not by typing the password into the terminal.

## Human alert verification (added in this update)

The Alerts page now has a separate human-review record for each alert. A supervisor can mark an alert **Correct alert** or **False alarm**, add a note and identify the reviewer. The verdict is stored separately from the AI risk level and from the open/acknowledged/resolved lifecycle. A later reviewer can update the verdict. This records human feedback; it does not retrain the model automatically.

## Dataset guidance

See `KAGGLE_DATASET_GUIDE.md` for dataset selection, licence checks, group-based splits and the limitations of using RWF-2000 for a four-class crowd behaviour task. No Kaggle dataset or newly trained checkpoint is silently included in this ZIP.
