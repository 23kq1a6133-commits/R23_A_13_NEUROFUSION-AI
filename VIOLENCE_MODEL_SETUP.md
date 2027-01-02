# Violence model: pretrained inference, offline use, fine-tuning, and validation

## What this ZIP does and does not contain

Included: VideoMAE inference adapter, model download helper, training script,
CSV template, integration/fusion hook, tests, and Windows setup helpers.

Not included: a model checkpoint or labelled video dataset. A trained model
cannot be created without data and a completed training run. The public
checkpoint is downloaded on demand; it is not embedded in this ZIP. The
public checkpoint's labels/quality must be checked before relying on it.

## 1. Install

```powershell
py -3.12 -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -r requirements-violence.txt
python -m pip install -r requirements-dev.txt
```

`requirements-dev.txt` includes core requirements; installing it is useful for
tests and training metrics. For GPU instructions, see `GPU_AND_CPU_SETUP.md`.

## 2. Download public pretrained checkpoint for online-first, then offline use

```powershell
python -m tools.download_violence_model --model HappyGook/videomae-violence-detector --out models/violence
$env:NF_ACTION_MODEL_ID = (Resolve-Path 'models/violence').Path
$env:NF_ACTION_LOCAL_FILES_ONLY = 'true'
$env:NF_ACTION_DEVICE = 'auto'
$env:NF_ACTION_CLIP_LENGTH = '16'
$env:NF_FUS_W_ACTION = '0.15'
```

Or run `./download_and_enable_violence_model.ps1` from the project root.
The download requires internet and a reachable repository the first time.
Once model and processor files are stored in `models/violence`, local-only
inference can work without network access. CPU inference may be slow.
The downloader fails rather than fabricating weights if the repository is
unavailable. Check the model's model card, label mapping and license.

## 3. Train a custom binary classifier

Prepare real, consented, appropriately licensed video clips. Create
`data/violence/labels.csv` with columns `video_path,label,group`.
Labels must be exactly `non-violent` or `violent`. `group` identifies the
source camera/session/original video; clips from one group are kept together
to reduce train/test leakage. See `data/violence/labels_template.csv`.

```powershell
python -m tools.train_violence_videomae data/violence/labels.csv --base-model MCG-NJU/videomae-base-finetuned-kinetics --out models/violence-finetuned --epochs 4
```

Both classes must occur in both train and held-out groups. Add enough distinct
groups to satisfy that requirement. The script writes model/processor files
and `training_metrics.json` with accuracy, confusion matrix and per-class
precision/recall/F1. This is a baseline training workflow, not a guarantee of
generalization. Review class balance, group split, false positives/negatives,
and test on a separate representative site/camera dataset.

Then point the app at the trained checkpoint:

```powershell
$env:NF_ACTION_MODEL_ID = (Resolve-Path 'models/violence-finetuned').Path
$env:NF_ACTION_LOCAL_FILES_ONLY = 'true'
$env:NF_ACTION_DEVICE = 'auto'
$env:NF_FUS_W_ACTION = '0.15'
```

## 4. Test software and evaluate model separately

```powershell
python -m compileall -q neurofusion tools dashboard
python -m pytest -q
```

Unit tests validate software contracts; they do not prove real-world violence
detection accuracy. Model evaluation requires labelled held-out footage,
preferably separated by camera/site/session, and human review of false alarms
and missed events. Outputs are decision support for a human operator, not
proof that violence occurred.

## 5. Run dashboard

```powershell
python -m streamlit run dashboard/app.py
```

`setup_and_run.ps1` installs core and optional dependencies and launches the
dashboard. It does not download weights or silently enable violence inference.
Use `download_and_enable_violence_model.ps1` to explicitly download and enable
the public checkpoint for the current PowerShell session.

## Completion checklist

- [ ] Public checkpoint downloaded and model card/license reviewed.
- [ ] Inference smoke test run on representative local clips.
- [ ] Custom dataset labelled and split by source group (if custom model needed).
- [ ] Training run completed and `training_metrics.json` reviewed.
- [ ] Independent site/camera holdout evaluated.
- [ ] Camera/dashboard end-to-end test completed on deployment hardware.
- [ ] CPU/GPU latency, VRAM, false positives and missed detections reviewed.
