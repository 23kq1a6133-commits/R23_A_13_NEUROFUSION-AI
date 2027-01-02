# Trained violence-recognition model

NeuroFusion includes an integration for the Hugging Face checkpoint
`HappyGook/videomae-violence-detector` (MIT-listed model repository):
https://huggingface.co/HappyGook/videomae-violence-detector

**Important:** the 345 MB trained `model.safetensors` checkpoint is NOT embedded in this ZIP.
The application downloads/caches the checkpoint and processor files from Hugging Face on
first model load. Internet access is required for that first load; later loads use the local
Hugging Face cache. This is stated explicitly so this archive is not mistaken for a fully
offline bundle.

## Enable it

```powershell
pip install -r requirements-violence.txt
```

Add these settings to `.env`:

```dotenv
NF_ACTION_MODEL_ID=HappyGook/videomae-violence-detector
NF_ACTION_CLIP_LENGTH=16
NF_ACTION_SAMPLE_INTERVAL_S=0.25
NF_ACTION_CLASSIFY_INTERVAL_S=2.0
NF_ACTION_MIN_SCORE=0.65
NF_ACTION_DEVICE=auto
NF_FUS_W_ACTION=0.15
```

`NF_ACTION_DEVICE=auto` selects CUDA when PyTorch detects an available NVIDIA CUDA
runtime, otherwise CPU. You can set `NF_ACTION_DEVICE=cpu` or `cuda` explicitly.
The model processes short 16-frame clips; it is substantially heavier than YOLO nano.
CPU inference may be slow. Benchmark on the target machine before using multiple cameras.

The output is supporting evidence for operator review, not proof that an incident occurred.
The model card reports an evaluation on a held-out bus-violence test split; those reported
numbers are not a guarantee of performance on other camera angles, environments, or populations.
Validate using locally representative, consented, labelled clips before operational use.

## Alternative: offline deployment

After the first successful model load, copy the Hugging Face cached model snapshot to a
controlled local directory and set `NF_ACTION_MODEL_ID` to that directory. Verify all
model files are present before disconnecting from the internet. The ZIP itself does not
contain the 345 MB checkpoint weights.


## Local download and offline mode

Use `python -m tools.download_violence_model --model HappyGook/videomae-violence-detector --out models/violence` to download model and processor files into the project. Then set `NF_ACTION_MODEL_ID` to that local directory and `NF_ACTION_LOCAL_FILES_ONLY=true`. The loader will not attempt a network request in this mode. For custom fine-tuning, see `VIOLENCE_MODEL_SETUP.md` and `tools/train_violence_videomae.py`.
