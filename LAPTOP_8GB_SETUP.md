# 8 GB Laptop Setup (Intel Iris Xe / CPU-first)

This profile is intended for an 8 GB Windows laptop without a dedicated NVIDIA GPU.
It prioritizes stability and a usable single-camera academic demonstration over throughput.

## Recommended operating limits

- Start with one built-in webcam (`NEUROFUSION_CAMERA_TYPE=webcam`).
- Process a 640-pixel-wide frame, 320-pixel detector input, and at most about 3 AI frames/second.
- Disable pose estimation and tracking initially; enable them individually only if memory and responsiveness allow.
- Keep the API bound to `127.0.0.1`. Do not expose it to a public network.
- Close browser tabs and other memory-heavy applications before starting.
- Use Python 3.12 as specified by the project. The project dependencies and model inference are not guaranteed to work on every Python release.

## Setup

1. Extract the project ZIP.
2. Install Python 3.12 (64-bit).
3. Open PowerShell in the `NeuroFusion-AI` folder.
4. Run:

   ```powershell
   Set-ExecutionPolicy -Scope Process Bypass
   .\setup_laptop_8gb.ps1
   ```

The script creates `.venv`, installs the standard requirements, applies conservative runtime settings, and launches the Streamlit dashboard. It does not download datasets or train models.

## Optional gradual feature enablement

If the laptop remains responsive, try enabling tracking first:

```powershell
$env:NF_DET_TRACKING = 'true'
```

Then optionally enable asynchronous pose estimation:

```powershell
$env:NF_AUTO_POSE = 'true'
$env:NF_BHV_ASYNC = 'true'
```

Restart the dashboard after changing settings. If the laptop becomes slow or runs out of memory, turn these options off again.

## What this profile does not solve

This profile does not create a trained violence classifier, validated weapon/panic detector, production multi-camera service, or finished Android application. It does not establish real-world model accuracy. Alerts are advisory and must be checked by a human operator. Run the project's evaluation workflow on consented, representative footage before reporting performance.
