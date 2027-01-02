# GPU and CPU setup (Windows / Python 3.12)

## Core installation
```powershell
py -3.12 -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -r requirements-violence.txt
```

## CPU inference
The standard optional requirements install a PyTorch build appropriate to the
package index. CPU inference is selected automatically when CUDA is unavailable.
Expect VideoMAE CPU inference to be slow; reduce camera resolution/frame rate
only after measuring the system.

## NVIDIA CUDA inference
1. Confirm the GPU is NVIDIA and install a current NVIDIA driver.
2. Choose the PyTorch CUDA wheel matching the supported CUDA runtime on the
   official PyTorch "Get Started" selector: https://pytorch.org/get-started/locally/
3. In the activated virtual environment, run the exact pip command generated
   by that selector. Then install the remaining packages:
   `python -m pip install transformers safetensors Pillow`
4. Verify with:
```powershell
python -c "import torch; print('torch', torch.__version__); print('CUDA available:', torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```
Do not guess a CUDA wheel from the installed driver version. The PyTorch selector
is authoritative and changes over time. If CUDA is unavailable, the application
falls back to CPU when `NF_ACTION_DEVICE=auto`.

## Runtime environment
```powershell
$env:NF_ACTION_MODEL_ID = (Resolve-Path 'models/violence').Path
$env:NF_ACTION_LOCAL_FILES_ONLY = 'true'
$env:NF_ACTION_DEVICE = 'auto'
$env:NF_ACTION_CLIP_LENGTH = '16'
$env:NF_FUS_W_ACTION = '0.15'
```

## Limits
CUDA support applies to the VideoMAE adapter when the installed PyTorch build
supports the local GPU. It does not imply every NeuroFusion component uses GPU.
Monitor VRAM, temperature, latency, and dropped frames on the target machine.
