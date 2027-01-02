$ErrorActionPreference = 'Stop'
# Run from the NeuroFusion-AI project root.
$python = Get-Command py -ErrorAction SilentlyContinue
if (-not $python) { throw "Python launcher 'py' was not found. Install 64-bit Python 3.12 first." }

py -3.12 --version
if ($LASTEXITCODE -ne 0) { throw "Python 3.12 is required. Install it, then rerun this script." }

if (-not (Test-Path '.venv')) {
    py -3.12 -m venv .venv
}
Set-ExecutionPolicy -Scope Process Bypass -Force
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

# Conservative settings for 8 GB RAM and Intel integrated graphics.
$env:NEUROFUSION_CAMERA_TYPE = 'webcam'
$env:NEUROFUSION_WEBCAM_INDEX = '0'
$env:NEUROFUSION_MAX_FRAME_WIDTH = '640'
$env:NF_DET_DEVICE = 'cpu'
$env:NF_DET_IMAGE_SIZE = '320'
$env:NF_DET_FRAME_INTERVAL = '3'
$env:NF_DET_TRACKING = 'false'
$env:NF_AUTO_POSE = 'false'
$env:NF_BHV_ASYNC = 'false'
$env:NF_AI_MAX_FPS = '3'
$env:NF_TORCH_THREADS = '2'
$env:NF_API_ENABLED = 'true'
$env:NF_API_HOST = '127.0.0.1'

Write-Host "Starting NeuroFusion AI with the conservative 8 GB laptop profile."
Write-Host "For feature trade-offs and optional settings, read LAPTOP_8GB_SETUP.md."
python -m streamlit run dashboard/app.py
