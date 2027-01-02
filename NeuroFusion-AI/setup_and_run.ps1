$ErrorActionPreference = 'Stop'

# Run from the NeuroFusion-AI project root in Windows PowerShell.
py -3.12 --version
if (-not (Test-Path '.venv')) { py -3.12 -m venv .venv }
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass -Force
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

# Install optional VideoMAE dependencies. This does not download or enable weights.
if (Test-Path 'requirements-violence.txt') {
    python -m pip install -r requirements-violence.txt
}

$env:NF_DET_TRACKING = 'true'
$env:NF_DET_IMAGE_SIZE = '320'
$env:NF_DET_FRAME_INTERVAL = '3'
$env:NF_AUTO_POSE = 'true'

Write-Host "Core NeuroFusion dependencies installed."
Write-Host "To download and enable VideoMAE, run: ./download_and_enable_violence_model.ps1"
Write-Host "To launch without action recognition: python -m streamlit run dashboard/app.py"
python -m streamlit run dashboard/app.py
