$ErrorActionPreference = 'Stop'
# Run from the NeuroFusion-AI project root after activating .venv.
if (-not (Test-Path '.venv\Scripts\python.exe')) {
    throw "Virtual environment not found. Run setup_and_run.ps1 first, then activate .venv."
}
& .\.venv\Scripts\python.exe -m pip install -r requirements-violence.txt
& .\.venv\Scripts\python.exe -m tools.download_violence_model --model 'HappyGook/videomae-violence-detector' --out 'models/violence'
if ($LASTEXITCODE -ne 0) { throw "Model download failed. Check internet access and model repository availability." }
$env:NF_ACTION_MODEL_ID = (Resolve-Path 'models/violence').Path
$env:NF_ACTION_LOCAL_FILES_ONLY = 'true'
$env:NF_ACTION_DEVICE = 'auto'
$env:NF_ACTION_CLIP_LENGTH = '16'
$env:NF_FUS_W_ACTION = '0.15'
Write-Host "Violence model configured for this PowerShell session."
Write-Host "Start dashboard with: python -m streamlit run dashboard/app.py"
