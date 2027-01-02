$ErrorActionPreference = "Stop"
Set-Location -LiteralPath $PSScriptRoot
$env:PYTHONPATH = "$PSScriptRoot;$env:PYTHONPATH"
$Python = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $Python)) { throw "Virtual environment not found. Run .\setup_project.bat first." }
& $Python -c "import dashboard, dashboard.auto; print('Dashboard package imports: OK')"
if ($LASTEXITCODE -ne 0) { throw "Dashboard import check failed. See README troubleshooting." }
& $Python -m streamlit run (Join-Path $PSScriptRoot "dashboard\app.py")
