@echo off
setlocal
cd /d "%~dp0"
where py >nul 2>nul || (echo Install Python 3.12 first. & pause & exit /b 1)
py -3.12 -m venv .venv
if errorlevel 1 (echo Could not create virtual environment. & pause & exit /b 1)
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install -r requirements.txt
if errorlevel 1 (echo Dependency installation failed. & pause & exit /b 1)
if not exist .env copy .env.example .env >nul
echo Setup complete. Run run_project.bat to start NeuroFusion-AI.
pause
