@echo off
setlocal
cd /d "%~dp0"
set "PYTHONPATH=%CD%;%PYTHONPATH%"
if not exist ".venv\Scripts\python.exe" (
  echo [NeuroFusion-AI] Python environment not found.
  echo Run setup_project.bat first.
  pause
  exit /b 1
)
".venv\Scripts\python.exe" -c "import dashboard, dashboard.auto; print('Dashboard package imports: OK')"
if errorlevel 1 (
  echo [ERROR] Dashboard imports failed. Confirm this is the project root and reinstall requirements.
  pause
  exit /b 1
)
echo Starting NeuroFusion-AI dashboard...
echo Your browser will open the sign-in page. Create an account if this is your first run.
".venv\Scripts\python.exe" -m streamlit run "%CD%\dashboard\app.py"
endlocal
