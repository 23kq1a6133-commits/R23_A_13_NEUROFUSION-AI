"""Quick local environment and project-layout diagnostic for NeuroFusion-AI."""
from __future__ import annotations
import importlib.util
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
print(f"Python: {sys.version.split()[0]}")
print(f"Project root: {ROOT}")
print(f"Working directory: {Path.cwd()}")
checks = {"dashboard.auto": "dashboard.auto", "streamlit": "streamlit", "cv2": "cv2", "numpy": "numpy", "ultralytics": "ultralytics", "torch": "torch", "sounddevice": "sounddevice", "argon2": "argon2", "email_validator": "email_validator"}
failed = False
for label, module in checks.items():
    ok = importlib.util.find_spec(module) is not None
    print(f"{'OK' if ok else 'MISSING'}  {label}")
    failed |= not ok
for weight in ("yolo26n.pt", "yolo26n-pose.pt"):
    ok = (ROOT / weight).is_file()
    print(f"{'OK' if ok else 'MISSING'}  {weight}")
try:
    import dashboard.auto  # noqa: F401
    print("OK  dashboard.auto import")
except Exception as exc:
    failed = True
    print(f"FAIL dashboard.auto import: {type(exc).__name__}: {exc}")
print("Result: CHECK FAILED" if failed else "Result: BASIC CHECKS PASSED")
sys.exit(1 if failed else 0)
