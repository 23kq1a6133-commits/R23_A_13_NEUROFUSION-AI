# Version 2 laptop-profile validation note

Date: 2026-12-20

## Environment used for this packaging check

- Runtime: Python 3.13.5 on Linux (packaging/test environment, not the target Windows laptop).
- Project target: Python 3.12.
- Target user hardware profile: 8 GB RAM, Intel Iris Xe integrated graphics; no dedicated NVIDIA GPU was identified from the supplied screenshot.

## Checks performed

- ZIP input integrity: passed.
- Python source syntax: 118 Python files parsed successfully; 0 syntax errors.
- Automated tests: 347 passed, 1 skipped, 0 failed in the packaging environment.
- Skipped test: Streamlit dashboard smoke test, because `streamlit.testing.v1` was not installed in this packaging environment.

## Laptop profile added

- `LAPTOP_8GB_SETUP.md`
- `setup_laptop_8gb.ps1`
- README quick-start reference

The launcher uses conservative CPU-first settings: one webcam, 640-pixel maximum frame width, 320-pixel detector input, reduced AI frame rate, two Torch threads, and pose/tracking disabled initially.

## Limitations that remain

This packaging check does not validate live webcam access on the user's laptop, install dependencies on Windows, benchmark Intel Iris Xe inference, or verify model accuracy. A custom-trained violence classifier, validated weapon/panic models, production multi-camera orchestration, and a complete signed Android application are not included. The system is an academic/demo prototype; human review is required for alerts.
