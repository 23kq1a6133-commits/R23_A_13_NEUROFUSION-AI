"""Refresh rates for the slower dashboard panels (the live video has its own selector)."""
import os


def _f(name, default, lo=0.5, hi=30.0):
    try:
        return min(max(float(os.environ.get(name, default)), lo), hi)
    except ValueError:
        return default


PANEL_REFRESH_S = _f("NF_UI_PANEL_REFRESH_S", 1.5)   # detection / tracking / crowd / behaviour tables
FUSION_REFRESH_S = _f("NF_UI_FUSION_REFRESH_S", 2.0)

# Run pose estimation in its own thread so detection/video never wait for it.
POSE_ASYNC = os.environ.get("NF_BHV_ASYNC", "true").lower() in ("1", "true", "yes")
