"""Find out WHY nothing is detected. Run this on the machine that has the problem:

    python -m tools.diagnose --camera 0                     # grab a webcam frame (stand in view!)
    python -m tools.diagnose --image photo.jpg               # a photo with at least one person
    python -m tools.diagnose --video clip.mp4                # also explains the altercation check, second by second

It checks, in order: packages and model files -> model loading -> person detection at several
confidence/size settings -> tracking (ByteTrack) -> (with --video) the altercation rules.
The last section prints what looks wrong and what to change. It uses the project's own code paths.
"""
import argparse
import importlib
import platform
import sys
import time
from pathlib import Path

import cv2

from neurofusion.behaviour.interaction import InteractionConfig, InteractionDetector
from neurofusion.tracking import TrackManager
from neurofusion.vision import DetectionConfig, ModelHolder, PersonDetector

ROOT = Path(__file__).resolve().parents[1]
OK, WARN, FAIL = "OK  ", "WARN", "FAIL"


def check_environment(root=ROOT):
    """[(status, name, detail)] for Python, packages and the model files."""
    rows = [(OK if sys.version_info[:2] == (3, 12) else WARN, "python", f"{platform.python_version()} (project targets 3.12)")]
    for mod in ("cv2", "numpy", "ultralytics", "torch", "lap", "streamlit", "fastapi"):
        try:
            m = importlib.import_module(mod)
            rows.append((OK, mod, getattr(m, "__version__", "installed")))
        except Exception as exc:  # noqa: BLE001 - report any import failure
            note = " -> ByteTrack cannot run; run: pip install lap" if mod == "lap" else " -> pip install -r requirements.txt"
            rows.append((FAIL if mod in ("ultralytics", "torch", "cv2") else WARN, mod, f"{type(exc).__name__}: {exc}{note}"))
    try:
        v = tuple(int(x) for x in importlib.import_module("ultralytics").__version__.split(".")[:2])
        if v < (8, 4):
            rows.append((FAIL, "ultralytics version", "YOLO26 weights need ultralytics >= 8.4.0: pip install -U ultralytics"))
    except Exception:  # noqa: BLE001
        pass
    for f in ("yolo26n.pt", "yolo26n-pose.pt"):
        p = Path(root) / f
        size = p.stat().st_size if p.exists() else 0
        rows.append((OK if size > 1_000_000 else FAIL, f, f"{size / 1e6:.1f} MB" if size else "missing or empty - weights must be in the project root"))
    return rows


def sensitivity(model, frame, confs=(0.40, 0.25), sizes=(416, 640)):
    """Person counts for several confidence/size settings, using the project's detector (no tracking)."""
    out = []
    for size in sizes:
        for conf in confs:
            holder = ModelHolder(DetectionConfig(confidence=conf, image_size=size, tracking=False), lambda _p: model)
            holder.load()
            t0 = time.perf_counter()
            n = PersonDetector(holder).detect(frame).person_count
            out.append({"confidence": conf, "image_size": size, "persons": n, "ms": round((time.perf_counter() - t0) * 1000)})
    return out


def explain_video(frames, tracks_for, config=None, every_s=1.0):
    """Runs the altercation check and returns ([(t, explanation)], events) - shows which rule blocks alerts."""
    det, lines, last, events = InteractionDetector(config or InteractionConfig.from_env()), [], -1e9, []
    for t, frame in frames:
        events += det.update(frame, tracks_for(frame, t), "diag", t)
        if t - last >= every_s:
            lines.append((round(t, 1), det.explain()))
            last = t
    return lines, events


def _load_frame(args):
    if args.image:
        img = cv2.imread(args.image)
        if img is None:
            sys.exit(f"cannot read image: {args.image}")
        return img
    if args.camera is not None:
        cap = cv2.VideoCapture(args.camera)
        frame = None
        for _ in range(15):  # let auto-exposure settle
            ok, f = cap.read()
            frame = f if ok else frame
        cap.release()
        if frame is None:
            sys.exit(f"cannot read from camera {args.camera} (close other apps using it, try another index)")
        return frame
    if args.video:
        cap = cv2.VideoCapture(args.video)
        ok, frame = cap.read()
        cap.release()
        if not ok:
            sys.exit(f"cannot read video: {args.video}")
        return frame
    sys.exit("give one of --camera N, --image FILE or --video FILE")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--camera", type=int)
    ap.add_argument("--image")
    ap.add_argument("--video")
    ap.add_argument("--fps", type=float, default=8.0)
    args = ap.parse_args(argv)
    problems, advice = [], []

    print("== 1. Environment")
    for status, name, detail in check_environment():
        print(f"  [{status}] {name}: {detail}")
        if status == FAIL:
            problems.append(f"{name}: {detail}")
    frame = _load_frame(args)
    print(f"\n== 2. Input frame: {frame.shape[1]}x{frame.shape[0]}, mean brightness {frame.mean():.0f}/255")
    if frame.mean() < 40:
        advice.append("The frame is very dark - person detection needs decent light.")

    print("\n== 3. Loading the person model")
    cfg = DetectionConfig.from_env()
    holder = ModelHolder(cfg)
    try:
        t0 = time.perf_counter()
        model = holder.load()
        print(f"  [OK  ] {cfg.model} loaded in {time.perf_counter() - t0:.1f}s")
    except RuntimeError as exc:
        print(f"  [FAIL] {exc}")
        problems.append(str(exc))
        return _summary(problems, advice)

    print("\n== 4. Person detection at different settings (your .env uses "
          f"confidence {cfg.confidence}, size {cfg.image_size})")
    rows = sensitivity(model, frame)
    for r in rows:
        print(f"  confidence {r['confidence']:.2f}  size {r['image_size']}: {r['persons']} person(s)  ({r['ms']} ms)")
    mine = next((r["persons"] for r in rows if r["confidence"] == cfg.confidence and r["image_size"] == cfg.image_size), None)
    best = max(rows, key=lambda r: r["persons"])
    if best["persons"] == 0:
        advice.append("No person found at ANY setting: the frame may contain no clear person (too far, too dark, cropped, "
                      "or pointing at the wrong camera). Stand 1-3 m from the camera in good light and retry.")
    elif mine is not None and best["persons"] > mine:
        advice.append(f"Your settings are too strict for this view ({mine} found vs {best['persons']}). Set in .env: "
                      f"NF_DET_CONFIDENCE={best['confidence']}  NF_DET_IMAGE_SIZE={best['image_size']} (slower, finds more).")

    print("\n== 5. Tracking (needed by crowd analytics, pose and the altercation check)")
    det = PersonDetector(ModelHolder(cfg, lambda _p: model))
    det.holder.load()
    res = [det.detect(frame) for _ in range(3)]
    ids = [d.track_id for d in res[-1].detections]
    print(f"  mode: {det.tracker_mode}   IDs on last frame: {ids}")
    if det.tracking_error:
        print(f"  [WARN] {det.tracking_error}")
        advice.append("ByteTrack is not working, so a simple built-in tracker is used. Fix: pip install lap, then restart.")
    elif res[-1].person_count and not any(i is not None for i in ids):
        advice.append("People were detected but got no track IDs: crowd analytics and the altercation check cannot work.")

    if args.video:
        print("\n== 6. Altercation check on your clip (what it is doing each second)")
        from tools.evaluate_altercation import video_frames
        tm = TrackManager()
        det_v = PersonDetector(ModelHolder(cfg, lambda _p: model))
        det_v.holder.load()

        def tracks_for(f, t):
            tm.update(det_v.detect(f, timestamp=t))
            return tm.snapshot()["tracks"]
        lines, events = explain_video(video_frames(args.video, args.fps), tracks_for, every_s=1.0)
        for t, text in lines:
            print(f"  t={t:5.1f}s  {text}")
        print(f"  -> {len(events)} possible-altercation event(s)")
        if not events:
            advice.append("No altercation event on this clip. The per-second lines above show which rule blocked it "
                          "(not close enough / motion too low / scene ignored). Lower NF_INT_MOTION_THR (e.g. 0.06) or raise "
                          "NF_INT_CLOSE_RATIO (e.g. 1.0) for close-up webcam demos - expect more false alarms. "
                          "This is a rule check, not a violence model: it cannot recognise a fight, only close, fast movement.")
    return _summary(problems, advice)


def _summary(problems, advice):
    print("\n== Summary")
    if not problems and not advice:
        print("  Nothing obviously wrong found by these checks.")
    for p in problems:
        print(f"  PROBLEM: {p}")
    for a in advice:
        print(f"  ADVICE : {a}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
