"""Measure the altercation detector on YOUR labelled clips (the only honest source of accuracy numbers).

Manifest CSV (header required):  path,label[,note]      label: 1 = altercation present, 0 = normal activity
Usage:   python -m tools.evaluate_altercation manifest.csv [--model yolo26n.pt] [--fps 8] [--json out.json]

Use consented, representative clips, include hard negatives (sport, dancing, hugging, crowds, shaky or dim
cameras), and split train/validation by source video or location. Reports clip-level precision / recall / F1,
a confusion matrix, 95% Wilson intervals (small samples give wide intervals - read them), false alerts per hour
of normal footage, and time-to-first-alert on positive clips.

The metric and clip-scoring functions are unit-tested. The YOLO tracking front end (`yolo_tracks`) needs
`ultralytics` and the model weights and has NOT been exercised in CI.
"""
import argparse
import csv
import json
import math
import sys
from pathlib import Path

import cv2

from neurofusion.behaviour.interaction import InteractionConfig, InteractionDetector


def wilson(k, n, z=1.96):
    """95% Wilson score interval for a proportion k/n (None when n == 0)."""
    if n == 0:
        return None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return round(max(0.0, c - h), 3), round(min(1.0, c + h), 3)


def compute_metrics(results):
    """results: iterable of dicts {label:0/1, events:int, duration_s:float, first_event_s:float|None}."""
    tp = fp = fn = tn = 0
    neg_alerts, neg_seconds, latencies = 0, 0.0, []
    for r in results:
        pred = r["events"] > 0
        if r["label"] and pred:
            tp += 1
            if r.get("first_event_s") is not None:
                latencies.append(r["first_event_s"])
        elif r["label"]:
            fn += 1
        elif pred:
            fp += 1
        else:
            tn += 1
        if not r["label"]:
            neg_alerts += r["events"]
            neg_seconds += r["duration_s"]
    prec = tp / (tp + fp) if tp + fp else None
    rec = tp / (tp + fn) if tp + fn else None
    f1 = 2 * prec * rec / (prec + rec) if prec and rec else (0.0 if prec is not None and rec is not None else None)
    rnd = lambda v: None if v is None else round(v, 3)  # noqa: E731
    return {"clips": tp + fp + fn + tn, "confusion": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
            "precision": rnd(prec), "precision_ci95": wilson(tp, tp + fp),
            "recall": rnd(rec), "recall_ci95": wilson(tp, tp + fn),
            "f1": rnd(f1),
            "false_alerts_per_hour_normal_footage": round(neg_alerts / (neg_seconds / 3600), 2) if neg_seconds else None,
            "median_time_to_first_alert_s": round(sorted(latencies)[len(latencies) // 2], 2) if latencies else None}


def score_clip(frames, tracks_for, config=None):
    """frames: iterable of (timestamp_s, BGR frame). tracks_for(frame, t) -> list of track dicts.
    Returns {events, duration_s, first_event_s} for one clip using a fresh detector."""
    det, events, first, last = InteractionDetector(config or InteractionConfig()), 0, None, 0.0
    t0 = None
    for t, frame in frames:
        t0 = t if t0 is None else t0
        last = t
        new = det.update(frame, tracks_for(frame, t), "eval", t)
        if new:
            events += len(new)
            first = first if first is not None else round(t - t0, 2)
    return {"events": events, "duration_s": round(last - (t0 or 0.0), 2), "first_event_s": first,
            "suppressed": dict(det.suppressed)}


def video_frames(path, fps=8.0):
    """Yields (timestamp_s, frame) sampled at ~fps from a video file."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise OSError(f"cannot open video: {path}")
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step, i = max(1, round(src_fps / fps)), 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            if i % step == 0:
                yield i / src_fps, frame
            i += 1
    finally:
        cap.release()


def yolo_tracks(model_path):
    """Tracker front end using the project's person model + ByteTrack. Needs `ultralytics` (not run in CI)."""
    from ultralytics import YOLO
    model = YOLO(model_path)

    def tracks_for(frame, _t):
        res = model.track(frame, persist=True, classes=[0], tracker="bytetrack.yaml", imgsz=416, verbose=False)[0]
        if res.boxes is None or res.boxes.id is None:
            return []
        return [{"track_id": int(i), "status": "active", "bbox": tuple(float(v) for v in b)}
                for i, b in zip(res.boxes.id.tolist(), res.boxes.xyxy.tolist())]
    return tracks_for


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("manifest")
    ap.add_argument("--model", default="yolo26n.pt")
    ap.add_argument("--fps", type=float, default=8.0)
    ap.add_argument("--json", help="write the full report here")
    args = ap.parse_args(argv)
    base, rows = Path(args.manifest).parent, []
    with open(args.manifest, newline="") as fh:
        for r in csv.DictReader(fh):
            rows.append((base / r["path"], int(r["label"])))
    if not rows:
        sys.exit("manifest is empty")
    results = []
    for path, label in rows:
        tracks_for = yolo_tracks(args.model)  # fresh tracker per clip so IDs never leak between clips
        res = score_clip(video_frames(path, args.fps), tracks_for)
        results.append({"path": str(path), "label": label, **res})
        print(f"{'POS' if label else 'neg'}  events={res['events']:<3} first={res['first_event_s']}  {path.name}")
    report = {"metrics": compute_metrics(results), "clips": results, "fps": args.fps}
    print(json.dumps(report["metrics"], indent=2))
    if args.json:
        Path(args.json).write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
