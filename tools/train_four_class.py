"""Train the four-class scene model (normal / crowd / altercation / loud_only) from labelled feature rows.

    python -m tools.train_four_class data/labelled.csv --out models/four_class.joblib
    python -m tools.train_four_class --synthetic 800 --out models/smoke_test.joblib     # pipeline smoke test only

CSV columns: the six feature columns from ``neurofusion.fusion.SCENE_FEATURES``, ``label`` (one of the four
classes) and optionally ``group`` (video / location / session id). With ``group`` the train/test split keeps
every group on one side, so near-identical frames from one clip cannot leak into the test set.
Get rows from your own consented footage with ``python -m tools.export_training_csv`` and label them.

Reported metrics are on the held-out split only. ``--synthetic`` writes generated rows: its numbers say the
pipeline runs, NOT how accurate the model is on real scenes, and the saved file is marked ``synthetic``.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from neurofusion.fusion.scene_classifier import CLASSES, FEATURES, SceneClassifier, dump_metrics


def synthetic_rows(n: int, seed: int = 0):
    """Generated feature rows with the obvious class structure (smoke tests only)."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        label = CLASSES[i % 4]
        v, c, b, a, alt, snd = rng.uniform(0, 0.25, 4).tolist() + [0.0, 0.0]
        if label == "crowd":
            c, v = rng.uniform(0.5, 0.95), rng.uniform(0.3, 0.9)
        elif label == "altercation":
            b, alt, v = rng.uniform(0.6, 0.9), 1.0, rng.uniform(0.1, 0.4)
            a = rng.uniform(0.0, 0.7)
            snd = float(a > 0.5)
        elif label == "loud_only":
            a, snd = rng.uniform(0.5, 0.95), float(rng.random() < 0.6)
        rows.append({**dict(zip(FEATURES, (v, c, b, a, alt, snd))), "label": label, "group": f"synthetic-{i // 8}"})
    return rows


def read_csv(path: str):
    with open(path, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        raise SystemExit("CSV has no rows")
    missing = [c for c in (*FEATURES, "label") if c not in rows[0]]
    if missing:
        raise SystemExit(f"CSV is missing columns: {', '.join(missing)}")
    bad = sorted({r["label"] for r in rows} - set(CLASSES))
    if bad:
        raise SystemExit(f"Unknown labels {bad}; use only {list(CLASSES)}")
    return rows


def train(rows, model="logreg", test_size=0.25, seed=0, synthetic=False, source="synthetic"):
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import classification_report, confusion_matrix
    from sklearn.model_selection import GroupShuffleSplit, train_test_split

    x = np.array([[float(r[f]) for f in FEATURES] for r in rows])
    y = np.array([r["label"] for r in rows])
    groups = np.array([r.get("group") or "" for r in rows])
    if len({*y}) < 2:
        raise SystemExit("Need at least two classes in the data")
    if groups.any():
        tr, te = next(GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed).split(x, y, groups))
    else:
        tr, te = train_test_split(np.arange(len(y)), test_size=test_size, random_state=seed, stratify=y)
    est = (RandomForestClassifier(n_estimators=200, random_state=seed, class_weight="balanced") if model == "forest"
           else LogisticRegression(max_iter=2000, class_weight="balanced"))
    est.fit(x[tr], y[tr])
    pred = est.predict(x[te])
    labels = [c for c in CLASSES if c in set(y)]
    report = classification_report(y[te], pred, labels=labels, output_dict=True, zero_division=0)
    metrics = {
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model": model, "synthetic": synthetic, "source": source,
        "n_rows": int(len(y)), "n_train": int(len(tr)), "n_test": int(len(te)),
        "split": "grouped" if groups.any() else "stratified random",
        "classes": labels, "per_class": {k: {m: round(float(v), 3) for m, v in report[k].items()} for k in labels},
        "accuracy": round(float(report["accuracy"]), 3),
        "macro_f1": round(float(report["macro avg"]["f1-score"]), 3),
        "confusion_matrix": confusion_matrix(y[te], pred, labels=labels).tolist(),
        "rows_sha256": hashlib.sha256(repr([[r[f] for f in FEATURES] + [r["label"]] for r in rows]).encode()).hexdigest()[:16],
    }
    est.fit(x, y)  # final model uses every row; the metrics above are from the held-out split
    return SceneClassifier(est, est.classes_, FEATURES, metrics), metrics


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv", nargs="?", help="labelled feature rows")
    ap.add_argument("--out", default="models/four_class.joblib")
    ap.add_argument("--model", choices=("logreg", "forest"), default="logreg")
    ap.add_argument("--test-size", type=float, default=0.25)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--synthetic", type=int, metavar="N", help="train on N generated rows (pipeline smoke test)")
    a = ap.parse_args(argv)
    if a.synthetic:
        rows, synth, src = synthetic_rows(a.synthetic, a.seed), True, "synthetic"
        print("WARNING: synthetic data - these metrics only show that the pipeline runs, not real-world accuracy.", file=sys.stderr)
    elif a.csv:
        rows, synth, src = read_csv(a.csv), False, Path(a.csv).name
    else:
        ap.error("give a CSV file or --synthetic N")
    clf, metrics = train(rows, a.model, a.test_size, a.seed, synth, src)
    clf.save(a.out)
    dump_metrics(Path(a.out).with_suffix(".metrics.json"), metrics)
    print(f"Saved {a.out}  (held-out accuracy {metrics['accuracy']}, macro-F1 {metrics['macro_f1']}, n_test {metrics['n_test']})")
    for c in metrics["classes"]:
        m = metrics["per_class"][c]
        print(f"  {c:12s} precision {m['precision']:.3f}  recall {m['recall']:.3f}  F1 {m['f1-score']:.3f}  n {int(m['support'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
