"""Export stored fusion events as feature rows to label for ``tools.train_four_class``.

    python -m tools.export_training_csv data/users/<user-id>/neurofusion.db rows.csv

Every row gets an empty ``label`` column. Fill it in (normal / crowd / altercation / loud_only) after checking
the stored evidence or the original footage, and set ``group`` to a clip or session id. Only rows you label
are used for training. Rows come from the fusion_events and multimodal_evidence tables: no video or audio.
"""
from __future__ import annotations

import csv
import json
import sqlite3
import sys

from neurofusion.fusion.scene_classifier import FEATURES


def export(db_path: str, out_path: str) -> int:
    db = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    n = 0
    with open(out_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["event_id", "camera_id", "ts", *FEATURES, "label", "group"])
        for eid, cam, ts, expl in db.execute("SELECT event_id, camera_id, ts, explanation FROM fusion_events ORDER BY ts"):
            mods = {m: (av, sc, ev) for m, av, sc, ev in db.execute(
                "SELECT modality, available, score, evidence FROM multimodal_evidence WHERE event_id=?", (eid,))}

            def score(name):
                av, sc, _ = mods.get(name, (0, 0.0, ""))
                return round(float(sc or 0.0), 3) if av else 0.0

            factors = " ".join((json.loads(expl or "{}").get("contributing_factors") or [])).lower()
            audio_ev = str(mods.get("audio", (0, 0, ""))[2]).lower()
            w.writerow([eid, cam, ts, score("vision"), score("crowd"), score("behaviour"), score("audio"),
                        int("physical altercation" in factors),
                        int("classified as shout" in audio_ev or "classified as impact" in audio_ev), "", cam])
            n += 1
    return n


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    print(f"Exported {export(sys.argv[1], sys.argv[2])} rows to {sys.argv[2]}")
