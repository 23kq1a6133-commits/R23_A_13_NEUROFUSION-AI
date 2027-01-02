import csv
import json

import cv2

from tests.test_interaction import _fight, _pair, _people
from tools.evaluate_altercation import compute_metrics, main, score_clip, video_frames, wilson


def R(label, events, dur=60.0, first=None):
    return {"label": label, "events": events, "duration_s": dur, "first_event_s": first}


def test_metrics_confusion_and_rates():
    m = compute_metrics([R(1, 1, first=2.0), R(1, 0), R(0, 0, 3600), R(0, 2, 3600)])
    assert m["confusion"] == {"tp": 1, "fp": 1, "fn": 1, "tn": 1}
    assert m["precision"] == m["recall"] == m["f1"] == 0.5
    assert m["false_alerts_per_hour_normal_footage"] == 1.0 and m["median_time_to_first_alert_s"] == 2.0


def test_metrics_handle_missing_classes_and_wilson_interval_is_wide_for_small_n():
    m = compute_metrics([R(0, 0)])
    assert m["precision"] is None and m["recall"] is None and m["f1"] is None
    lo, hi = wilson(3, 3)
    assert lo < 0.5 and hi == 1.0  # 3/3 correct is NOT evidence of 100% accuracy
    assert wilson(0, 0) is None


def test_score_clip_separates_a_struggle_from_a_still_pair():
    frames = lambda gen: ((i / 8, gen(i)) for i in range(48))  # noqa: E731
    fight = score_clip(frames(_fight), lambda f, t: _pair())
    calm = score_clip(frames(lambda i: _people()), lambda f, t: _pair())
    assert fight["events"] == 1 and fight["first_event_s"] is not None and calm["events"] == 0


def test_cli_end_to_end_with_real_video_files(tmp_path, monkeypatch):
    import tools.evaluate_altercation as ev
    for name, gen in (("fight.avi", _fight), ("calm.avi", lambda i: _people())):
        vw = cv2.VideoWriter(str(tmp_path / name), cv2.VideoWriter_fourcc(*"MJPG"), 8, (640, 480))
        for i in range(48):
            vw.write(gen(i))
        vw.release()
    # Some OpenCV/FFmpeg builds report the final MJPG frame as undecodable.
    # The reader must return every frame that the backend can actually decode.
    decoded = list(video_frames(tmp_path / "calm.avi", 8))
    assert 46 <= len(decoded) <= 48
    assert decoded[0][0] == 0.0
    with open(tmp_path / "m.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerows([["path", "label"], ["fight.avi", 1], ["calm.avi", 0]])
    monkeypatch.setattr(ev, "yolo_tracks", lambda model: (lambda frame, t: _pair()))  # stand-in for YOLO
    out = tmp_path / "report.json"
    main([str(tmp_path / "m.csv"), "--json", str(out)])
    metrics = json.loads(out.read_text())["metrics"]
    assert metrics["confusion"]["tp"] == 1 and metrics["confusion"]["tn"] == 1
