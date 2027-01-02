import csv

import pytest

pytest.importorskip("sklearn")
pytest.importorskip("joblib")

from neurofusion.fusion import SCENE_CLASSES, SCENE_FEATURES, FusionConfig, FusionEngine, SceneClassifier, features_from_output  # noqa: E402
from tests.test_fusion import T, audio, crowd, src, vision  # noqa: E402
from tools import export_training_csv, train_four_class  # noqa: E402


def test_features_follow_the_fusion_output():
    out = FusionEngine(FusionConfig()).analyze(src(vision(t=T), crowd(t=T), audio(0.0, T)), T)
    f = features_from_output(out)
    assert len(f) == len(SCENE_FEATURES) and all(isinstance(v, float) for v in f)
    assert features_from_output({}) == [0.0] * len(SCENE_FEATURES)


def test_training_pipeline_saves_loads_and_predicts(tmp_path):
    rows = train_four_class.synthetic_rows(400)
    clf, metrics = train_four_class.train(rows, synthetic=True)
    assert metrics["synthetic"] and metrics["split"] == "grouped" and set(metrics["classes"]) == set(SCENE_CLASSES)
    assert 0.0 <= metrics["accuracy"] <= 1.0 and len(metrics["confusion_matrix"]) == 4
    path = tmp_path / "m.joblib"
    clf.save(path)
    loaded = SceneClassifier.load(path)
    pred = loaded.predict({"modalities": {"behaviour": {"available": True, "score": 0.8}},
                           "explanation": {"contributing_factors": ["possible physical altercation (rule-based)"]}})
    assert pred["label"] == "altercation" and pred["synthetic_training_data"] is True
    assert abs(sum(pred["probabilities"].values()) - 1.0) < 0.02


def test_cli_end_to_end(tmp_path, capsys):
    out = tmp_path / "model.joblib"
    assert train_four_class.main(["--synthetic", "200", "--out", str(out)]) == 0
    assert out.exists() and out.with_suffix(".metrics.json").exists()
    assert "synthetic" in capsys.readouterr().err.lower()


def test_csv_validation(tmp_path):
    bad = tmp_path / "bad.csv"
    bad.write_text("vision_score,label\n0.1,normal\n")
    with pytest.raises(SystemExit):
        train_four_class.read_csv(str(bad))
    ok = tmp_path / "ok.csv"
    with open(ok, "w", newline="") as fh:
        w = csv.DictWriter(fh, [*SCENE_FEATURES, "label"])
        w.writeheader()
        w.writerow({**{f: 0 for f in SCENE_FEATURES}, "label": "fighting"})
    with pytest.raises(SystemExit):
        train_four_class.read_csv(str(ok))


def test_engine_adds_scene_class_but_never_changes_the_level(tmp_path):
    clf, _ = train_four_class.train(train_four_class.synthetic_rows(400), synthetic=True)
    path = tmp_path / "m.joblib"
    clf.save(path)
    s = src(vision(t=T), crowd(t=T), audio(0.0, T))
    plain = FusionEngine(FusionConfig()).analyze(s, T)
    with_model = FusionEngine(FusionConfig(scene_model_path=str(path))).analyze(s, T)
    assert plain["scene_class"] is None and with_model["scene_class"]["label"] in SCENE_CLASSES
    assert with_model["risk_level"] == plain["risk_level"] and with_model["fusion_score"] == plain["fusion_score"]
    assert any("Learned scene class" in x for x in with_model["explanation"]["inferred_risk"])


def test_missing_model_file_does_not_stop_fusion():
    out = FusionEngine(FusionConfig(scene_model_path="does/not/exist.joblib")).analyze(src(vision(t=T), crowd(t=T), audio(0.0, T)), T)
    assert out["scene_class"] is None and out["status"] == "ok"


def test_export_writes_unlabelled_rows(tmp_path):
    from neurofusion.fusion import EvidenceStore, FusionRunner
    db = tmp_path / "x.db"
    store = EvidenceStore(str(db))
    runner = FusionRunner(FusionConfig(), lambda: src(vision(t=T), crowd(t=T), audio(0.0, T)), store)
    runner.tick(now=T)
    n = export_training_csv.export(str(db), str(tmp_path / "rows.csv"))
    rows = list(csv.DictReader(open(tmp_path / "rows.csv")))
    assert n == len(rows) >= 1 and rows[0]["label"] == "" and set(SCENE_FEATURES) <= set(rows[0])
