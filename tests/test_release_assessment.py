from pathlib import Path

from tools.assess_release import build_assessment, render_markdown


def test_release_assessment_reports_unverified_capabilities(tmp_path):
    (tmp_path / "yolo26n.pt").write_bytes(b"x" * 1_100_000)
    (tmp_path / "yolo26n-pose.pt").write_bytes(b"x" * 1_100_000)
    (tmp_path / "mobile-starter" / "app" / "src" / "main").mkdir(parents=True)
    (tmp_path / "data" / "violence").mkdir(parents=True)
    (tmp_path / "data" / "violence" / "labels_template.csv").write_text("path,label\n")

    report = build_assessment(tmp_path, env={"NF_API_HOST": "127.0.0.1"})
    statuses = {row["area"]: row["status"] for row in report["checks"]}

    assert report["version"] == "2.0.0"
    assert statuses["Bundled weights: yolo26n.pt"] == "PRESENT"
    assert statuses["Custom violence/action model"] == "NOT PROVIDED"
    assert statuses["Labelled violence dataset"] == "NOT PROVIDED"
    assert statuses["Android application package"] == "STARTER ONLY"
    assert statuses["Multi-camera orchestration"] == "NOT VALIDATED"
    assert statuses["Real-world model accuracy"] == "NOT MEASURED"


def test_assessment_markdown_contains_clear_notice():
    report = build_assessment(env={"NF_API_HOST": "127.0.0.1"})
    markdown = render_markdown(report)
    assert "not a certification or AI accuracy benchmark" in markdown
    assert "NOT MEASURED" in markdown
    assert "Human review" in markdown
