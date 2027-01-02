"""Generate a transparent NeuroFusion AI release-readiness assessment.

Usage:
    python -m tools.assess_release
    python -m tools.assess_release --json reports/release_assessment.json
    python -m tools.assess_release --run-tests

The assessment checks files and local configuration. It does not claim to validate
model accuracy, camera operation, deployment security, or Android runtime behaviour.
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _check(name: str, status: str, detail: str, evidence: str = "") -> dict:
    return {"area": name, "status": status, "detail": detail, "evidence": evidence}


def build_assessment(root: Path = ROOT, env: dict[str, str] | None = None) -> dict:
    env = dict(os.environ if env is None else env)
    rows: list[dict] = []

    py_ok = sys.version_info[:2] == (3, 12)
    rows.append(_check(
        "Python runtime", "SUPPORTED" if py_ok else "OUTSIDE TARGET",
        f"Python {platform.python_version()} detected; this project targets Python 3.12." if not py_ok else "Python 3.12 target runtime detected.",
        platform.python_version(),
    ))

    # Runtime dependencies: installed is not the same as operational.
    for package in ("cv2", "numpy", "ultralytics", "torch", "lap", "streamlit", "fastapi", "uvicorn"):
        installed = importlib.util.find_spec(package) is not None
        rows.append(_check(
            f"Python dependency: {package}", "PRESENT" if installed else "MISSING",
            "Import package is discoverable in this Python environment." if installed else "Install project requirements in the active virtual environment.",
            package,
        ))

    # Bundled person/pose models.
    for filename, purpose in (("yolo26n.pt", "person detection"), ("yolo26n-pose.pt", "pose estimation")):
        path = root / filename
        good = path.is_file() and path.stat().st_size > 1_000_000
        rows.append(_check(
            f"Bundled weights: {filename}", "PRESENT" if good else "MISSING",
            f"Bundled model file for {purpose}." if good else f"Model file for {purpose} is missing or unexpectedly small.",
            str(path.relative_to(root)) if path.exists() else filename,
        ))

    # Research models and datasets are intentionally not represented as ready unless present.
    custom_candidates = [
        env.get("NF_ACTION_MODEL_PATH", ""),
        env.get("NF_FUS_SCENE_MODEL_PATH", ""),
        env.get("NF_ACTION_MODEL_ID", ""),
    ]
    configured_custom = [x for x in custom_candidates if x]
    custom_present = any(Path(x).expanduser().exists() for x in configured_custom if not x.startswith(("http://", "https://")))
    rows.append(_check(
        "Custom violence/action model", "CONFIGURED" if custom_present else "NOT PROVIDED",
        "A custom model path is configured and exists; its label order, licence and accuracy still require validation." if custom_present else "No custom-trained violence/action checkpoint is bundled or configured. Person/pose weights are not violence classifiers.",
        "; ".join(configured_custom) if configured_custom else "NF_ACTION_MODEL_PATH / NF_ACTION_MODEL_ID",
    ))

    labels = root / "data" / "violence" / "labels.csv"
    template = root / "data" / "violence" / "labels_template.csv"
    manifest_ok = False
    label_rows = 0
    if labels.is_file():
        try:
            with labels.open(newline="", encoding="utf-8") as handle:
                reader = csv.DictReader(handle)
                label_rows = sum(1 for _ in reader)
                manifest_ok = label_rows > 0
        except (OSError, csv.Error):
            pass
    rows.append(_check(
        "Labelled violence dataset", "PRESENT" if manifest_ok else "NOT PROVIDED",
        f"Found a labels manifest with {label_rows} rows. Verify annotations and source-level splits." if manifest_ok else "Only the CSV template is included; no labelled video dataset is bundled. Training and accuracy claims require consented labelled data.",
        str(labels.relative_to(root)) if labels.exists() else str(template.relative_to(root)),
    ))

    # Android source completeness.
    mobile = root / "mobile-starter"
    gradle_files = [mobile / "gradlew", mobile / "gradlew.bat", mobile / "settings.gradle", mobile / "settings.gradle.kts", mobile / "app" / "build.gradle", mobile / "app" / "build.gradle.kts"]
    gradle_ready = any(p.exists() for p in gradle_files) and (mobile / "app" / "src" / "main").exists()
    rows.append(_check(
        "Android application package", "PROJECT PRESENT" if gradle_ready else "STARTER ONLY",
        "Gradle project files are present; still build, test, sign and verify on supported devices." if gradle_ready else "Kotlin starter source only; no complete Gradle wrapper/project or signed APK is included.",
        "mobile-starter/",
    ))

    # Deployment assets.
    deploy_candidates = [root / "Dockerfile", root / "docker-compose.yml", root / "compose.yaml", root / "k8s"]
    deploy_present = any(p.exists() for p in deploy_candidates)
    rows.append(_check(
        "Deployment packaging", "PRESENT" if deploy_present else "NOT PROVIDED",
        "Deployment configuration exists but needs environment-specific security review." if deploy_present else "No production container/orchestration package is included; local Windows/Python setup is documented.",
        "Dockerfile / compose / k8s",
    ))

    # API security posture from environment (does not test remote exposure).
    host = env.get("NF_API_HOST", "127.0.0.1").strip()
    loopback = host in {"127.0.0.1", "localhost", "::1"}
    api_key = env.get("NF_API_KEY", "")
    anon = env.get("NF_API_ALLOW_ANON", "").lower() in {"1", "true", "yes"}
    if loopback and not anon:
        sec_status, sec_detail = "LOCAL DEVELOPMENT POSTURE", "API host is loopback and anonymous access is not explicitly enabled. Review runtime-generated key behaviour before use."
    elif not loopback and len(api_key) >= 16 and not anon:
        sec_status, sec_detail = "BASIC GATE CONFIGURED", "Non-loopback host has a 16+ character API key configured; this is still not per-user authorization or a substitute for HTTPS and a deployment security review."
    else:
        sec_status, sec_detail = "SECURITY ACTION REQUIRED", "Do not expose this API. Bind to loopback or configure a strong key, disable anonymous mode, restrict CORS and deploy behind HTTPS."
    rows.append(_check("API exposure configuration", sec_status, sec_detail, f"NF_API_HOST={host}; anonymous={anon}; API key configured={bool(api_key)}"))

    rows.extend([
        _check("Multi-camera orchestration", "NOT VALIDATED", "Camera source abstractions exist, but simultaneous independent camera processing and cross-camera identity continuity require a dedicated hardware/integration test.", "camera_sources/"),
        _check("Audio event recognition", "HEURISTIC / OPTIONAL MODEL", "Built-in sound event logic is heuristic; an optional external model adapter is not a validated emergency detector.", "neurofusion/audio/"),
        _check("Multimodal fusion", "IMPLEMENTED - NOT CALIBRATED", "Fusion combines available evidence, but risk scores are not calibrated probabilities and thresholds require validation per camera/site.", "neurofusion/fusion/"),
        _check("Specialist agents", "DETERMINISTIC ADVISORY", "Six specialist evidence agents and a supervisor summarize supplied outputs; they are not autonomous LLM agents and do not prove incidents.", "neurofusion/agents/"),
        _check("Real-world model accuracy", "NOT MEASURED", "No representative held-out labelled test set is bundled; precision, recall, F1, false alerts/hour and latency must be measured locally.", "reports/ evaluation protocol"),
        _check("Human review and privacy", "OPERATIONAL REQUIREMENT", "Use visible notice, lawful basis, access restrictions, minimal retention, deletion, audit and human review for consequential alerts.", "FINAL_RELEASE_ASSESSMENT.md"),
    ])

    return {
        "product": "NeuroFusion AI",
        "version": "2.0.0",
        "assessment_generated_at": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "overall_notice": "This is a local readiness inventory, not a certification or AI accuracy benchmark.",
        "checks": rows,
        "counts": {status: sum(1 for r in rows if r["status"] == status) for status in sorted({r["status"] for r in rows})},
    }


def render_markdown(report: dict) -> str:
    lines = [
        f"# NeuroFusion AI {report['version']} — Local Readiness Assessment",
        "",
        f"Generated: {report['assessment_generated_at']}",
        f"Runtime: Python {report['python']} on {report['platform']}",
        "",
        f"> **Notice:** {report['overall_notice']}",
        "",
        "| Area | Status | Assessment | Evidence |",
        "|---|---|---|---|",
    ]
    for row in report["checks"]:
        safe = lambda value: str(value).replace("|", "\\|").replace("\n", " ")
        lines.append(f"| {safe(row['area'])} | **{safe(row['status'])}** | {safe(row['detail'])} | `{safe(row['evidence'])}` |")
    if "automated_tests" in report:
        test = report["automated_tests"]
        lines += ["", "## Automated test run", "", f"- Result: **{'PASS' if test['passed'] else 'FAIL'}** (exit code {test['returncode']})", "", "```text", test.get("stdout", "").strip(), "```"]
    lines += ["", "## Interpretation", "", "- `PRESENT` means a file/package is available, not that its model is accurate or suitable.", "- `NOT PROVIDED`, `NOT VALIDATED`, and `NOT MEASURED` are explicit release gaps, not hidden assumptions.", "- Re-run this assessment on the target deployment machine after configuring models, datasets and cameras.", "- For any high-impact alert, a trained operator must review the underlying evidence.", ""]
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", default="reports/release_assessment.json", help="JSON report output path")
    parser.add_argument("--markdown", default="reports/release_assessment.md", help="Markdown report output path")
    parser.add_argument("--run-tests", action="store_true", help="also run the pytest suite and record its result")
    args = parser.parse_args(argv)
    report = build_assessment()
    if args.run_tests:
        result = subprocess.run([sys.executable, "-m", "pytest", "-q"], cwd=ROOT, text=True, capture_output=True)
        report["automated_tests"] = {"returncode": result.returncode, "passed": result.returncode == 0, "stdout": result.stdout[-12000:], "stderr": result.stderr[-4000:]}
    json_path, md_path = ROOT / args.json, ROOT / args.markdown
    json_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    md_path.write_text(render_markdown(report), encoding="utf-8")
    print(render_markdown(report))
    print(f"\nJSON report: {json_path.relative_to(ROOT)}")
    print(f"Markdown report: {md_path.relative_to(ROOT)}")
    if args.run_tests:
        print("Automated tests:", "PASS" if report["automated_tests"]["passed"] else "FAIL")
        return 0 if report["automated_tests"]["passed"] else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
