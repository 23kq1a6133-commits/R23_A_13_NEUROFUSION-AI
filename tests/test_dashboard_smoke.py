"""Starts the real dashboard script with Streamlit's headless test runner."""
from pathlib import Path

import pytest

pytest.importorskip("streamlit.testing.v1")
from streamlit.testing.v1 import AppTest  # noqa: E402

APP = str(Path(__file__).resolve().parents[1] / "dashboard" / "console.py")
SECRET_URL = "rtsp://admin:S3cretPass@127.0.0.1:1/live"


def visible_text(app) -> str:
    """Everything the dashboard renders as text (the password box itself is excluded)."""
    groups = (app.markdown, app.error, app.warning, app.success, app.info, app.caption, app.text, app.code)
    return " ".join(str(el.value) for group in groups for el in group)


@pytest.fixture
def app(monkeypatch, tmp_path):
    monkeypatch.setenv("NEUROFUSION_LOG_FILE", str(tmp_path / "dash.log"))
    monkeypatch.setenv("NEUROFUSION_CAMERA_OPEN_TIMEOUT_S", "2")
    monkeypatch.setenv("NEUROFUSION_RTSP_URL", "")
    return AppTest.from_file(APP, default_timeout=30)


def test_dashboard_starts_without_exceptions(app):
    app.run()
    assert not app.exception
    assert [b.label for b in app.button if b.label in ("Connect", "Disconnect")] == ["Connect", "Disconnect"]


def test_http_smartphone_url_is_accepted_and_credentials_are_hidden(app):
    app.run()
    app.text_input(key="rtsp_url").set_value("http://admin:S3cretPass@host/x").run()
    app.button(key="cam_connect").click().run()
    assert not app.exception
    assert app.error, "the unreachable test host should report a connection failure"
    everything = visible_text(app)
    assert "RTSP URL must start" not in everything
    assert "S3cretPass" not in everything
    assert "admin:" not in everything


def test_connection_failure_is_shown_and_credentials_stay_hidden(app):
    app.run()
    app.text_input(key="rtsp_url").set_value(SECRET_URL).run()
    app.button(key="cam_connect").click().run()
    assert not app.exception
    assert app.error, "a failed connection must be reported to the user"
    everything = visible_text(app)
    assert "S3cretPass" not in everything and "admin:" not in everything
    assert "127.0.0.1" in everything  # host is fine to show, credentials are not


def test_audio_unavailable_does_not_break_dashboard(app):
    app.run()
    assert not app.exception
    app.button(key="audio_start").click().run()
    assert not app.exception
