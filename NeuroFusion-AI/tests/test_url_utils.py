import pytest
from conftest import RTSP_URL

from neurofusion.camera_sources.url_utils import extract_credentials, mask_rtsp_url, redact_text, validate_rtsp_url
from neurofusion.exceptions import CameraConfigError


@pytest.mark.parametrize("url", [
    "rtsp://192.168.1.5/stream", "rtsp://u:p@cam.local:554/a?b=c", "RTSP://10.0.0.2:8554/x", "rtsps://h/x",
])
def test_valid_urls_accepted(url):
    assert validate_rtsp_url(url) == url


@pytest.mark.parametrize("url", [
    "", "   ", None, 123, "http://192.168.1.5/x", "192.168.1.5/stream", "rtsp://", "rtsp:///path",
    "rtsp://host:notaport/x", "rtsp://host:99999/x", "rtsp://ho st/x", "rtsp://" + "a" * 3000,
])
def test_invalid_urls_rejected(url):
    with pytest.raises(CameraConfigError):
        validate_rtsp_url(url)


def test_validation_errors_never_echo_the_url():
    for bad in ("rtsp://admin:S3cretPass@host:notaport/x", "http://admin:S3cretPass@host/x"):
        with pytest.raises(CameraConfigError) as err:
            validate_rtsp_url(bad)
        assert "S3cretPass" not in str(err.value) and "admin" not in str(err.value)


def test_mask_hides_credentials_path_and_query():
    masked = mask_rtsp_url(RTSP_URL)
    assert masked == "rtsp://192.168.1.64:554/..."
    assert "admin" not in masked and "S3cretPass" not in masked and "Channels" not in masked
    assert mask_rtsp_url("rtsp://h:554/x?token=abc") == "rtsp://h:554/..."
    assert mask_rtsp_url("rtsp://192.168.1.5") == "rtsp://192.168.1.5"


def test_mask_handles_awkward_passwords():
    # unencoded '/' and '@' inside the password must not leak the user name
    assert mask_rtsp_url("rtsp://admin:pa/ss@wo@rd@10.0.0.1:554/live") == "rtsp://10.0.0.1:554/..."


@pytest.mark.parametrize("bad", ["not a url", None, "http://x/y", "rtsp://"])
def test_mask_invalid_input(bad):
    assert mask_rtsp_url(bad) == "<invalid RTSP URL>"


def test_redact_text_masks_urls_inside_messages():
    text = f"Could not open {RTSP_URL}, retrying. Also see http://user:pw12@site.com/a?k=v."
    out = redact_text(text)
    assert "S3cretPass" not in out and "admin" not in out and "pw12" not in out and "k=v" not in out
    assert "192.168.1.64" in out and out.endswith(".")


def test_redact_text_replaces_known_secrets():
    assert redact_text("bad password S3cretPass", extract_credentials(RTSP_URL)) == "bad password ***"


def test_extract_credentials():
    secrets = extract_credentials(RTSP_URL)
    assert "S3cretPass" in secrets and "admin" in secrets
    assert extract_credentials("rtsp://192.168.1.5/x") == ()


from neurofusion.camera_sources.url_utils import (
    mask_stream_url, validate_http_url, validate_smartphone_url,
)


@pytest.mark.parametrize("url", [
    "http://192.168.1.5:8080/video",
    "https://phone.local/live",
    "HTTP://10.0.0.2:8080/stream",
])
def test_http_camera_urls_are_valid(url):
    assert validate_http_url(url) == url
    assert validate_smartphone_url(url) == url


@pytest.mark.parametrize("url", [
    "", "ftp://host/video", "http://", "http://host:notaport/video",
    "http://host/a b", "http://" + "a" * 3000,
])
def test_invalid_http_camera_urls_are_rejected(url):
    with pytest.raises(CameraConfigError):
        validate_http_url(url)


def test_http_mask_hides_credentials_path_and_query():
    url = "http://admin:SecretPass@192.168.1.20:8080/video?token=private"
    masked = mask_stream_url(url)
    assert masked == "http://192.168.1.20:8080/..."
    for secret in ("admin", "SecretPass", "video", "private"):
        assert secret not in masked


def test_stream_mask_keeps_rtsp_compatibility():
    assert mask_stream_url("rtsp://admin:pass@host:554/live") == "rtsp://host:554/..."


def test_smartphone_validator_still_accepts_rtsp():
    assert validate_smartphone_url("rtsp://host:554/live") == "rtsp://host:554/live"
