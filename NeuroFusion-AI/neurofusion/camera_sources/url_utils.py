"""RTSP URL validation and credential masking.

Design rule: nothing derived from an RTSP URL may reach a log line, an
exception message or the UI unless it went through :func:`mask_rtsp_url` or
:func:`redact_text`. Masked output keeps only ``scheme://host[:port]``; the
username, password, path and query string are all dropped because many
cameras embed tokens in the path or query.
"""
from __future__ import annotations

import re
from typing import Iterable
from urllib.parse import unquote, urlsplit

from neurofusion.exceptions import CameraConfigError

RTSP_SCHEMES = frozenset({"rtsp", "rtsps"})
MAX_URL_LENGTH = 2048
INVALID_URL_PLACEHOLDER = "<invalid RTSP URL>"

_URL_RE = re.compile(r"[A-Za-z][A-Za-z0-9+.\-]*://[^\s'\"<>]+")
_TRAILING_PUNCT = ".,;:)]}"


def validate_rtsp_url(url: object) -> str:
    """Return the stripped URL if it is a plausible RTSP URL.

    Raises :class:`CameraConfigError` with a message that never echoes the URL.
    """
    if not isinstance(url, str) or not url.strip():
        raise CameraConfigError("RTSP URL is empty.")
    url = url.strip()
    if len(url) > MAX_URL_LENGTH:
        raise CameraConfigError("RTSP URL is too long.")
    if any(ch.isspace() for ch in url):
        raise CameraConfigError("RTSP URL must not contain spaces.")
    try:
        parts = urlsplit(url)
        _ = parts.port  # raises ValueError for a non-numeric / out-of-range port
    except ValueError:
        raise CameraConfigError(
            "RTSP URL is malformed. Check the host and port "
            "(special characters in passwords must be URL-encoded)."
        ) from None
    if parts.scheme.lower() not in RTSP_SCHEMES:
        raise CameraConfigError("RTSP URL must start with rtsp:// (or rtsps://).")
    if not parts.hostname:
        raise CameraConfigError("RTSP URL has no host name or IP address.")
    return url


def mask_rtsp_url(url: object) -> str:
    """Return ``scheme://host[:port]`` (plus ``/...`` if a path exists)."""
    if not isinstance(url, str) or "://" not in url:
        return INVALID_URL_PLACEHOLDER
    scheme, rest = url.strip().split("://", 1)
    scheme = scheme.lower()
    if scheme not in RTSP_SCHEMES:
        return INVALID_URL_PLACEHOLDER
    # Everything before the LAST '@' is credentials, even if it holds '/' or '@'.
    host_and_more = rest.rsplit("@", 1)[-1]
    cut = re.search(r"[/?#]", host_and_more)
    authority = host_and_more[: cut.start()] if cut else host_and_more
    if not authority:
        return INVALID_URL_PLACEHOLDER
    return f"{scheme}://{authority}" + ("/..." if cut else "")


def extract_credentials(url: object) -> tuple[str, ...]:
    """Return secret fragments (user, password, decoded forms) found in a URL."""
    if not isinstance(url, str) or "://" not in url or "@" not in url:
        return ()
    userinfo = url.split("://", 1)[1].rsplit("@", 1)[0]
    pieces = {userinfo}
    user, _, password = userinfo.partition(":")
    pieces.update({user, password, unquote(user), unquote(password)})
    return tuple(p for p in pieces if len(p) >= 3)


def _mask_match(match: re.Match[str]) -> str:
    raw = match.group(0)
    trailing = ""
    while raw and raw[-1] in _TRAILING_PUNCT:
        trailing = raw[-1] + trailing
        raw = raw[:-1]
    scheme = raw.split("://", 1)[0].lower()
    if scheme in RTSP_SCHEMES:
        return mask_rtsp_url(raw) + trailing
    # Other URLs: only strip user-info and query strings.
    raw = re.sub(r"^([A-Za-z][A-Za-z0-9+.\-]*://)[^/@\s]*@", r"\1", raw)
    if "?" in raw:
        raw = raw.split("?", 1)[0] + "?..."
    return raw + trailing


def redact_text(text: object, secrets: Iterable[str] = ()) -> str:
    """Mask every URL in ``text`` and replace any known ``secrets``."""
    out = _URL_RE.sub(_mask_match, str(text))
    for secret in secrets:
        if secret and len(secret) >= 3:
            out = out.replace(secret, "***")
    return out


HTTP_SCHEMES = frozenset({"http", "https"})


def validate_http_url(url: object) -> str:
    """Validate an HTTP/HTTPS camera stream URL without exposing credentials."""
    if not isinstance(url, str) or not url.strip():
        raise CameraConfigError("HTTP camera URL is empty.")
    url = url.strip()
    if len(url) > MAX_URL_LENGTH:
        raise CameraConfigError("HTTP camera URL is too long.")
    if any(ch.isspace() for ch in url):
        raise CameraConfigError("HTTP camera URL must not contain spaces.")
    try:
        parts = urlsplit(url)
        _ = parts.port
    except ValueError:
        raise CameraConfigError("HTTP camera URL is malformed. Check its host and port.") from None
    if parts.scheme.lower() not in HTTP_SCHEMES:
        raise CameraConfigError("Camera URL must start with http:// or https://.")
    if not parts.hostname:
        raise CameraConfigError("HTTP camera URL has no host name or IP address.")
    return url


def validate_smartphone_url(url: object) -> str:
    """Smartphones may use HTTP(S) or legacy RTSP(S) stream URLs."""
    if isinstance(url, str):
        scheme = url.strip().split("://", 1)[0].lower() if "://" in url else ""
        if scheme in HTTP_SCHEMES:
            return validate_http_url(url)
    return validate_rtsp_url(url)


def mask_stream_url(url: object) -> str:
    """Mask credentials, path and query for HTTP(S) or RTSP(S) stream URLs."""
    if not isinstance(url, str) or "://" not in url:
        return INVALID_URL_PLACEHOLDER
    scheme = url.strip().split("://", 1)[0].lower()
    if scheme in RTSP_SCHEMES:
        return mask_rtsp_url(url)
    if scheme not in HTTP_SCHEMES:
        return INVALID_URL_PLACEHOLDER
    try:
        parts = urlsplit(url.strip())
        host = parts.hostname
        if not host:
            return INVALID_URL_PLACEHOLDER
        if ":" in host and not host.startswith("["):
            host = f"[{host}]"
        port = parts.port
        authority = f"{host}:{port}" if port is not None else host
        has_suffix = bool(parts.path or parts.query or parts.fragment)
        return f"{scheme}://{authority}" + ("/..." if has_suffix else "")
    except ValueError:
        return INVALID_URL_PLACEHOLDER
