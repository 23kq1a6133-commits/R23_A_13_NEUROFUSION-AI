import logging
import os
import secrets
import sys
import threading

log = logging.getLogger("neurofusion.api")
_thread = None


def start_embedded():
    """Run the API inside the Streamlit process so it can call the live Modules 1-6. Idempotent."""
    global _thread
    if _thread is not None or os.environ.get("NF_API_ENABLED", "true").lower() not in ("1", "true", "yes"):
        return _thread
    try:
        import uvicorn

        from .app import create_app
    except ImportError as exc:
        log.warning("API not started (pip install fastapi uvicorn): %s", exc)
        return None
    host, port = os.environ.get("NF_API_HOST", "127.0.0.1"), int(os.environ.get("NF_API_PORT", "8000"))
    if host not in ("127.0.0.1", "localhost", "::1") and len(os.environ.get("NF_API_KEY", "")) < 16:
        log.error("Refusing to start the API on %s: set NF_API_KEY to a random value of 16+ characters", host)
        return None
    if not os.environ.get("NF_API_KEY") and os.environ.get("NF_API_ALLOW_ANON", "").lower() not in ("1", "true", "yes"):
        # Fail closed: never run an open API. A temporary key is shown on the console only (not in log files).
        os.environ["NF_API_KEY"] = secrets.token_urlsafe(24)
        print(f"[NeuroFusion] NF_API_KEY not set - temporary API key for this run: {os.environ['NF_API_KEY']}",
              file=sys.stderr, flush=True)
    server = uvicorn.Server(uvicorn.Config(create_app(), host=host, port=port, log_level="info"))
    server.install_signal_handlers = lambda: None  # not in the main thread
    _thread = threading.Thread(target=server.run, name="nf-api", daemon=True)
    _thread.start()
    return _thread
