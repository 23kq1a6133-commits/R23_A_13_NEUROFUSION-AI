"""Per-Streamlit-session runtime context; background workers keep their bound stores."""
import contextvars
import logging
import os
import threading
from pathlib import Path

from ..config import PROJECT_ROOT
from ..fusion.store import EvidenceStore
from .repository import Repository

log = logging.getLogger("neurofusion.backend")


# Set by the API for a logged-in caller, so each person only reaches their own data.
API_USER = contextvars.ContextVar("nf_api_user", default=None)


def _session_key():
    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx
        ctx = get_script_run_ctx(suppress_warning=True)
        if ctx is not None:
            return str(ctx.session_id)
    except Exception:
        pass
    return "default"


class _UserContext:
    def __init__(self):
        self._lock = threading.Lock()
        self.store = self.repo = self.manager = self.engine = self.runner = None

    def open_store(self, path=""):
        with self._lock:
            # Empty path means "reuse this session's already-selected store".
            if not path and self.store is not None:
                return self.store
        target = str(Path(path or (PROJECT_ROOT / "data" / "neurofusion.db")).resolve()) if path != ":memory:" else ":memory:"
        with self._lock:
            current = getattr(self.store, "_nf_path", None) if self.store is not None else None
            if self.store is None or current != target:
                if self.runner is not None:
                    try:
                        self.runner.stop()
                    except Exception:
                        log.exception("Could not stop previous user fusion runner")
                if self.store is not None:
                    try:
                        self.store.close()
                    except Exception:
                        pass
                self.manager = self.engine = self.runner = self.repo = None
                self.store = EvidenceStore(target)
                self.store._nf_path = target
                self.repo = Repository(self.store)
                try:  # privacy: keep monitoring records only for NF_RETENTION_DAYS (default 30, 0 = keep forever)
                    removed = self.store.purge_older_than(float(os.environ.get("NF_RETENTION_DAYS", "30")))
                    if removed:
                        log.info("Retention: removed %d monitoring rows older than the retention period", removed)
                except Exception:
                    log.exception("Retention purge failed")
            return self.store

    def attach(self, manager, engine, runner):
        self.manager, self.engine, self.runner = manager, engine, runner
        runner.recorder = self.repo.record

    @property
    def live(self):
        return self.engine is not None


class Context:
    """Facade resolving data stores and pipeline handles per Streamlit browser session."""
    _names = {"store", "repo", "manager", "engine", "runner", "live"}

    def __init__(self):
        object.__setattr__(self, "_lock", threading.RLock())
        object.__setattr__(self, "_contexts", {})
        object.__setattr__(self, "_last_live_key", None)

    def _current(self):
        key = _session_key()
        uid = API_USER.get()
        if key != "default" or uid is None:
            # A caller without a login (API key only) never borrows a signed-in person's session.
            with self._lock:
                return self._contexts.setdefault(key, _UserContext())
        path = str((PROJECT_ROOT / "data" / "users" / uid / "neurofusion.db").resolve())
        with self._lock:
            mine = [c for c in self._contexts.values() if getattr(c.store, "_nf_path", None) == path]
            ctx = next((c for c in mine if c.engine is not None), mine[0] if mine else None)
            if ctx is None:
                ctx = self._contexts.setdefault("api:" + uid, _UserContext())
        ctx.open_store(path)
        return ctx

    def __getattr__(self, name):
        if name in self._names:
            return getattr(self._current(), name)
        raise AttributeError(name)

    def __setattr__(self, name, value):
        if name in self._names:
            setattr(self._current(), name, value)
        else:
            object.__setattr__(self, name, value)

    def open_store(self, path=""):
        return self._current().open_store(path)

    def attach(self, manager, engine, runner):
        with self._lock:
            object.__setattr__(self, "_last_live_key", _session_key())
        return self._current().attach(manager, engine, runner)


CTX = Context()
