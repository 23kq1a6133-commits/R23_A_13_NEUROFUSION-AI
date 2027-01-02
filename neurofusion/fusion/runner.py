import logging
import threading
import time
from collections import deque

from .engine import AlertManager, FusionEngine
from neurofusion.agents import NeuroFusionSupervisor
from neurofusion.agents.adapter import evidence_from_fusion

log = logging.getLogger("neurofusion.fusion")


class FusionRunner:
    """Own 1 Hz thread: reads the latest outputs of Modules 2-5, never touches the camera loop."""

    def __init__(self, config, get_sources, store=None):
        self.cfg, self._get = config, get_sources
        self.engine, self.alerts = FusionEngine(config), AlertManager(config)
        # Auditable deterministic evidence review, run after fusion on each tick.
        self.supervisor = NeuroFusionSupervisor()
        self.store = store
        self.extras = []  # objects with start()/stop(), e.g. AudioEventMonitor
        self.recorder = None  # optional callable(src, out), e.g. Repository.record
        self.history, self.alert_log = deque(maxlen=200), deque(maxlen=50)
        self.latest, self.error, self.tick_ms = None, None, 0.0
        self._stop, self._thread, self._last_saved = threading.Event(), None, {}

    @property
    def is_running(self):
        return self._thread is not None and self._thread.is_alive()

    def start(self):
        if self.is_running:
            return False
        self._stop.clear()
        for x in self.extras:
            try:
                x.start()
            except Exception:
                log.exception("Could not start %r", x)
        self._thread = threading.Thread(target=self._run, name="nf-fusion", daemon=True)
        self._thread.start()
        return True

    def stop(self, timeout=3.0):
        self._stop.set()
        for x in self.extras:
            try:
                x.stop()
            except Exception:
                log.exception("Could not stop %r", x)
        if self._thread:
            self._thread.join(timeout)

    def tick(self, now=None):
        t0 = time.perf_counter()
        now = time.time() if now is None else now
        src = self._get()
        out = self.engine.analyze(src, now)
        # Attach specialist summaries to the same live result consumed by the
        # dashboard/API/store. Agent output is advisory and never changes score.
        try:
            out["agent_review"] = self.supervisor.run(evidence_from_fusion(out))
        except Exception:
            log.exception("Agent review failed; preserving primary fusion output")
            out["agent_review"] = {"status": "unavailable", "human_review_required": True}
        alert = self.alerts.consider(out)
        self.latest = out
        self.history.append(out)
        if alert:
            self.alert_log.append(alert)
        prev = self._last_saved.get(out["camera_id"])
        if self.store and (alert or prev is None or prev[1] != out["risk_level"] or now - prev[0] >= self.cfg.event_interval_s):
            self.store.save(out, alert)
            self._last_saved[out["camera_id"]] = (now, out["risk_level"])
        if self.recorder:
            try:
                self.recorder(src, out)
            except Exception:
                log.exception("Recording failed")  # storage problems never stop fusion
        self.tick_ms = (time.perf_counter() - t0) * 1000
        return out

    def _run(self):
        while not self._stop.is_set():
            try:
                self.tick()
                self.error = None
            except Exception as exc:  # fusion problems must never stop the cameras
                log.exception("Fusion tick failed")
                self.error = f"{type(exc).__name__}: {exc}"
            self._stop.wait(self.cfg.interval_s)
