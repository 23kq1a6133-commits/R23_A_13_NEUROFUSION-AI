import logging
import os
import threading
import time
from collections import deque

from ..analytics import overlay
from .detector import draw

log = logging.getLogger("neurofusion.detection")
STALE_AFTER_S = 2.0


class InferenceEngine:
    """One worker that always takes the newest frame from Module 1 (no queue)."""

    def __init__(self, detector, get_frame):
        self._detector, self._get_frame = detector, get_frame
        self.tracker = None  # optional Module 3 TrackManager
        self.analytics = None  # optional Module 4 CrowdAnalyticsEngine (needs tracker)
        self.analytics_error = None
        self.behaviour = None  # optional Module 5 BehaviourEngine (needs tracker)
        self.behaviour_error = None
        self.interaction = None  # optional InteractionDetector (close-contact fast movement, 2+ people)
        self.interaction_error = None
        self.max_fps = float(os.environ.get("NF_AI_MAX_FPS", "8"))  # 0 = unlimited; leaves CPU for video
        self.behaviour_async = False  # True: pose runs in its own thread so detection never waits for it
        self._pose_slot, self._pose_cv, self._pose_thread, self._pose_n = None, threading.Condition(), None, 0
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = None
        self._reset()

    def _reset(self):
        self._latest = None  # (annotated frame, DetectionResult)
        self._times = deque(maxlen=20)
        self._last = None
        self._ids = set()
        self.error = None
        self.tracking_error = None

    @property
    def tracker_mode(self):
        return getattr(self._detector, "tracker_mode", "unknown")

    @property
    def detector_warning(self):
        return getattr(self._detector, "tracking_error", None)

    @property
    def is_running(self):
        return self._thread is not None and self._thread.is_alive()

    def start(self):
        with self._lock:
            if self.is_running:
                return False
            self._stop.clear()
            self._reset()
            self._detector.reset()
            if self.tracker:
                self.tracker.reset()
            if self.analytics:
                self.analytics.reset()
            if self.behaviour:
                self.behaviour.reset()
            if self.interaction:
                self.interaction.reset()
            self._thread = threading.Thread(target=self._run, name="nf-detect", daemon=True)
            self._thread.start()
            return True

    def stop(self, timeout=5.0):
        self._stop.set()
        with self._pose_cv:
            self._pose_slot = None
            self._pose_cv.notify_all()
        for thread in (self._thread, self._pose_thread):
            if thread:
                thread.join(timeout)
        with self._lock:
            self._latest = None
            self._times.clear()

    def process_once(self):
        packet = self._get_frame()
        if packet is None or time.time() - packet.timestamp > STALE_AFTER_S:
            with self._lock:
                self._latest = None
                self._times.clear()
            return False
        interval = self._detector.holder.config.frame_interval
        if self._last and self._last[0] == packet.camera_id and abs(packet.sequence - self._last[1]) < interval:
            return False
        if self._last and self._last[0] != packet.camera_id:
            self._detector.reset()
            if self.tracker:
                self.tracker.reset()
            if self.behaviour:
                self.behaviour.reset()
            with self._lock:
                self._ids.clear()
        self._last = (packet.camera_id, packet.sequence)
        result = self._detector.detect(packet.frame, camera_id=packet.camera_id,
                                       sequence=packet.sequence, timestamp=packet.timestamp)
        annotated = draw(packet.frame, result)
        tracker = self.tracker
        if tracker is not None:  # a tracking failure must never stop detection
            try:
                tracker.update(result)
                tracker.draw(annotated)
                self.tracking_error = None
                if self.analytics is not None:
                    snap = tracker.snapshot()
                    out = self.analytics.update(snap["tracks"], snap["stats"]["total_unique_ids"], result.camera_id,
                                                result.timestamp or time.time(), (result.frame_width, result.frame_height))
                    overlay.draw(annotated, out, self.analytics.regions)
                    self.analytics_error = None
            except Exception as exc:
                log.exception("Analytics/tracking failed")
                self.analytics_error = self.tracking_error = f"{type(exc).__name__}: {exc}"
            if self.interaction is not None:  # must never stop detection either
                try:
                    self.interaction.update(packet.frame, tracker.snapshot()["tracks"], result.camera_id,
                                            result.timestamp or time.time(), annotated)
                    self.interaction_error = None
                except Exception as exc:
                    log.exception("Interaction analysis failed")
                    self.interaction_error = f"{type(exc).__name__}: {exc}"
            if self.behaviour is not None:  # pose failures must not stop tracking either
                try:
                    if self.behaviour_async:
                        self._submit_pose(packet.frame, tracker.snapshot()["tracks"], result.camera_id,
                                          result.timestamp or time.time())
                        latest = self.behaviour.latest  # newest finished pose result is drawn
                        if latest is not None:
                            from ..behaviour import overlay as pose_overlay  # lazy: avoids a circular import
                            pose_overlay.draw(annotated, latest, self.behaviour.cfg.kp_conf)
                    else:
                        self.behaviour.process(packet.frame, tracker.snapshot()["tracks"], result.camera_id,
                                               result.timestamp or time.time(), annotated)
                        self.behaviour_error = None
                except Exception as exc:
                    log.exception("Behaviour analysis failed")
                    self.behaviour_error = f"{type(exc).__name__}: {exc}"
        with self._lock:
            if not self._stop.is_set():
                self._latest = (annotated, result)
                self._ids.update(d.track_id for d in result.detections if d.track_id is not None)
                self._times.append(time.monotonic())
                self.error = None
        return True

    def _submit_pose(self, frame, tracks, camera_id, timestamp):
        """Hand the newest frame to the pose thread (older unprocessed frames are dropped)."""
        self._pose_n += 1
        if (self._pose_n - 1) % max(1, self.behaviour.cfg.pose_interval):
            return
        if self._pose_thread is None or not self._pose_thread.is_alive():
            self._pose_thread = threading.Thread(target=self._pose_run, name="nf-pose", daemon=True)
            self._pose_thread.start()
        with self._pose_cv:
            self._pose_slot = (frame, tracks, camera_id, timestamp)
            self._pose_cv.notify()

    def _pose_run(self):
        while not self._stop.is_set():
            with self._pose_cv:
                if self._pose_slot is None:
                    self._pose_cv.wait(0.2)
                job, self._pose_slot = self._pose_slot, None
            if job is None or self.behaviour is None:
                continue
            try:
                self.behaviour.process(*job, annotated=None, force=True)
                self.behaviour_error = None
            except Exception as exc:
                log.exception("Pose worker failed")
                self.behaviour_error = f"{type(exc).__name__}: {exc}"
                self._stop.wait(1.0)

    def latest(self):
        with self._lock:
            return self._latest

    @property
    def unique_count(self):
        with self._lock:
            return len(self._ids)

    @property
    def fps(self):
        with self._lock:
            if len(self._times) < 2:
                return 0.0
            return (len(self._times) - 1) / max(self._times[-1] - self._times[0], 1e-6)

    def _run(self):
        while not self._stop.is_set():
            try:
                t0 = time.monotonic()
                if not self.process_once():
                    self._stop.wait(0.02)
                elif self.max_fps > 0:
                    self._stop.wait(max(0.0, 1.0 / self.max_fps - (time.monotonic() - t0)))
            except Exception as exc:
                log.exception("Inference failed")
                with self._lock:
                    self.error = f"{type(exc).__name__}: {exc}"
                    self._latest = None
                self._stop.wait(1.0)
