"""Sound-event classification for live audio (shout / impact / loud noise / speech / calm / silence).

Two interchangeable classifiers share one interface (``classify(window, sample_rate) -> SoundEvent``):

* ``HeuristicSoundClassifier`` - no model files, runs on any CPU. It measures loudness against the calm
  baseline, how much energy sits in the voice band (300-3400 Hz), how impulsive the signal is and how
  broadband it is. It is a transparent rule set, NOT a trained model, and it has not been validated on
  real recordings: use ``tools``-style evaluation on your own consented audio before relying on it.
* ``ModelSoundClassifier`` - wraps an optional Hugging Face audio-classification model (see
  ``requirements-upgrade.txt``) and maps its labels (e.g. AudioSet "Screaming", "Gunshot") onto the same
  six classes. No weights are bundled; set ``NF_AUDIO_MODEL_ID`` to enable it.

``AudioEventMonitor`` feeds microphone chunks through a classifier on its own thread and keeps the newest
result for the fusion engine. A sound class is evidence for a human to review, never proof of an emergency.
"""
from __future__ import annotations

import logging
import os
import threading
import time
from collections import deque
from dataclasses import asdict, dataclass, fields
from typing import Any, Callable

import numpy as np

logger = logging.getLogger(__name__)

CLASSES = ("silence", "calm", "speech", "shout", "impact", "loud_noise")
RISK_CLASSES = ("shout", "impact")  # classes that count as alarming audio evidence in fusion


@dataclass(frozen=True)
class SoundEvent:
    label: str
    score: float            # strength of the match, 0..1 (rule strength or model score; not a calibrated probability)
    timestamp: float
    source: str             # "heuristic" or "model:<id>"
    features: dict[str, float]
    top: tuple[tuple[str, float], ...] = ()

    @property
    def is_risk(self) -> bool:
        return self.label in RISK_CLASSES

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["top"] = [list(t) for t in self.top]
        return d


@dataclass(frozen=True)
class SoundEventConfig:
    silence_rms: float = 0.003      # below this the window is silence
    loud_ratio: float = 3.0         # window RMS / calm baseline that counts as loud
    loud_abs_rms: float = 0.08      # used before a baseline exists
    voice_ratio: float = 0.60       # share of 50 Hz+ energy inside 300-3400 Hz for a voice-like sound
    voice_centroid_lo: float = 300.0
    voice_centroid_hi: float = 3400.0
    impact_onset: float = 6.0       # loudest 20 ms frame / median 20 ms frame
    impact_crest: float = 5.0       # peak / RMS
    min_window_s: float = 0.4       # shortest window that is classified
    baseline_alpha: float = 0.05    # how fast the calm baseline adapts
    baseline_warmup: int = 6        # calm windows before the baseline is trusted

    @classmethod
    def from_env(cls, env=None):
        env = os.environ if env is None else env
        kw = {}
        for f in fields(cls):
            raw = env.get("NF_SND_" + f.name.upper())
            if raw is not None and raw.strip():
                kw[f.name] = int(raw) if f.type in (int, "int") else float(raw)
        return cls(**kw)


def audio_features(window: np.ndarray, sample_rate: int) -> dict[str, float]:
    """Loudness, impulsiveness and spectral shape of a mono float window in [-1, 1]."""
    x = np.asarray(window, dtype=np.float64).reshape(-1)
    if x.size < 32 or not np.all(np.isfinite(x)):
        return {"rms": 0.0, "peak": 0.0, "crest": 0.0, "centroid": 0.0, "voice_ratio": 0.0, "onset": 1.0}
    x = x - x.mean()
    rms = float(np.sqrt(np.mean(x * x)))
    peak = float(np.max(np.abs(x)))
    spec = np.abs(np.fft.rfft(x * np.hanning(x.size))) ** 2
    freqs = np.fft.rfftfreq(x.size, 1.0 / sample_rate)
    keep = freqs >= 50.0
    total = float(spec[keep].sum()) or 1e-12
    centroid = float((freqs[keep] * spec[keep]).sum() / total)
    voice = float(spec[(freqs >= 300.0) & (freqs <= 3400.0)].sum() / total)
    frame = max(int(0.02 * sample_rate), 8)
    n = x.size // frame
    if n >= 3:
        fr = np.sqrt(np.mean(x[: n * frame].reshape(n, frame) ** 2, axis=1))
        onset = float(fr.max() / max(np.median(fr), 1e-6))
    else:
        onset = 1.0
    return {"rms": rms, "peak": peak, "crest": peak / max(rms, 1e-9), "centroid": centroid,
            "voice_ratio": voice, "onset": onset}


class HeuristicSoundClassifier:
    """Transparent rules over ``audio_features``; keeps a calm-level baseline between calls."""

    name = "heuristic"

    def __init__(self, config: SoundEventConfig | None = None):
        self.cfg = config or SoundEventConfig()
        self._baseline: float | None = None
        self._calm_n = 0

    def reset(self) -> None:
        self._baseline, self._calm_n = None, 0

    @property
    def baseline(self) -> float | None:
        return self._baseline if self._calm_n >= self.cfg.baseline_warmup else None

    def classify(self, window: np.ndarray, sample_rate: int, timestamp: float | None = None) -> SoundEvent:
        cfg = self.cfg
        f = audio_features(window, sample_rate)
        ts = time.time() if timestamp is None else timestamp
        rms, base = f["rms"], self.baseline
        loud_ratio = rms / max(base, 1e-4) if base else rms / cfg.loud_abs_rms * cfg.loud_ratio
        loud = loud_ratio >= cfg.loud_ratio and rms >= 0.01
        f = {**f, "loud_ratio": loud_ratio}
        scores: dict[str, float] = {c: 0.0 for c in CLASSES}
        if rms < cfg.silence_rms:
            scores["silence"] = min(1.0, 1.0 - rms / cfg.silence_rms)
        else:
            strength = min(1.0, max(0.0, (loud_ratio - 1.0) / (2.0 * cfg.loud_ratio)))
            voice_like = f["voice_ratio"] >= cfg.voice_ratio and cfg.voice_centroid_lo <= f["centroid"] <= cfg.voice_centroid_hi
            if loud and f["onset"] >= cfg.impact_onset and f["crest"] >= cfg.impact_crest:
                scores["impact"] = max(0.5, min(1.0, 0.5 * strength + 0.5 * min(f["onset"] / (2 * cfg.impact_onset), 1.0)))
            elif loud and voice_like:
                scores["shout"] = max(0.5, min(1.0, 0.5 + 0.5 * strength) * min(1.0, f["voice_ratio"] + 0.2))
            elif loud:
                scores["loud_noise"] = max(0.5, strength)
            elif voice_like:
                scores["speech"] = min(1.0, 0.5 + 0.5 * f["voice_ratio"])
            else:
                scores["calm"] = 0.7
        if scores["silence"] == 0 and not loud:  # only calm windows teach the baseline
            self._baseline = rms if self._baseline is None else cfg.baseline_alpha * rms + (1 - cfg.baseline_alpha) * self._baseline
            self._calm_n += 1
        top = tuple(sorted(((k, round(v, 3)) for k, v in scores.items() if v > 0), key=lambda kv: -kv[1]))
        label, score = top[0] if top else ("calm", 0.5)
        return SoundEvent(label, float(score), ts, "heuristic", {k: round(float(v), 4) for k, v in f.items()}, top)


# AudioSet-style label keywords -> our classes (first match wins, order matters)
_LABEL_KEYWORDS = (
    ("shout", ("scream", "shout", "yell", "cry", "wail", "bellow", "whoop", "battle cry")),
    ("impact", ("gunshot", "gunfire", "explosion", "bang", "glass", "shatter", "slam", "crash", "smash", "thump", "burst", "firecracker")),
    ("speech", ("speech", "conversation", "talk", "narration", "monologue", "chatter", "child speech")),
    ("silence", ("silence",)),
)


def map_label(label: str) -> str:
    low = label.lower()
    for cls, words in _LABEL_KEYWORDS:
        if any(w in low for w in words):
            return cls
    return "loud_noise" if any(w in low for w in ("noise", "siren", "alarm", "horn", "engine", "music")) else "calm"


class ModelSoundClassifier:
    """Optional Hugging Face audio-classification model mapped onto ``CLASSES``."""

    def __init__(self, model_id: str | None = None, predictor: Callable[[np.ndarray, int], list[tuple[str, float]]] | None = None,
                 min_score: float = 0.25):
        if predictor is None:
            from .event_classifier import AudioEventClassifier  # raises if transformers is not installed
            clf = AudioEventClassifier(model_id or "")
            predictor = lambda a, sr: [(p.label, p.score) for p in clf.classify({"array": a.astype(np.float32), "sampling_rate": sr})]  # noqa: E731
        self._predict = predictor
        self.name = f"model:{model_id or 'custom'}"
        self.min_score = min_score

    def classify(self, window: np.ndarray, sample_rate: int, timestamp: float | None = None) -> SoundEvent:
        ts = time.time() if timestamp is None else timestamp
        feats = audio_features(window, sample_rate)
        agg: dict[str, float] = {}
        for label, score in self._predict(np.asarray(window, dtype=np.float32).reshape(-1), sample_rate):
            if score >= self.min_score:
                cls = map_label(label)
                agg[cls] = max(agg.get(cls, 0.0), float(score))
        if not agg:
            agg = {"calm": 0.5}
        top = tuple(sorted(((k, round(v, 3)) for k, v in agg.items()), key=lambda kv: -kv[1]))
        return SoundEvent(top[0][0], float(top[0][1]), ts, self.name, {k: round(float(v), 4) for k, v in feats.items()}, top)


def classifier_from_env(env=None):
    """Heuristic classifier by default; a Hugging Face model when ``NF_AUDIO_MODEL_ID`` is set and loads."""
    env = os.environ if env is None else env
    model_id = (env.get("NF_AUDIO_MODEL_ID") or "").strip()
    if model_id:
        try:
            return ModelSoundClassifier(model_id)
        except Exception as exc:  # noqa: BLE001 - missing optional packages or download problems must not stop monitoring
            logger.warning("Audio model %r unavailable (%s); using the heuristic classifier.", model_id, exc)
    return HeuristicSoundClassifier(SoundEventConfig.from_env(env))


class AudioEventMonitor:
    """Classifies a sliding window of microphone audio and exposes the newest ``SoundEvent``."""

    def __init__(self, classifier=None, window_s: float = 1.0, min_window_s: float | None = None,
                 get_chunk: Callable[[float], Any] | None = None):
        self._get = get_chunk
        self.classifier = classifier or HeuristicSoundClassifier()
        self.window_s = window_s
        cfg = getattr(self.classifier, "cfg", None)
        self.min_window_s = min_window_s if min_window_s is not None else (cfg.min_window_s if cfg else 0.4)
        self._buf: deque[np.ndarray] = deque()
        self._buf_n = 0
        self._sr = 0
        self._lock = threading.Lock()
        self._latest: SoundEvent | None = None
        self.history: deque[SoundEvent] = deque(maxlen=200)
        self.error: str | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    @property
    def latest(self) -> SoundEvent | None:
        with self._lock:
            return self._latest

    def feed(self, chunk) -> SoundEvent | None:
        """Add one ``AudioChunk`` (float32, frames x channels) and classify the current window."""
        data = np.asarray(chunk.data, dtype=np.float32)
        mono = data.mean(axis=1) if data.ndim == 2 else data.reshape(-1)
        sr = int(chunk.sample_rate)
        if sr != self._sr:
            self._buf.clear()
            self._buf_n, self._sr = 0, sr
        self._buf.append(mono)
        self._buf_n += mono.size
        cap = int(self.window_s * sr)
        while self._buf_n - self._buf[0].size >= cap and len(self._buf) > 1:
            self._buf_n -= self._buf.popleft().size
        if self._buf_n < int(self.min_window_s * sr):
            return None
        window = np.concatenate(list(self._buf))[-cap:]
        ev = self.classifier.classify(window, sr, chunk.timestamp)
        with self._lock:
            self._latest = ev
            self.history.append(ev)
        return ev

    # ---- background thread -------------------------------------------------
    def start(self, get_chunk: Callable[[float], Any] | None = None) -> bool:
        if self._thread is not None and self._thread.is_alive():
            return False
        if get_chunk is not None:
            self._get = get_chunk
        if self._get is None:
            raise ValueError("start() needs a get_chunk(timeout) callable")
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="nf-audio-events", daemon=True)
        self._thread.start()
        return True

    def stop(self, timeout: float = 2.0) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout)

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                chunk = self._get(0.25)
                if chunk is not None:
                    self.feed(chunk)
                    self.error = None
                else:
                    self._stop.wait(0.05)
            except Exception as exc:  # noqa: BLE001 - audio problems must never stop video or fusion
                logger.exception("Sound-event classification failed")
                self.error = f"{type(exc).__name__}: {exc}"
                self._stop.wait(0.5)
