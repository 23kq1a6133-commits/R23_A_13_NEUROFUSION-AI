import time
from types import SimpleNamespace

import numpy as np

from neurofusion.agents import NeuroFusionSupervisor, evidence_from_fusion
from neurofusion.audio import AudioEventMonitor, HeuristicSoundClassifier, ModelSoundClassifier, SoundEventConfig
from neurofusion.audio.sound_events import audio_features, classifier_from_env, map_label
from neurofusion.fusion import FusionConfig, FusionEngine
from tests.test_fusion import T, audio, crowd, src, vision

SR = 16_000
RNG = np.random.default_rng(0)
TT = np.arange(SR) / SR


def calm():
    return (0.01 * RNG.standard_normal(SR)).astype(np.float32)


def warmed(clf=None):
    clf = clf or HeuristicSoundClassifier()
    for _ in range(8):
        clf.classify(calm(), SR)
    return clf


def chunk(data, ts=0.0, sr=SR):
    return SimpleNamespace(data=np.asarray(data, np.float32).reshape(-1, 1), sample_rate=sr, timestamp=ts)


def test_classes_on_synthetic_sounds():
    c = warmed()
    shout = (0.4 * np.sin(2 * np.pi * 900 * TT) * (1 + 0.3 * np.sin(2 * np.pi * 4 * TT))).astype(np.float32) + calm()
    assert c.classify(shout, SR).label == "shout"
    hit = calm()
    hit[8000:8200] = 0.9 * RNG.standard_normal(200) * np.exp(-np.arange(200) / 40)
    assert c.classify(hit, SR).label == "impact"
    assert c.classify((0.3 * RNG.standard_normal(SR)).astype(np.float32), SR).label == "loud_noise"
    assert c.classify(calm(), SR).label == "calm"
    assert c.classify(np.full(SR, 1e-5, np.float32), SR).label == "silence"


def test_quiet_voice_is_speech_not_a_risk():
    c = warmed()
    ev = c.classify((0.02 * np.sin(2 * np.pi * 700 * TT)).astype(np.float32) + 0.002 * calm(), SR)
    assert ev.label == "speech" and not ev.is_risk


def test_baseline_only_learns_from_calm_windows():
    c = warmed()
    base = c.baseline
    c.classify((0.5 * RNG.standard_normal(SR)).astype(np.float32), SR)
    assert c.baseline == base  # a loud window must not raise the calm level


def test_features_are_safe_on_bad_input():
    assert audio_features(np.array([]), SR)["rms"] == 0.0
    assert audio_features(np.array([np.nan] * 100), SR)["rms"] == 0.0


def test_label_mapping_and_model_wrapper():
    assert map_label("Screaming") == "shout" and map_label("Gunshot, gunfire") == "impact"
    assert map_label("Speech") == "speech" and map_label("Siren") == "loud_noise" and map_label("Birdsong") == "calm"
    m = ModelSoundClassifier("fake", predictor=lambda a, sr: [("Screaming", 0.8), ("Speech", 0.1), ("Yell", 0.4)])
    ev = m.classify(calm(), SR, 5.0)
    assert ev.label == "shout" and ev.score == 0.8 and ev.source == "model:fake" and ev.timestamp == 5.0


def test_missing_model_falls_back_to_heuristic():
    clf = classifier_from_env({"NF_AUDIO_MODEL_ID": "no-such-model-or-no-transformers"})
    assert isinstance(clf, HeuristicSoundClassifier)
    assert classifier_from_env({"NF_SND_LOUD_RATIO": "4"}).cfg.loud_ratio == 4.0


def test_monitor_classifies_a_sliding_window_and_resets_on_rate_change():
    mon = AudioEventMonitor(warmed(), window_s=1.0)
    assert mon.feed(chunk(calm()[:2000], 1.0)) is None  # 0.125 s: too short to classify
    ev = None
    for i in range(4):
        ev = mon.feed(chunk(calm()[: SR // 2], 2.0 + i * 0.5))
    assert ev is not None and mon.latest is ev and len(mon.history) >= 1
    mon.feed(chunk(calm()[: SR // 2], 9.0, sr=8000))  # sample rate changed: buffer restarts
    assert mon._sr == 8000


def test_monitor_thread_consumes_chunks_and_survives_errors():
    q = [chunk(calm()[: SR // 2], time.time()) for _ in range(4)]
    bad = {"n": 0}

    def get(timeout):
        if q:
            return q.pop(0)
        bad["n"] += 1
        return None
    mon = AudioEventMonitor(warmed(), window_s=1.0, get_chunk=get)
    assert mon.start() and not mon.start()
    for _ in range(40):
        if mon.latest is not None:
            break
        time.sleep(0.05)
    mon.stop()
    assert mon.latest is not None and mon.error is None


# --------------------------------------------------------------- fusion + agents
def _event(label, score, ts=T):
    return SimpleNamespace(label=label, score=score, timestamp=ts, source="heuristic",
                           to_dict=lambda: {"label": label, "score": score, "source": "heuristic"})


def _src(ev):
    s = src(vision(t=T), crowd(t=T), audio(0.0, T))
    s["audio_event"] = ev
    return s


def test_classified_shout_becomes_audio_evidence_with_higher_reliability():
    cfg = FusionConfig()
    eng = FusionEngine(cfg)
    base = eng.integrate(_src(None), T)["audio"]
    out = FusionEngine(cfg).integrate(_src(_event("shout", 0.8)), T)["audio"]
    assert out.score >= 0.8 and out.reliability >= cfg.audio_event_reliability > base.reliability
    assert any("classified as shout" in e for e in out.evidence)


def test_calm_or_stale_sound_class_adds_nothing_risky():
    eng = FusionEngine(FusionConfig())
    assert eng.integrate(_src(_event("speech", 0.9)), T)["audio"].score == 0.0
    assert eng.integrate(_src(_event("shout", 0.9, ts=T - 60)), T)["audio"].score == 0.0


def test_sound_class_alone_never_exceeds_medium_and_is_in_the_output():
    out = FusionEngine(FusionConfig()).analyze(_src(_event("impact", 0.95)), T)
    assert out["risk_level"] in ("LOW", "MEDIUM")
    assert out["evidence_refs"]["audio"]["event"]["label"] == "impact"


def test_agents_report_the_sound_class():
    out = FusionEngine(FusionConfig()).analyze(_src(_event("shout", 0.9)), T)
    res = NeuroFusionSupervisor().run(evidence_from_fusion(out))
    audio_agent = next(a for a in res["agents"] if a["agent"] == "AudioAnalysisAgent")
    assert any("Sound class: shout" in o for o in audio_agent["observations"]) and "does not prove" in audio_agent["limitations"][0]


def test_config_from_env():
    assert SoundEventConfig.from_env({"NF_SND_SILENCE_RMS": "0.01"}).silence_rms == 0.01
