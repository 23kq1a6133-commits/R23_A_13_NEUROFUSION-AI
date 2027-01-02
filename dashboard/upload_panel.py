from __future__ import annotations

import io
import math
import os
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import soundfile as sf
import streamlit as st
from scipy.signal import resample_poly

from neurofusion.audio import AudioEventMonitor, classifier_from_env
from neurofusion.vision import PersonDetector, draw
from dashboard.detection_panel import get_detection

MAX_AUDIO_BYTES = 25 * 1024 * 1024
MAX_AUDIO_SECONDS = 120
MAX_VIDEO_BYTES = 100 * 1024 * 1024
MAX_VIDEO_FRAMES = 60
TARGET_SAMPLE_RATE = 16000
VIDEO_EXTENSIONS = ["mp4", "avi", "mov", "mkv"]


def decode_audio_bytes(payload: bytes):
    if not payload or len(payload) > MAX_AUDIO_BYTES:
        raise ValueError("Audio file is empty or exceeds the 25 MB limit.")
    try:
        audio, sample_rate = sf.read(
            io.BytesIO(payload), dtype="float32", always_2d=True
        )
    except Exception as exc:
        raise ValueError("Could not decode this audio file. Please upload a valid WAV file.") from exc

    if audio.size == 0 or sample_rate <= 0:
        raise ValueError("The audio file contains no usable audio.")
    if audio.shape[1] > 8 or not np.all(np.isfinite(audio)):
        raise ValueError("Audio format is invalid or has too many channels.")
    if len(audio) / sample_rate > MAX_AUDIO_SECONDS:
        raise ValueError("Please upload audio that is 120 seconds or shorter.")

    if sample_rate != TARGET_SAMPLE_RATE:
        divisor = math.gcd(int(sample_rate), TARGET_SAMPLE_RATE)
        audio = resample_poly(
            audio, TARGET_SAMPLE_RATE // divisor, int(sample_rate) // divisor, axis=0
        ).astype(np.float32)
        sample_rate = TARGET_SAMPLE_RATE

    return np.asarray(audio, dtype=np.float32), int(sample_rate)


def analyze_audio_bytes(payload: bytes):
    audio, sample_rate = decode_audio_bytes(payload)
    monitor = AudioEventMonitor(
        classifier=classifier_from_env(), window_s=1.0, min_window_s=0.4
    )
    chunk_size = max(1, sample_rate // 2)
    events = []

    for start in range(0, len(audio), chunk_size):
        block = audio[start:start + chunk_size]
        chunk = SimpleNamespace(
            data=block,
            sample_rate=sample_rate,
            timestamp=time.time() + start / sample_rate,
        )
        event = monitor.feed(chunk)
        if event is not None:
            events.append(event)

    return {
        "sample_rate": sample_rate,
        "duration": len(audio) / sample_rate,
        "channels": audio.shape[1],
        "events": events,
    }


def analyze_video_upload(payload: bytes, suffix: str, manager, user_id: str):
    if not payload or len(payload) > MAX_VIDEO_BYTES:
        raise ValueError("Video file is empty or exceeds the 100 MB limit.")
    if suffix.lower() not in {".mp4", ".avi", ".mov", ".mkv"}:
        raise ValueError("Unsupported video format.")

    holder, _, warning = get_detection(manager, user_id)
    if warning:
        st.warning(warning)
    if not holder.config.enabled:
        raise ValueError("Person detection is disabled in the current configuration.")

    if holder.model is None:
        holder.load()

    temp_path = None
    capture = None
    try:
        with tempfile.NamedTemporaryFile(suffix=suffix.lower(), delete=False) as temp:
            temp.write(payload)
            temp_path = temp.name

        capture = cv2.VideoCapture(temp_path)
        if not capture.isOpened():
            raise ValueError("OpenCV could not open this video file.")

        total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        stride = max(1, math.ceil(total_frames / MAX_VIDEO_FRAMES))
        detector = PersonDetector(holder)
        detector.reset()

        processed = 0
        total_people = 0
        latest_image = None
        latest_result = None
        frame_index = 0

        while processed < MAX_VIDEO_FRAMES:
            ok, frame = capture.read()
            if not ok:
                break
            if frame_index % stride == 0:
                result = detector.detect(
                    frame,
                    camera_id="uploaded-video",
                    sequence=frame_index,
                    timestamp=time.time(),
                )
                latest_image = draw(frame, result)
                latest_result = result
                total_people += result.person_count
                processed += 1
            frame_index += 1

        if processed == 0:
            raise ValueError("No readable frames were found in this video.")

        return {
            "frames": processed,
            "total_frames": total_frames or frame_index,
            "people_detected": total_people,
            "latest_count": latest_result.person_count,
            "image": latest_image,
            "result": latest_result,
        }
    finally:
        if capture is not None:
            capture.release()
        if temp_path and os.path.exists(temp_path):
            os.unlink(temp_path)


def render_uploads(manager):
    st.header("Media Uploads")
    st.caption(
        "Analyze uploaded audio and video separately from live monitoring. "
        "Uploads are processed temporarily and are not added to live fusion."
    )

    audio_tab, video_tab = st.tabs(["Audio upload", "Video upload"])

    with audio_tab:
        audio_file = st.file_uploader(
            "Upload a WAV audio file",
            type=["wav"],
            key="nf_audio_upload",
        )
        if audio_file is not None:
            st.caption(f"{audio_file.name} · {audio_file.size / 1024:.1f} KB")
            if st.button("Analyze audio", key="nf_analyze_audio"):
                try:
                    with st.spinner("Analyzing audio..."):
                        report = analyze_audio_bytes(audio_file.getvalue())
                    st.success("Audio analysis completed.")
                    a, b, c = st.columns(3)
                    a.metric("Duration", f"{report['duration']:.1f} s")
                    b.metric("Sample rate", f"{report['sample_rate']} Hz")
                    c.metric("Channels", report["channels"])
                    if report["events"]:
                        st.table([
                            {
                                "Sound class": event.label,
                                "Strength": f"{event.score:.2f}",
                                "Source": event.source,
                            }
                            for event in report["events"][-10:]
                        ])
                        st.caption(
                            "Sound classifications are indicators for human review, "
                            "not proof of an emergency."
                        )
                    else:
                        st.info("The recording was too short to produce a sound classification.")
                except Exception as exc:
                    st.error(f"Audio analysis failed: {exc}")

    with video_tab:
        video_file = st.file_uploader(
            "Upload a video file",
            type=VIDEO_EXTENSIONS,
            key="nf_video_upload",
        )
        if video_file is not None:
            st.caption(f"{video_file.name} · {video_file.size / (1024 * 1024):.1f} MB")
            if st.button("Analyze video", key="nf_analyze_video"):
                try:
                    with st.spinner("Loading the detection model and analyzing sampled frames..."):
                        report = analyze_video_upload(
                            video_file.getvalue(),
                            Path(video_file.name).suffix,
                            manager,
                            st.session_state.get("auth_user_id", "anonymous"),
                        )
                    st.success("Video analysis completed.")
                    a, b, c = st.columns(3)
                    a.metric("Frames analyzed", report["frames"])
                    b.metric("People detected (summed across sampled frames)", report["people_detected"])
                    c.metric("People in last sampled frame", report["latest_count"])
                    st.image(
                        cv2.cvtColor(report["image"], cv2.COLOR_BGR2RGB),
                        caption="Last analyzed frame",
                    )
                    st.caption(
                        "At most 60 sampled frames are analyzed. Summed detections "
                        "are frame-level observations, not unique people."
                    )
                except Exception as exc:
                    st.error(f"Video analysis failed: {exc}")
