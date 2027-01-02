import io

import numpy as np
import pytest
import soundfile as sf

from dashboard.upload_panel import decode_audio_bytes


def test_decode_audio_wav_and_resample():
    buffer = io.BytesIO()
    audio = np.zeros((8000, 1), dtype=np.float32)
    sf.write(buffer, audio, 8000, format="WAV")
    decoded, sample_rate = decode_audio_bytes(buffer.getvalue())
    assert sample_rate == 16000
    assert decoded.shape[1] == 1
    assert len(decoded) == 16000


def test_decode_audio_rejects_empty_upload():
    with pytest.raises(ValueError):
        decode_audio_bytes(b"")


def test_decode_audio_rejects_invalid_file():
    with pytest.raises(ValueError):
        decode_audio_bytes(b"not a real WAV file")
