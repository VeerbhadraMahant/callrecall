import wave

import numpy as np
import pytest

from callrecall.config import Settings
from callrecall.noise import stt, tts
from callrecall.noise.wer import word_error_rate


def _model_cached():
    try:
        from faster_whisper.utils import download_model

        download_model("small.en", local_files_only=True)
        return True
    except Exception:  # noqa: BLE001
        return False


@pytest.mark.skipif(not tts.piper_voices_installed(), reason="no Piper voice installed")
@pytest.mark.skipif(not _model_cached(), reason="small.en not downloaded")
def test_roundtrip(tmp_path):
    text = "Please schedule my appointment for Friday morning."
    r = tts.synthesize(text, tmp_path, engine="piper", settings=Settings(_env_file=None))
    assert word_error_rate(text, stt.transcribe(r.path, "small.en")) < 0.3
    assert stt.device_used("small.en") in {"cuda", "cpu"}


def test_read_wav_converts_rate_and_channels(tmp_path):
    f = tmp_path / "a.wav"
    with wave.open(str(f), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(8000)
        w.writeframes(np.zeros(8000 * 2, np.int16).tobytes())
    a = stt.read_wav(f)
    assert a.ndim == 1 and abs(len(a) - 16000) <= 2
    g = tmp_path / "b.wav"
    with wave.open(str(g), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(1)
        w.setframerate(16000)
        w.writeframes(bytes(100))
    with pytest.raises(ValueError, match="16-bit"):
        stt.read_wav(g)

