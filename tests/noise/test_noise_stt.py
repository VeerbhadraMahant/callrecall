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
