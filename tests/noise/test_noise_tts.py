import json
import logging
import wave

import httpx
import pytest

from callrecall.config import Settings
from callrecall.noise import tts

KEY = "sk_FAKE_SECRET_KEY_12345"


def _settings(**kw):
    return Settings(_env_file=None, **kw)


@pytest.fixture
def env(tmp_path, monkeypatch):
    tts.reset_run()
    calls = []

    def handler(req: httpx.Request):
        calls.append(req)
        return httpx.Response(handler.status, content=b"\x01\x00" * 1600)

    handler.status = 200
    monkeypatch.setattr(tts, "_http_client",
                        lambda: httpx.Client(transport=httpx.MockTransport(handler)))
    monkeypatch.setattr(tts, "PIPER_DIR", tmp_path / "no_piper")  # fallback has no voice
    return tmp_path / "gen" / "audio", calls, handler, _settings(ELEVENLABSAPI=KEY, tts_max_chars=30)


def test_request_shape_wav_ledger_and_cache(env):
    out, calls, _, s = env
    r = tts.synthesize("hello there", out, engine="elevenlabs", settings=s)
    assert r.engine == "elevenlabs" and r.chars == 11 and not r.cached
    req = calls[0]
    assert req.headers["xi-api-key"] == KEY
    assert "output_format=pcm_16000" in str(req.url)
    assert json.loads(req.content)["model_id"] == "eleven_flash_v2_5"
    with wave.open(str(r.path)) as w:
        assert (w.getframerate(), w.getnchannels(), w.getsampwidth()) == (16000, 1, 2)
    ledger = out.parent / "tts_ledger.json"
    assert json.loads(ledger.read_text())["elevenlabs_chars"] == 11
    assert KEY not in ledger.read_text()
    again = tts.synthesize("hello there", out, engine="elevenlabs", settings=s)
    assert again.cached and len(calls) == 1


def test_budget_exhaustion_falls_back(env, caplog):
    out, calls, _, s = env
    tts.synthesize("twenty chars of text", out, engine="elevenlabs", settings=s)
    with pytest.raises(tts.TTSError) as ei:
        tts.synthesize("another twenty chars", out, engine="elevenlabs", settings=s)
    assert "budget" in str(ei.value) and KEY not in str(ei.value)
    with caplog.at_level(logging.WARNING), pytest.raises(tts.TTSError) as ei:
        tts.synthesize("another twenty chars", out, engine="auto", settings=s)  # no piper voice
    assert "Piper voice" in str(ei.value)
    assert len(calls) == 1
    assert "falling back to Piper" in caplog.text and KEY not in caplog.text


def test_401_falls_back_and_disables(env, caplog):
    out, calls, handler, s = env
    handler.status = 401
    with pytest.raises(tts.TTSError) as ei:
        tts.synthesize("hi", out, engine="elevenlabs", settings=s)
    assert "HTTP 401" in str(ei.value) and KEY not in repr(ei.value)
    with caplog.at_level(logging.WARNING), pytest.raises(tts.TTSError):
        tts.synthesize("hi again", out, engine="auto", settings=s)
    assert len(calls) == 1  # disabled after the first auth failure
    assert KEY not in caplog.text


def test_no_key_and_secret_never_in_repr(env):
    out, calls, _, s = env
    with pytest.raises(tts.TTSError, match="no ElevenLabs API key"):
        tts.synthesize("hi", out, engine="elevenlabs", settings=_settings())
    assert not calls
    assert KEY not in repr(s) and KEY not in str(s)


def test_network_error_scrubbed(env, monkeypatch):
    out, _, _, s = env

    def boom(req):
        raise httpx.ConnectError(f"failed with {KEY}", request=req)

    monkeypatch.setattr(tts, "_http_client",
                        lambda: httpx.Client(transport=httpx.MockTransport(boom)))
    with pytest.raises(tts.TTSError) as ei:
        tts.synthesize("hi", out, engine="elevenlabs", settings=s)
    assert KEY not in str(ei.value) and ei.value.__cause__ is None


@pytest.mark.skipif(not tts.piper_voices_installed(), reason="no Piper voice installed")
def test_piper_wav(tmp_path):
    s = _settings()
    r = tts.synthesize("take one tablet daily", tmp_path, engine="piper", settings=s)
    with wave.open(str(r.path)) as w:
        assert (w.getframerate(), w.getnchannels(), w.getsampwidth()) == (16000, 1, 2)
        assert w.getnframes() > 8000
    assert tts.synthesize("take one tablet daily", tmp_path, engine="piper", settings=s).cached


def test_invalid_200_body_not_cached(env, monkeypatch):
    out, _, _, s = env
    for body in (b"", bytes(3)):
        monkeypatch.setattr(tts, "_http_client", lambda b=body: httpx.Client(
            transport=httpx.MockTransport(lambda req: httpx.Response(200, content=b))))
        with pytest.raises(tts.TTSError, match="invalid audio"):
            tts.synthesize("hello", out, engine="elevenlabs", settings=s)
    assert not list(out.glob("*.wav")) and not (out.parent / "tts_ledger.json").exists()


def test_error_status_attribute_drives_fallback(env):
    out, _, handler, s = env
    handler.status = 429
    with pytest.raises(tts.TTSError) as ei:
        tts.synthesize("hi", out, engine="elevenlabs", settings=s)
    assert ei.value.status == 429 and "elevenlabs" in tts._disabled


def test_corrupt_ledger_backed_up(env, caplog):
    out, _, _, s = env
    out.parent.mkdir(parents=True)
    (out.parent / "tts_ledger.json").write_text("{not json")
    with caplog.at_level(logging.WARNING):
        tts.synthesize("hello", out, engine="elevenlabs", settings=s)
    assert json.loads((out.parent / "tts_ledger.json").read_text())["elevenlabs_chars"] == 5
    assert list(out.parent.glob("tts_ledger.corrupt.*.json"))
    assert "corrupt TTS ledger" in caplog.text

