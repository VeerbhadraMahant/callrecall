import json

import httpx
import pytest

from callrecall.config import Settings
from callrecall.noise import tts


@pytest.fixture
def env(tmp_path, monkeypatch):
    tts.reset_run()
    seen: list[str] = []
    status: dict[str, int] = {}

    def handler(req: httpx.Request):
        voice = req.url.path.rsplit("/", 1)[-1]
        seen.append(voice)
        return httpx.Response(status.get(voice, 200), content=b"\x01\x00" * 100)

    monkeypatch.setattr(tts, "_http_client",
                        lambda: httpx.Client(transport=httpx.MockTransport(handler)))
    s = Settings(_env_file=None, ELEVENLABSAPI="k", elevenlabs_voices="va,vb", tts_max_chars=999)
    return tmp_path / "gen" / "audio", seen, status, s


@pytest.mark.parametrize("code", [402, 404])
def test_bad_voice_dropped_others_continue(env, code):
    out, seen, status, s = env
    status["va"] = code
    texts = [f"text number {i}" for i in range(12)]
    ok = failed = 0
    for t in texts:
        try:
            r = tts.synthesize(t, out, engine="elevenlabs", settings=s)
            assert r.voice == "vb"
            ok += 1
        except tts.TTSError as exc:
            assert exc.status == code
            failed += 1
    assert failed == 1 and ok == 11  # va fails once, then is never tried again
    assert seen.count("va") == 1
    assert "elevenlabs" not in tts._disabled
    ledger = json.loads((out.parent / "tts_ledger.json").read_text())
    assert ledger["elevenlabs_calls"] == ok  # the failed request is not billed


def test_all_voices_dropped_raises(env):
    out, _, status, s = env
    status["va"] = status["vb"] = 402
    for t in ("one", "two", "three", "four"):
        with pytest.raises(tts.TTSError):
            tts.synthesize(t, out, engine="elevenlabs", settings=s)
    with pytest.raises(tts.TTSError, match="every configured"):
        tts.synthesize("five", out, engine="elevenlabs", settings=s)
    assert not (out.parent / "tts_ledger.json").exists()


@pytest.mark.parametrize("code", [401, 429])
def test_auth_or_rate_limit_disables_engine(env, code):
    out, seen, status, s = env
    status["va"] = status["vb"] = code
    with pytest.raises(tts.TTSError):
        tts.synthesize("hello", out, engine="elevenlabs", settings=s)
    assert "elevenlabs" in tts._disabled
    n = len(seen)
    with pytest.raises(tts.TTSError, match="disabled"):
        tts.synthesize("other text", out, engine="elevenlabs", settings=s)
    assert len(seen) == n
