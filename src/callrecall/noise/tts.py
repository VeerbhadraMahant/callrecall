"""Text to speech: ElevenLabs (budgeted, cached) with a local Piper fallback.

Budget: `settings.tts_max_chars` is a per-run limit (characters sent since the process started
or `reset_run()`), while the ledger at `<out_dir>/../tts_ledger.json` is cumulative across runs.

The API key is only ever read via get_secret_value() when building the request header; no error
message, log line, ledger or cache file contains it.
"""

import hashlib
import json
import logging
import os
import time
import wave
from dataclasses import dataclass
from pathlib import Path

import httpx
import numpy as np

from callrecall.config import Settings
from callrecall.noise.confusions import ROOT

log = logging.getLogger("callrecall.noise.tts")

DEFAULT_AUDIO_DIR = ROOT / "data" / "generated" / "audio"
PIPER_DIR = ROOT / "models" / "piper"
SAMPLE_RATE = 16_000
EL_URL = "https://api.elevenlabs.io/v1/text-to-speech/{voice}?output_format=pcm_16000"
EL_MODEL = "eleven_flash_v2_5"
PIPER_BASE = "https://huggingface.co/rhasspy/piper-voices/resolve/main"


class TTSError(RuntimeError):
    def __init__(self, message: str, status: int | None = None):
        super().__init__(message)
        self.status = status  # HTTP status when the failure came from the API


@dataclass(frozen=True)
class SynthResult:
    path: Path
    engine: str
    voice: str
    chars: int
    cached: bool = False  # True when no synthesis (and no billing) happened


# per-process state: chars sent this run, and engines that failed with auth/quota errors
_run_chars = 0
_disabled: set[str] = set()
_bad_voices: set[str] = set()  # voices that returned 402 or 404 this run


def reset_run() -> None:
    global _run_chars
    _run_chars = 0
    _disabled.clear()
    _bad_voices.clear()


def _http_client() -> httpx.Client:  # tests replace this to inject a MockTransport
    return httpx.Client(timeout=60.0)


def _pick(voices: list[str], text: str) -> str:
    """Deterministic rotation so a given text always maps to the same voice (cache friendly)."""
    return voices[int(hashlib.sha256(text.encode()).hexdigest(), 16) % len(voices)]


def _write_wav(path: Path, pcm: bytes, rate: int = SAMPLE_RATE) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with wave.open(str(tmp), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm)
    tmp.replace(path)


def _cache_path(out_dir: Path, engine: str, voice: str, text: str) -> Path:
    return out_dir / (hashlib.sha256(f"{engine}\0{voice}\0{text}".encode()).hexdigest() + ".wav")


def _ledger_add(out_dir: Path, chars: int) -> None:
    f = out_dir.parent / "tts_ledger.json"
    d = {}
    if f.exists():
        try:
            d = json.loads(f.read_text(encoding="utf-8"))
        except ValueError:
            d = None
        if not isinstance(d, dict):
            bad = f.with_name(f"tts_ledger.corrupt.{int(time.time())}.json")
            os.replace(f, bad)
            log.warning("corrupt TTS ledger moved to %s; starting a new one", bad.name)
            d = {}
    d["elevenlabs_chars"] = d.get("elevenlabs_chars", 0) + chars
    d["elevenlabs_calls"] = d.get("elevenlabs_calls", 0) + 1
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_suffix(".tmp")
    tmp.write_text(json.dumps(d, indent=1), encoding="utf-8")
    os.replace(tmp, f)


def _elevenlabs(text: str, voice: str, key: str) -> bytes:
    try:
        with _http_client() as client:
            r = client.post(EL_URL.format(voice=voice), headers={"xi-api-key": key},
                            json={"text": text, "model_id": EL_MODEL})
    except httpx.HTTPError as exc:
        raise TTSError(f"ElevenLabs request failed: {type(exc).__name__}") from None
    if r.status_code != 200:
        raise TTSError(f"ElevenLabs request failed: HTTP {r.status_code}", r.status_code)
    if not r.content or len(r.content) % 2:
        raise TTSError("ElevenLabs returned an invalid audio body (empty or odd length)")
    return r.content


def _try_elevenlabs(text: str, out_dir: Path, voice: str | None, s: Settings) -> SynthResult:
    """Raise TTSError when ElevenLabs cannot be used (no key, budget, auth/quota, network)."""
    global _run_chars
    if voice is None:
        live = [v for v in s.elevenlabs_voices.split(",") if v and v not in _bad_voices]
        if not live:
            raise TTSError("every configured ElevenLabs voice was dropped this run")
        voice = _pick(live, text)
    path = _cache_path(out_dir, "elevenlabs", voice, text)
    if path.exists():
        return SynthResult(path, "elevenlabs", voice, len(text), cached=True)
    if s.elevenlabs_api_key is None:
        raise TTSError("no ElevenLabs API key configured")
    if "elevenlabs" in _disabled:
        raise TTSError("ElevenLabs disabled after an earlier auth or quota error")
    if _run_chars + len(text) > s.tts_max_chars:
        raise TTSError(f"ElevenLabs character budget of {s.tts_max_chars} used up")
    try:
        pcm = _elevenlabs(text, voice, s.elevenlabs_api_key.get_secret_value())
    except TTSError as exc:
        if exc.status in (402, 404):  # paid_plan_required / voice_not_found: this voice only
            _bad_voices.add(voice)
        elif exc.status in (401, 403, 429):
            _disabled.add("elevenlabs")
        raise
    _write_wav(path, pcm)  # cache first, then account for it
    _run_chars += len(text)
    _ledger_add(out_dir, len(text))
    return SynthResult(path, "elevenlabs", voice, len(text))


def piper_voices_installed() -> list[str]:
    return sorted(p.stem for p in PIPER_DIR.glob("*.onnx")) if PIPER_DIR.exists() else []


_piper_loaded: dict[str, object] = {}


def _piper(text: str, out_dir: Path, voice: str | None, s: Settings) -> SynthResult:
    if voice is None:
        wanted = [v for v in s.piper_voices.split(",") if v]
        have = [v for v in wanted if v in piper_voices_installed()] or piper_voices_installed()
        if not have:
            raise TTSError("no Piper voice installed; run `callrecall noise download-voices`")
        voice = _pick(have, text)
    path = _cache_path(out_dir, "piper", voice, text)
    if path.exists():
        return SynthResult(path, "piper", voice, len(text), cached=True)
    model = PIPER_DIR / f"{voice}.onnx"
    if not model.exists():
        raise TTSError(f"Piper voice {voice} not installed; run `callrecall noise download-voices`")
    if voice not in _piper_loaded:
        from piper_tts import PiperVoice

        _piper_loaded[voice] = PiperVoice.load(model)
    pv = _piper_loaded[voice]
    chunks = list(pv.synthesize(text))
    if not chunks:
        raise TTSError("Piper produced no audio")
    audio = np.concatenate([c.audio_int16_array for c in chunks]).astype(np.int16)
    rate = pv.config.sample_rate
    if rate != SAMPLE_RATE:
        from scipy.signal import resample_poly

        g = np.gcd(rate, SAMPLE_RATE)
        audio = np.clip(resample_poly(audio.astype(np.float32), SAMPLE_RATE // g, rate // g),
                        -32768, 32767).astype(np.int16)
    _write_wav(path, audio.tobytes())
    return SynthResult(path, "piper", voice, len(text))


def synthesize(text: str, out_dir: str | Path | None = None, *, engine: str = "auto",
               voice: str | None = None, settings: Settings | None = None) -> SynthResult:
    """Write 16 kHz mono 16-bit WAV for text. engine: auto | elevenlabs | piper."""
    s = settings or Settings()
    out = Path(out_dir) if out_dir else DEFAULT_AUDIO_DIR
    if engine == "piper":
        return _piper(text, out, voice, s)
    if engine == "elevenlabs":
        return _try_elevenlabs(text, out, voice, s)
    if engine != "auto":
        raise ValueError(f"unknown engine {engine!r}")
    try:
        return _try_elevenlabs(text, out, voice, s)
    except TTSError as exc:
        log.warning("falling back to Piper: %s", exc)
        return _piper(text, out, None, s)


def download_piper_voices(names: list[str] | None = None) -> list[Path]:
    """Fetch voices (model + config) from rhasspy/piper-voices into models/piper/."""
    names = names or [v for v in Settings().piper_voices.split(",") if v]
    PIPER_DIR.mkdir(parents=True, exist_ok=True)
    done = []
    with httpx.Client(timeout=300.0, follow_redirects=True) as client:
        for name in names:
            lang, speaker, quality = name.split("-")
            base = f"{PIPER_BASE}/{lang.split('_')[0]}/{lang}/{speaker}/{quality}/{name}"
            for suffix in (".onnx", ".onnx.json"):
                dest = PIPER_DIR / f"{name}{suffix}"
                if dest.exists():
                    continue
                r = client.get(base + suffix)
                r.raise_for_status()
                dest.write_bytes(r.content)
            done.append(PIPER_DIR / f"{name}.onnx")
    return done
