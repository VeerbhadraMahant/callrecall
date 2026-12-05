"""Speech to text with faster-whisper (GPU when it works, CPU int8 otherwise)."""

import logging
import os
import wave
from functools import lru_cache
from pathlib import Path

import numpy as np

log = logging.getLogger("callrecall.noise.stt")

_dll_dirs: list = []  # keep add_dll_directory handles alive


def _add_torch_dlls() -> None:
    """ctranslate2 needs cublas/cudnn DLLs; torch ships them in its lib dir."""
    if os.name != "nt":
        return
    try:
        import torch

        lib = Path(torch.__file__).parent / "lib"
        if lib.is_dir():
            _dll_dirs.append(os.add_dll_directory(str(lib)))
            os.environ["PATH"] = f"{lib}{os.pathsep}{os.environ.get('PATH', '')}"
    except Exception as exc:  # noqa: BLE001 - best effort; CPU fallback follows
        log.warning("could not expose torch CUDA DLLs: %s", exc)


@lru_cache(maxsize=2)
def load_model(name: str = "small.en"):
    """Return (WhisperModel, device). Loaded once per name; device is 'cuda' or 'cpu'."""
    from faster_whisper import WhisperModel

    _add_torch_dlls()
    try:
        model = WhisperModel(name, device="cuda", compute_type="float16")
        # CUDA libraries load lazily, so prove it works before trusting it
        segs, _ = model.transcribe(np.zeros(16_000, dtype=np.float32), language="en")
        list(segs)
        return model, "cuda"
    except Exception as exc:  # noqa: BLE001
        log.warning("Whisper on CUDA unavailable (%s); using CPU int8", str(exc)[:200])
    return WhisperModel(name, device="cpu", compute_type="int8"), "cpu"


def device_used(name: str = "small.en") -> str:
    return load_model(name)[1]


def read_wav(path: str | Path) -> np.ndarray:
    """Float32 mono 16 kHz samples; converts 16-bit WAVs of other rates/channels."""
    with wave.open(str(path)) as w:
        ch, width, rate = w.getnchannels(), w.getsampwidth(), w.getframerate()
        raw = w.readframes(w.getnframes())
    if width != 2:
        raise ValueError(f"{path}: expected 16-bit PCM WAV, got {8 * width}-bit")
    audio = np.frombuffer(raw, np.int16).astype(np.float32) / 32768
    if ch > 1:
        audio = audio[: len(audio) // ch * ch].reshape(-1, ch).mean(axis=1)
    if rate != 16_000:
        from math import gcd

        from scipy.signal import resample_poly

        g = gcd(rate, 16_000)
        audio = resample_poly(audio, 16_000 // g, rate // g).astype(np.float32)
    return audio


def transcribe(path: str | Path, model: str = "small.en") -> str:
    m, _ = load_model(model)
    # reading the WAV ourselves avoids PyAV, whose 19.x release breaks faster-whisper 1.2.1's
    # own decoder (metadata_errors kwarg)
    segs, _ = m.transcribe(read_wav(path), language="en", vad_filter=False, beam_size=5,
                           condition_on_previous_text=False)
    return " ".join(s.text.strip() for s in segs).strip()
