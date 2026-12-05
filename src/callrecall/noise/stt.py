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


def transcribe(path: str | Path, model: str = "small.en") -> str:
    m, _ = load_model(model)
    # our WAVs are already 16 kHz mono int16; reading them directly avoids PyAV, whose 19.x
    # release breaks faster-whisper 1.2.1's own decoder (metadata_errors kwarg)
    with wave.open(str(path)) as w:
        audio = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768
    segs, _ = m.transcribe(audio, language="en", vad_filter=False, beam_size=5,
                           condition_on_previous_text=False)
    return " ".join(s.text.strip() for s in segs).strip()
