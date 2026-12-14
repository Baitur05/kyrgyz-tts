"""Синтез кыргызской речи: AkylAI tts-mini (Matcha-TTS + HiFi-GAN), CPU."""
import os, sys, re, time, threading, subprocess, typing, collections, functools

sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "stubs"), os.path.dirname(os.path.abspath(__file__))]

# espeak-ng из pip (espeakng-loader), без apt; если пакета нет — системный espeak-ng
try:
    import espeakng_loader
    os.environ.setdefault("PHONEMIZER_ESPEAK_LIBRARY", espeakng_loader.get_library_path())
    os.environ.setdefault("ESPEAK_DATA_PATH", espeakng_loader.get_data_path())
except ImportError:
    pass

import numpy as np
import torch
from omegaconf import DictConfig, ListConfig
from omegaconf.base import ContainerMetadata, Metadata
from omegaconf.nodes import AnyNode

# Чекпоинт — pickle: грузим только с weights_only и белым списком классов
torch.serialization.add_safe_globals([DictConfig, ListConfig, ContainerMetadata, Metadata, AnyNode,
                                      typing.Any, collections.defaultdict, dict, list, int,
                                      functools.partial, torch.optim.Adam])
torch.set_num_threads(int(os.environ.get("TTS_THREADS", "2")))

from matcha.cli import load_matcha, load_hifigan, process_text, to_waveform  # noqa: E402
from matcha.hifigan.denoiser import Denoiser  # noqa: E402

MODELS = os.environ.get("MODEL_DIR", "/models")
SR = 22050

model = load_matcha("akyl_ai", f"{MODELS}/akyl_ai.ckpt", "cpu")
vocoder = load_hifigan(f"{MODELS}/generator_v1", "cpu")
denoiser = Denoiser(vocoder, mode="zeros")
lock = threading.Lock()

ONES = "нөл бир эки үч төрт беш алты жети сегиз тогуз".split()
TENS = ["", "он", "жыйырма", "отуз", "кырк", "элүү", "алтымыш", "жетимиш", "сексен", "токсон"]


def num_ky(n: int) -> str:
    if n < 10:
        return ONES[n]
    if n < 100:
        t, o = divmod(n, 10)
        return TENS[t] + (" " + ONES[o] if o else "")
    if n < 1000:
        h, r = divmod(n, 100)
        return ((ONES[h] + " " if h > 1 else "") + "жүз" + (" " + num_ky(r) if r else "")).strip()
    return " ".join(ONES[int(d)] for d in str(n))


def normalize(text: str) -> str:
    text = re.sub(r"\d+", lambda m: num_ky(int(m.group())), text)
    text = re.sub(r"[^\w\s.,!?;:\-—()«»\"'ңөүҢӨҮёЁ]", " ", text)
    return re.sub(r"\s+", " ", text).strip()




def _encode_mp3(wav) -> bytes:
    """float32 [-1..1] → mp3 64 кбит/с. Громкость: RMS к −18 dBFS, пик не выше −1.5 dBFS."""
    wav = np.asarray(wav, dtype=np.float32)
    rms = float(np.sqrt(np.mean(wav ** 2))) or 1e-9
    gain = min(10 ** (-18 / 20) / rms, 10 ** (-1.5 / 20) / (float(np.abs(wav).max()) or 1e-9))
    pcm = (np.clip(wav * gain, -1, 1) * 32767).astype("<i2").tobytes()
    try:
        import lameenc
        enc = lameenc.Encoder()
        enc.set_bit_rate(64); enc.set_in_sample_rate(SR); enc.set_channels(1); enc.set_quality(2)
        return enc.encode(pcm) + enc.flush()
    except ImportError:
        return subprocess.run(
            ["ffmpeg", "-loglevel", "error", "-f", "s16le", "-ar", str(SR), "-ac", "1", "-i", "pipe:0",
             "-b:a", "64k", "-f", "mp3", "pipe:1"], input=pcm, capture_output=True, check=True).stdout


def synth_mp3(text: str, rate: float = 1.0) -> bytes:
    """Текст → mp3 (22 кГц, 64 кбит/с, выровненная громкость)."""
    text = normalize(text)
    if not text:
        raise ValueError("empty text")
    with lock, torch.inference_mode():
        x = process_text(0, text, "cpu")
        out = model.synthesise(x["x"], x["x_lengths"], n_timesteps=10, temperature=0.667,
                               spks=None, length_scale=1.0 / rate)
        wav = to_waveform(out["mel"], vocoder, denoiser).numpy()
    return _encode_mp3(wav)
