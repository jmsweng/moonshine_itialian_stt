"""Audio loading/writing. Everything is stored as 16 kHz mono FLAC (~half the size of WAV)."""
import io
import os
import subprocess

import numpy as np
import soundfile as sf

SR = 16000


def to_mono(x):
    x = np.asarray(x, dtype=np.float32)
    if x.ndim == 2:
        # soundfile gives (frames, channels)
        x = x.mean(axis=1)
    return x


def resample(x, sr_in, sr_out=SR):
    if sr_in == sr_out:
        return x.astype(np.float32)
    from scipy.signal import resample_poly
    from math import gcd
    g = gcd(int(sr_in), int(sr_out))
    return resample_poly(x, sr_out // g, sr_in // g).astype(np.float32)


def load_audio(path_or_bytes, sr=SR):
    """Load any audio file (wav/flac/ogg via soundfile, mp3/other via ffmpeg) as float32 mono at sr."""
    try:
        src = io.BytesIO(path_or_bytes) if isinstance(path_or_bytes, (bytes, bytearray)) else path_or_bytes
        x, sr_in = sf.read(src, dtype="float32", always_2d=False)
        return resample(to_mono(x), sr_in, sr)
    except Exception:
        return load_with_ffmpeg(path_or_bytes, sr)


def load_with_ffmpeg(path_or_bytes, sr=SR):
    cmd = ["ffmpeg", "-nostdin", "-loglevel", "error", "-i", "pipe:0" if isinstance(path_or_bytes, (bytes, bytearray)) else path_or_bytes,
           "-ac", "1", "-ar", str(sr), "-f", "f32le", "pipe:1"]
    inp = path_or_bytes if isinstance(path_or_bytes, (bytes, bytearray)) else None
    out = subprocess.run(cmd, input=inp, capture_output=True, check=True).stdout
    return np.frombuffer(out, dtype=np.float32).copy()


def write_flac(path, x, sr=SR):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    x = np.clip(np.asarray(x, dtype=np.float32), -1.0, 1.0)
    tmp = path + ".tmp"
    sf.write(tmp, x, sr, format="FLAC", subtype="PCM_16")
    os.replace(tmp, path)  # atomic: a killed run never leaves half files
    return len(x) / sr


def duration(path):
    info = sf.info(path)
    return info.frames / info.samplerate


def trim_silence(x, sr=SR, top_db=40, pad_ms=150):
    """Trim leading/trailing silence (TTS output often has long tails), keep pad_ms margin."""
    import librosa
    _, (a, b) = librosa.effects.trim(x, top_db=top_db)
    pad = int(sr * pad_ms / 1000)
    return x[max(0, a - pad): min(len(x), b + pad)]


def peak_normalize(x, peak=0.9):
    m = float(np.max(np.abs(x))) if len(x) else 0.0
    return x if m < 1e-6 else (x * (peak / m)).astype(np.float32)
