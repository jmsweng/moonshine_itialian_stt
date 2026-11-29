"""On-the-fly audio augmentation, run inside DataLoader workers (CPU, numpy/scipy).

Targets the kiosk: cheap mic, room noise, people talking nearby, push-to-talk clips that
start/stop abruptly. Nothing is written to disk.
"""
import os
import random

import numpy as np
import soundfile as sf
from scipy.signal import fftconvolve, butter, sosfilt, resample_poly

SR = 16000


def _read_list(path):
    if not path or not os.path.exists(path):
        return []
    return [l.strip() for l in open(path) if l.strip()]


class Augmenter:
    def __init__(self, cfg, noise_dir, seed=None):
        self.c = cfg
        self.rng = random.Random(seed)
        self.lists = {k: _read_list(os.path.join(noise_dir, f"list_{k}.txt"))
                      for k in ("kiosk", "noise", "babble", "music")}
        self.rirs = _read_list(os.path.join(noise_dir, "list_rir.txt"))
        mix = cfg.get("noise_mix", {})
        self.noise_kinds = [k for k in mix if self.lists.get(k)]
        self.noise_w = [mix[k] for k in self.noise_kinds]
        self._frames = {}

    def summary(self):
        return {k: len(v) for k, v in self.lists.items()} | {"rir": len(self.rirs)}

    # ---------------------------------------------------------------- helpers
    def _u(self, lo_hi):
        return self.rng.uniform(*lo_hi)

    def _segment(self, path, n):
        """Random n-sample segment of a (possibly long) file, looped if shorter, at 16 kHz."""
        try:
            info = self._frames.get(path)
            if info is None:
                i = sf.info(path)
                info = self._frames[path] = (i.frames, i.samplerate)
            frames, sr = info
            need = int(n * sr / SR) + 1
            start = self.rng.randint(0, max(0, frames - need))
            x, sr = sf.read(path, start=start, frames=need, dtype="float32", always_2d=True)
            x = x.mean(axis=1)
            if sr != SR:
                x = resample_poly(x, SR, sr).astype(np.float32)
            if len(x) < n:
                x = np.tile(x, int(np.ceil(n / max(1, len(x)))))
            return x[:n]
        except Exception:
            return None

    # ---------------------------------------------------------------- ops
    def speed(self, x):
        f = self._u(self.c.get("speed_range", [0.9, 1.1]))
        up, down = 100, int(round(100 * f))  # Kaldi-style speed perturb (tempo + pitch)
        return resample_poly(x, up, down).astype(np.float32)

    def rir(self, x):
        p = self.rng.choice(self.rirs)
        try:
            h, sr = sf.read(p, dtype="float32", always_2d=True)
        except Exception:
            return x
        h = h[:, 0]
        if sr != SR:
            h = resample_poly(h, SR, sr).astype(np.float32)
        h = h[np.argmax(np.abs(h)):]          # align on the direct path
        h = h[: int(0.8 * SR)]
        h = h / (np.sqrt(np.sum(h ** 2)) + 1e-8)
        y = fftconvolve(x, h)[: len(x)].astype(np.float32)
        return y * (np.max(np.abs(x)) / (np.max(np.abs(y)) + 1e-8))

    def noise(self, x):
        if not self.noise_kinds:
            return x
        kind = self.rng.choices(self.noise_kinds, self.noise_w)[0]
        n = self._segment(self.rng.choice(self.lists[kind]), len(x))
        if n is None:
            return x
        lo, hi = self.c.get("snr_db", [0, 25])
        if kind == "babble":
            lo = max(lo, 8)
        snr = self.rng.uniform(lo, hi)
        px = float(np.mean(x ** 2)) + 1e-10
        pn = float(np.mean(n ** 2))
        if pn < 1e-8:
            return x
        return (x + n * np.sqrt(px / (pn * 10 ** (snr / 10)))).astype(np.float32)

    def bandpass(self, x):
        lo = self.rng.uniform(80, 400)
        hi = self.rng.uniform(3400, 7600)
        sos = butter(4, [lo, hi], btype="band", fs=SR, output="sos")
        return sosfilt(sos, x).astype(np.float32)

    def gain(self, x):
        return (x * 10 ** (self._u(self.c.get("gain_db", [-15, 6])) / 20)).astype(np.float32)

    def clip(self, x):
        t = self.rng.uniform(0.25, 0.7) * (np.max(np.abs(x)) + 1e-8)
        return np.clip(x, -t, t)

    def pad(self, x):
        lo, hi = self.c.get("pad_ms", [0, 400])
        a = int(SR * self.rng.uniform(lo, hi) / 1000)
        b = int(SR * self.rng.uniform(lo, hi) / 1000)
        floor = 10 ** (self.rng.uniform(-70, -45) / 20)
        return np.concatenate([np.random.randn(a).astype(np.float32) * floor, x,
                               np.random.randn(b).astype(np.float32) * floor])

    # ---------------------------------------------------------------- main
    def __call__(self, x, synthetic=False):
        c, r = self.c, self.rng.random
        extra = c.get("synthetic_extra", 0.0) if synthetic else 0.0
        if r() < c.get("p_speed", 0) :
            x = self.speed(x)
        if r() < c.get("p_pad", 0):
            x = self.pad(x)
        if self.rirs and r() < c.get("p_rir", 0) + extra:
            x = self.rir(x)
        if r() < c.get("p_noise", 0) + extra:
            x = self.noise(x)
        if r() < c.get("p_bandpass", 0) + extra:
            x = self.bandpass(x)
        if r() < c.get("p_gain", 0):
            x = self.gain(x)
        if r() < c.get("p_clip", 0):
            x = self.clip(x)
        m = np.max(np.abs(x)) if len(x) else 0
        if m > 1.0:
            x = x / m
        return x.astype(np.float32)
