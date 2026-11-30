#!/usr/bin/env python3
"""Synthesize the text corpus with several TTS engines -> 16 kHz FLAC + manifests.

Engines (pick with --engines; each sentence is rendered by one randomly chosen engine/voice,
--renders-per-sentence N gives N different voices):
  piper   Italian Piper voices from rhasspy/piper-voices (paola-medium, riccardo-x_low, any
          others listed under it/). CPU, ONNX. Rate/noise randomized per clip.
  kokoro  Kokoro-82M Italian (if_sara, im_nicola). Speaker variety comes from "virtual
          speakers": random weighted blends of the two Italian voices, often mixed with a
          minority share of another language's voice for timbre. Apache-2.0 weights.
  xtts    OPTIONAL. Coqui XTTS-v2 voice cloning from real training-speaker reference clips
          (cv/voxpopuli train). The most speaker diversity, but slow, GPU, and the Coqui
          Public Model License is non-commercial. `pip install coqui-tts` first and check it
          runs on ROCm.

The biggest risk with synthetic data is the model learning these few voices, so keep
synthetic at 30-50% of training hours and always evaluate on real speech only.

Usage:
  python synth/30_synthesize.py --engines piper kokoro --hours 40          # pilot
  python synth/30_synthesize.py --engines piper kokoro xtts --hours 300 --weights 0.25 0.35 0.4
Resumable: clips already in manifests/tts_<engine>.jsonl are skipped.
"""
import argparse
import hashlib
import io
import os
import random
import sys
import wave
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from itstt import DIRS, ensure_dirs, log  # noqa: E402
from itstt import manifest as mf  # noqa: E402
from itstt.audio import resample, write_flac, trim_silence, peak_normalize, load_audio, SR  # noqa: E402

ENGINE = None  # per-process engine instance


# ------------------------------------------------------------------ Piper

class Piper:
    REPO = "rhasspy/piper-voices"

    def __init__(self):
        from huggingface_hub import HfApi, hf_hub_download
        files = [f for f in HfApi().list_repo_files(self.REPO) if f.startswith("it/") and f.endswith(".onnx")]
        if not files:
            raise RuntimeError("no Italian Piper voices found in " + self.REPO)
        from piper import PiperVoice
        self.voices = {}
        for f in sorted(files):
            onnx = hf_hub_download(self.REPO, f)
            hf_hub_download(self.REPO, f + ".json")
            name = os.path.basename(f)[:-5]
            self.voices[name] = PiperVoice.load(onnx)
        self.names = list(self.voices)

    def speakers(self):
        out = []
        for n in self.names:
            k = getattr(self.voices[n].config, "num_speakers", 1) or 1
            out += [f"{n}#{i}" for i in range(k)]
        return out

    def synth(self, text, speaker, rng):
        name, sid = speaker.split("#")
        v = self.voices[name]
        ls, ns, nw = rng.uniform(0.85, 1.25), rng.uniform(0.45, 0.9), rng.uniform(0.6, 1.0)
        sid = int(sid) if (getattr(v.config, "num_speakers", 1) or 1) > 1 else None
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            try:  # piper-tts >= 1.3
                from piper import SynthesisConfig
                cfg = SynthesisConfig(length_scale=ls, noise_scale=ns, noise_w_scale=nw, speaker_id=sid)
                v.synthesize_wav(text, wf, syn_config=cfg)
            except ImportError:  # older piper-tts
                v.synthesize(text, wf, length_scale=ls, noise_scale=ns, noise_w=nw, speaker_id=sid)
        return load_audio(buf.getvalue()), {"length_scale": round(ls, 3)}


# ------------------------------------------------------------------ Kokoro

class Kokoro:
    ITALIAN = ["if_sara", "im_nicola"]
    # Other-language voices mixed in at a minority weight for timbre variety.
    FOREIGN = ["ef_dora", "em_alex", "em_santa", "pf_dora", "pm_alex", "pm_santa", "ff_siwis",
               "af_heart", "af_bella", "af_nicole", "af_sarah", "am_michael", "am_adam", "am_fenrir",
               "bf_emma", "bf_isabella", "bm_george", "bm_lewis", "hf_alpha", "hm_omega"]

    def __init__(self, n_virtual=60, seed=1234, device="cpu"):
        import torch
        from kokoro import KPipeline
        if device != "cpu" and torch.version.hip:
            # Avoid MIOpen RNN HIPRTC JIT-compile failures on gfx1201
            torch.backends.cudnn.enabled = False
        torch.set_num_threads(2)
        self.pipe = KPipeline(lang_code="i", repo_id="hexgrad/Kokoro-82M", device=device)
        load = lambda n: self.pipe.load_voice(n).float().cpu()  # noqa: E731
        base = {n: load(n) for n in self.ITALIAN}
        foreign = {}
        for n in self.FOREIGN:
            try:
                foreign[n] = load(n)
            except Exception:
                pass
        r = random.Random(seed)
        self.virtual = {"kokoro:if_sara": base["if_sara"], "kokoro:im_nicola": base["im_nicola"]}
        for i in range(n_virtual):
            w = r.random()
            v = w * base["if_sara"] + (1 - w) * base["im_nicola"]
            tag = f"s{w:.2f}"
            if foreign and r.random() < 0.7:
                fn = r.choice(list(foreign))
                fw = r.uniform(0.1, 0.4)
                v = (1 - fw) * v + fw * foreign[fn]
                tag += f"+{fn}{fw:.2f}"
            self.virtual[f"kokoro:v{i:02d}:{tag}"] = v.contiguous()

    def speakers(self):
        return list(self.virtual)

    def synth(self, text, speaker, rng):
        import torch
        speed = rng.uniform(0.85, 1.2)
        chunks = [a for _, _, a in self.pipe(text, voice=self.virtual[speaker], speed=speed, split_pattern=None)]
        if not chunks:
            raise RuntimeError("kokoro produced no audio")
        x = torch.cat([torch.as_tensor(c).detach().cpu().flatten() for c in chunks]).numpy()
        return resample(x, 24000, SR), {"speed": round(speed, 3)}


# ------------------------------------------------------------------ XTTS (optional)

class XTTS:
    def __init__(self, n_refs=300, seed=99, device="cuda"):
        from TTS.api import TTS
        self.tts = TTS("tts_models/multilingual/multi-dataset/xtts_v2").to(device)
        self.refs = self._pick_refs(n_refs, seed)
        if not self.refs:
            raise RuntimeError("no reference clips: import cv/voxpopuli train first")

    @staticmethod
    def _pick_refs(n, seed):
        cands = {}
        for src in ("cv_train", "voxpopuli_train"):
            p = os.path.join(DIRS["manifests"], f"{src}.jsonl")
            for r in mf.read_all(p):
                if 4.0 <= r["duration"] <= 10.0:
                    cands.setdefault(r["speaker"], r["audio"])
        r = random.Random(seed)
        keys = sorted(cands)
        r.shuffle(keys)
        return {f"xtts:{k}": cands[k] for k in keys[:n]}

    def speakers(self):
        return list(self.refs)

    def synth(self, text, speaker, rng):
        wav = self.tts.tts(text=text, speaker_wav=self.refs[speaker], language="it",
                           speed=rng.uniform(0.9, 1.15))
        return resample(np.asarray(wav, dtype=np.float32), 24000, SR), {}


ENGINES = {"piper": Piper, "kokoro": Kokoro, "xtts": XTTS}


# ------------------------------------------------------------------ workers

def init_worker(engine, kw):
    global ENGINE
    ENGINE = ENGINES[engine](**kw)


def list_speakers(engine, kw):
    init_worker(engine, kw)
    return ENGINE.speakers()


def render(job):
    rid, text, tts_text, speaker, engine, out_path, seed = job
    rng = random.Random(seed)
    try:
        x, extra = ENGINE.synth(tts_text, speaker, rng)
    except Exception as e:
        return None, f"{type(e).__name__}: {e}"
    x = trim_silence(x)
    d = len(x) / SR
    if d < 0.4 or d > 30:
        return None, f"bad duration {d:.1f}s"
    # Sanity check: roughly 2-25 characters per second of speech
    cps = len(tts_text) / d
    if cps < 2 or cps > 30:
        return None, f"implausible rate {cps:.1f} chars/s"
    write_flac(out_path, peak_normalize(x, rng.uniform(0.5, 0.95)))
    return {"id": rid, "audio": out_path, "text": text, "tts_text": tts_text, "duration": round(d, 3),
            "source": f"tts_{engine}", "kind": "synthetic", "split": "train", "speaker": speaker,
            "text_style": "cased", **extra}, None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus", default=os.path.join(DIRS["text"], "corpus.jsonl"))
    ap.add_argument("--engines", nargs="+", default=["piper", "kokoro"], choices=list(ENGINES))
    ap.add_argument("--weights", nargs="*", type=float, help="share of sentences per engine")
    ap.add_argument("--hours", type=float, default=40, help="target synthetic hours across engines")
    ap.add_argument("--renders-per-sentence", type=int, default=1)
    ap.add_argument("--llm-share", type=float, default=0.6,
                    help="fraction of rendered sentences drawn from in-domain LLM text")
    ap.add_argument("--workers", type=int, default=int(os.environ.get("NUM_WORKERS", os.cpu_count() or 4)))
    ap.add_argument("--kokoro-device", default="cpu")
    ap.add_argument("--xtts-device", default="cuda")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    ensure_dirs()

    corpus = mf.read_all(args.corpus)
    if not corpus:
        sys.exit(f"!! empty corpus {args.corpus}; run text/22_prepare_text.py")
    rng = random.Random(args.seed)
    in_domain = lambda r: r["origin"] == "llm" or r["origin"].startswith("extra")  # noqa: E731
    llm = [r for r in corpus if in_domain(r)]
    gen = [r for r in corpus if not in_domain(r)]
    rng.shuffle(llm)
    rng.shuffle(gen)
    # ~ 2.6 s per sentence on average for short conversational text
    n_needed = int(args.hours * 3600 / 2.6 / args.renders_per_sentence)
    n_llm = min(len(llm), int(n_needed * args.llm_share))
    picked = llm[:n_llm] + gen[:max(0, n_needed - n_llm)]
    rng.shuffle(picked)
    log(f"rendering {len(picked)} sentences x{args.renders_per_sentence} "
        f"({n_llm} in-domain) for ~{args.hours} h")

    weights = args.weights or [1.0] * len(args.engines)
    assert len(weights) == len(args.engines), "--weights must match --engines"
    kw = {"piper": {}, "kokoro": {"device": args.kokoro_device}, "xtts": {"device": args.xtts_device}}

    assignment = {e: [] for e in args.engines}
    for r in picked:
        for k in range(args.renders_per_sentence):
            e = rng.choices(args.engines, weights)[0]
            assignment[e].append((r, k))

    for engine, items in assignment.items():
        if not items:
            continue
        man = os.path.join(DIRS["manifests"], f"tts_{engine}.jsonl")
        done = mf.existing_ids(man)
        log(f"-- {engine}: listing voices")
        with ProcessPoolExecutor(1) as ex:
            speakers = ex.submit(list_speakers, engine, kw[engine]).result()
        log(f"   {len(speakers)} voices: {speakers[:6]}{' ...' if len(speakers) > 6 else ''}")
        jobs = []
        for r, k in items:
            rid = f"{engine}:{r['id']}:{k}"
            if rid in done:
                continue
            h = int(hashlib.sha1(rid.encode()).hexdigest()[:8], 16)
            spk = speakers[h % len(speakers)]
            out = os.path.join(DIRS["audio"], f"tts_{engine}", rid.split(":")[1][-2:],
                               rid.replace(":", "_") + ".flac")
            jobs.append((rid, r["text"], r["tts_text"], spk, engine, out, h))
        workers = 1 if (engine == "xtts" or (engine == "kokoro" and args.kokoro_device != "cpu")) else args.workers
        log(f"   {len(jobs)} clips to render with {workers} workers ({len(done)} already done)")
        from tqdm import tqdm
        errors = 0
        with mf.Writer(man) as w, ProcessPoolExecutor(workers, initializer=init_worker,
                                                      initargs=(engine, kw[engine])) as ex:
            futs = [ex.submit(render, j) for j in jobs]
            for fu in tqdm(as_completed(futs), total=len(futs), desc=engine):
                rec, err = fu.result()
                if rec:
                    w.write(rec)
                else:
                    errors += 1
                    if errors <= 10:
                        log("   skip:", err)
        recs = mf.read_all(man)
        log(f"   {engine}: {len(recs)} clips, {mf.hours(recs):.1f} h total ({errors} skipped this run)")


if __name__ == "__main__":
    main()
