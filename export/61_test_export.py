#!/usr/bin/env python3
"""Load an exported model with moonshine-voice's Transcriber (as the Pi will) and score it.

  python export/61_test_export.py $DATA_ROOT/export/<run>/ort tiny [--n 100]

Uses the FLEURS test manifest. Compare the WER here with train/51_evaluate.py on the same
checkpoint: a big gap means the export or quantization broke something.
Also prints compute seconds per second of audio on this CPU (the Pi will be slower).
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from itstt import DIRS, log  # noqa: E402
from itstt import manifest as mf  # noqa: E402
from itstt.textnorm import normalize_for_wer  # noqa: E402


def transcribe_fn(model_dir, size):
    import moonshine_voice as mv
    try:
        from moonshine_voice import Transcriber, ModelArch
    except ImportError:
        from moonshine_voice.moonshine_api import Transcriber, ModelArch
    arch = getattr(ModelArch, {"tiny": "TINY_STREAMING", "small": "SMALL_STREAMING"}[size])
    t = Transcriber(model_path=model_dir, model_arch=arch)
    log("   loaded", type(t).__name__, "methods:", [m for m in dir(t) if "transcri" in m])

    def run(audio):
        out = t.transcribe_without_streaming(list(map(float, audio)), 16000)
        lines = getattr(out, "lines", None)
        if lines is not None:
            return " ".join(getattr(l, "text", str(l)) for l in lines).strip()
        return str(out).strip()
    return run


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir")
    ap.add_argument("size", choices=["tiny", "small"])
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--manifest", default=os.path.join(DIRS["manifests"], "fleurs_test.jsonl"))
    args = ap.parse_args()
    import jiwer
    import soundfile as sf
    from tqdm import tqdm
    run = transcribe_fn(args.model_dir, args.size)
    recs = mf.read_all(args.manifest)[: args.n]
    refs, hyps, audio_s, comp_s = [], [], 0.0, 0.0
    for r in tqdm(recs, desc="transcribe", unit="clip"):
        x, _ = sf.read(r["audio"], dtype="float32")
        t = time.time()
        h = run(x)
        comp_s += time.time() - t
        audio_s += len(x) / 16000
        refs.append(normalize_for_wer(r["text"]))
        hyps.append(normalize_for_wer(h) or "<empty>")
    for r, h in list(zip(refs, hyps))[:5]:
        log(f"   ref: {r}\n   hyp: {h}")
    log(f"== exported model, {len(recs)} FLEURS test clips: WER {100*jiwer.wer(refs, hyps):.2f}  "
        f"CER {100*jiwer.cer(refs, hyps):.2f}  compute {comp_s/audio_s:.3f} s per s of audio (this CPU)")


if __name__ == "__main__":
    main()
