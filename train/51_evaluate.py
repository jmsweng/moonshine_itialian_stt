#!/usr/bin/env python3
"""Score a checkpoint on the real-speech eval sets.

  python train/51_evaluate.py $DATA_ROOT/runs/pilot_tiny/best --config configs/pilot_tiny.yaml
  python train/51_evaluate.py moonshine-ai/moonshine-streaming-tiny --config configs/pilot_tiny.yaml  # English baseline

Reports, per eval set: WER/CER case- and punctuation-insensitive (headline), raw WER (cased,
punctuated: what the kiosk shows), per-source WER, and hallucination signals (empty outputs,
hypotheses much longer than the reference, repeated n-grams). Writes predictions to
<checkpoint>/eval_<set>.jsonl for reading the errors yourself.
"""
import argparse
import importlib.util
import json
import os
import re
import sys

os.environ.setdefault("TORCH_BLAS_PREFER_HIPBLASLT", "0")

import torch
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from itstt import DIRS, log  # noqa: E402
from itstt import manifest as mf  # noqa: E402
from itstt.itn import normalize_numbers_it  # noqa: E402

spec = importlib.util.spec_from_file_location("trainmod", os.path.join(HERE, "50_train.py"))
trainmod = importlib.util.module_from_spec(spec)
sys.path.insert(0, HERE)
spec.loader.exec_module(trainmod)


def repeats(s, n=3):
    w = s.split()
    grams = [tuple(w[i:i + n]) for i in range(len(w) - n + 1)]
    return len(grams) - len(set(grams))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model")
    ap.add_argument("--config", required=True)
    ap.add_argument("--sets", nargs="*", help="eval set names (default: all eval_*.jsonl in the dataset dir)")
    ap.add_argument("--max-clips", type=int, default=0)
    ap.add_argument("--attn", default=None)
    ap.add_argument("--itn", action="store_true", help="apply Italian ITN number normalization to hypotheses")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    ds_dir = os.path.join(DIRS["dataset"], cfg["name"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and torch.version.hip:
        torch.backends.cudnn.enabled = False
        try:
            torch.backends.cuda.preferred_blas_library("cublas")
        except Exception:
            pass
        if cfg["train"].get("math_sdp", False):
            torch.backends.cuda.enable_flash_sdp(False)
            torch.backends.cuda.enable_mem_efficient_sdp(False)
            torch.backends.cuda.enable_math_sdp(True)
    from transformers import AutoProcessor, MoonshineStreamingForConditionalGeneration
    processor = AutoProcessor.from_pretrained(args.model)
    model = MoonshineStreamingForConditionalGeneration.from_pretrained(
        args.model, attn_implementation=args.attn or cfg["train"].get("attn_implementation", "sdpa")).to(device)
    if device == "cuda" and torch.version.hip:
        def _wrap_fp32(orig):
            def _fp32_conv(x, *a, **kw):
                with torch.autocast(device_type="cuda", enabled=False):
                    out = orig(x.float(), *a, **kw)
                return ((out[0].to(x.dtype),) + out[1:]) if isinstance(out, tuple) else out.to(x.dtype)
            return _fp32_conv
        for m in model.modules():
            if isinstance(m, torch.nn.Conv1d):
                m.forward = _wrap_fp32(m.forward)

    files = [os.path.join(ds_dir, f"eval_{s}.jsonl") for s in args.sets] if args.sets else \
        sorted(p for p in os.listdir(ds_dir) if p.startswith("eval_"))
    files = [f if os.path.isabs(f) else os.path.join(ds_dir, f) for f in files]
    summary = {}
    for f in files:
        recs = mf.read_all(f)
        if not recs:
            continue
        name = os.path.basename(f)[5:-6]
        post = normalize_numbers_it if args.itn else None
        res, hyps = trainmod.evaluate(model, processor, recs, device,
                                      max_clips=args.max_clips or None, desc=name, postprocess=post)
        n = len(hyps)
        empty = sum(1 for h in hyps if not h.strip())
        long_ = sum(1 for r, h in zip(recs, hyps) if len(h.split()) > 1.5 * len(r["text"].split()) + 3)
        rep = sum(1 for h in hyps if repeats(h) > 0)
        res.update(empty_pct=round(100 * empty / n, 2), too_long_pct=round(100 * long_ / n, 2),
                   repeated_ngram_pct=round(100 * rep / n, 2))
        summary[name] = {k: v for k, v in res.items() if k != "examples"}
        log(f"== {name} ({n} clips): WER {res['wer']}  CER {res['cer']}  raw WER {res['wer_raw']}  "
            f"empty {res['empty_pct']}%  too-long {res['too_long_pct']}%  repeats {res['repeated_ngram_pct']}%")
        out_dir = args.model if os.path.isdir(args.model) else os.path.join(DIRS["runs"], "baseline_" + re.sub(r"\W", "_", args.model))
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, f"eval_{name}.jsonl"), "w", encoding="utf-8") as o:
            for r, h in zip(recs, hyps):
                o.write(json.dumps({"id": r["id"], "ref": r["text"], "hyp": h, "source": r["source"],
                                    "duration": r["duration"]}, ensure_ascii=False) + "\n")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
