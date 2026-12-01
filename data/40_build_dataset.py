#!/usr/bin/env python3
"""Assemble train / valid / eval manifests from per-source manifests, per a config.

  python data/40_build_dataset.py configs/pilot_tiny.yaml [--hf]

Writes $DATA_ROOT/dataset/<name>/:
  train.jsonl            mixed real + synthetic, capped per source and by synthetic_share
  valid.jsonl            real only (checkpoint selection)
  eval_<name>.jsonl      real only (final scores)
  stats.json             hours/clips per source and split, leakage counts
  hf/                    (--hf) Hugging Face `datasets` copy with audio/text/source columns

Leakage guards (train side is filtered, eval is never touched):
  - any train clip whose normalized text equals a valid/eval sentence is dropped
  - any real train clip whose speaker appears in valid/eval is dropped
"""
import argparse
import json
import os
import random
import sys
from collections import defaultdict

import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from itstt import DIRS, ensure_dirs, log  # noqa: E402
from itstt import manifest as mf  # noqa: E402
from itstt.itn import normalize_numbers_it  # noqa: E402
from itstt.textnorm import dedupe_key  # noqa: E402


def load_source(name, split):
    base = os.path.join(DIRS["manifests"], f"{name}_{split}")
    for p in (base + ".restored.jsonl", base + ".jsonl"):
        if os.path.exists(p):
            return mf.read_all(p), p
    if name.startswith("tts_"):
        p = os.path.join(DIRS["manifests"], f"{name}.jsonl")
        if os.path.exists(p):
            return mf.read_all(p), p
    return [], None


def load_named(manifest_name):
    p = os.path.join(DIRS["manifests"], f"{manifest_name}.jsonl")
    return (mf.read_all(p), p) if os.path.exists(p) else ([], None)


def take_hours(recs, hours, rng):
    recs = recs[:]
    rng.shuffle(recs)
    if hours is None:
        return recs
    out, tot = [], 0.0
    for r in recs:
        if tot >= hours * 3600:
            break
        out.append(r)
        tot += r["duration"]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config")
    ap.add_argument("--hf", action="store_true", help="also write a Hugging Face datasets copy")
    ap.add_argument("--check-files", type=int, default=2000, help="verify this many audio paths exist")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    dcfg = cfg["dataset"]
    ensure_dirs()
    rng = random.Random(cfg.get("train", {}).get("seed", 0))
    out_dir = os.path.join(DIRS["dataset"], cfg["name"])
    os.makedirs(out_dir, exist_ok=True)
    ok_dur = lambda r: dcfg["min_duration"] <= r["duration"] <= dcfg["max_duration"]  # noqa: E731
    stats = {"train": {}, "valid": {}, "eval": {}, "dropped": defaultdict(int)}

    # ---------- valid / eval first (they define what train must not contain)
    valid = []
    for name, n in (dcfg.get("valid") or {}).items():
        src, split = name.rsplit("_", 1)
        recs, p = load_source(src, split)
        if not recs:
            log(f"!! valid source {name} missing")
            continue
        recs = [r for r in recs if ok_dur(r) and r["kind"] == "real"]
        rng.shuffle(recs)
        recs = recs[:n] if n else recs
        valid += recs
        stats["valid"][name] = {"clips": len(recs), "hours": round(mf.hours(recs), 2)}
    rng.shuffle(valid)  # mix sources so valid[:max_clips] is balanced across fleur/cv
    evals = {}
    for ename, mname in (dcfg.get("eval") or {}).items():
        recs, p = load_named(mname)
        if not recs:
            log(f"   eval set {ename} ({mname}) not found, skipped")
            continue
        evals[ename] = recs
        stats["eval"][ename] = {"clips": len(recs), "hours": round(mf.hours(recs), 2)}

    held = valid + [r for v in evals.values() for r in v]
    held_text = {dedupe_key(r["text"]) for r in held}
    held_spk = {r["speaker"] for r in held if r.get("speaker") and not r["speaker"].startswith("fleurs:")}

    # ---------- train
    real, synth = [], []
    for name, hours in (dcfg.get("train") or {}).items():
        if hours == 0:
            continue
        recs, p = load_source(name, "train")
        if not recs:
            log(f"   train source {name}: none found")
            continue
        kept = []
        for r in recs:
            if not ok_dur(r):
                stats["dropped"]["duration"] += 1
            elif dedupe_key(r["text"]) in held_text:
                stats["dropped"][f"{name}:eval_text"] += 1
            elif r["kind"] == "real" and r.get("speaker") in held_spk:
                stats["dropped"][f"{name}:eval_speaker"] += 1
            else:
                kept.append(r)
        chosen = take_hours(kept, hours, rng)
        log(f"   {name}: {len(chosen)} clips, {mf.hours(chosen):.1f} h  (from {os.path.basename(p)})")
        (synth if name.startswith("tts_") else real).append((name, chosen))

    real_h = sum(mf.hours(c) for _, c in real)
    synth_h = sum(mf.hours(c) for _, c in synth)
    share = dcfg.get("synthetic_share", 0.4)
    cap = real_h * share / (1 - share) if share < 1 else float("inf")
    if synth_h > cap and synth_h > 0:
        f = cap / synth_h
        log(f"   synthetic {synth_h:.1f} h > {share:.0%} cap; scaling each synthetic source by {f:.2f}")
        synth = [(n, take_hours(c, mf.hours(c) * f, rng)) for n, c in synth]

    train = []
    for name, c in real + synth:
        train += c
        stats["train"][name] = {"clips": len(c), "hours": round(mf.hours(c), 2)}
    if dcfg.get("normalize_numbers", False):
        changed = 0
        normed = []
        for r in train:
            t2 = normalize_numbers_it(r["text"])
            if t2 != r["text"]:
                changed += 1
                r = {**r, "text": t2}
            normed.append(r)
        train = normed
        stats["normalized_numbers_changed"] = changed
        log(f"   normalize_numbers: updated {changed}/{len(train)} train labels")
    rng.shuffle(train)
    th = mf.hours(train)
    sh = sum(mf.hours(c) for _, c in synth)
    stats["train_total_hours"] = round(th, 2)
    stats["synthetic_share_actual"] = round(sh / th, 3) if th else 0

    # ---------- sanity: files exist
    sample = rng.sample(train + held, min(args.check_files, len(train + held)))
    missing = [r["audio"] for r in sample if not os.path.exists(r["audio"])]
    if missing:
        log(f"!! {len(missing)}/{len(sample)} sampled audio files missing, e.g. {missing[:3]}")

    mf.write_all(os.path.join(out_dir, "train.jsonl"), train)
    mf.write_all(os.path.join(out_dir, "valid.jsonl"), valid)
    for ename, recs in evals.items():
        mf.write_all(os.path.join(out_dir, f"eval_{ename}.jsonl"), recs)
    stats["dropped"] = dict(stats["dropped"])
    json.dump(stats, open(os.path.join(out_dir, "stats.json"), "w"), indent=2)
    log(json.dumps(stats, indent=2))
    log(f"train {th:.1f} h ({stats['synthetic_share_actual']:.0%} synthetic) -> {out_dir}")

    if args.hf:
        from datasets import Dataset, Audio, DatasetDict
        def ds(recs):
            return Dataset.from_list([{"audio": r["audio"], "text": r["text"], "source": r["source"],
                                       "kind": r["kind"], "duration": r["duration"]} for r in recs]
                                     ).cast_column("audio", Audio(sampling_rate=16000))
        dd = DatasetDict({"train": ds(train), "validation": ds(valid),
                          **{f"test_{k}": ds(v) for k, v in evals.items()}})
        dd.save_to_disk(os.path.join(out_dir, "hf"))
        log("wrote HF dataset to", os.path.join(out_dir, "hf"))


if __name__ == "__main__":
    main()
