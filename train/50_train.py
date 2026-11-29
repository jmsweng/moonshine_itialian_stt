#!/usr/bin/env python3
"""Full fine-tune of Moonshine Streaming (English) into Italian.

  python train/50_train.py configs/pilot_tiny.yaml            # starts or resumes
  python train/50_train.py configs/pilot_tiny.yaml --fresh    # ignore existing checkpoints
  python train/50_train.py configs/pilot_tiny.yaml --dry-run  # 20 steps, tiny eval: smoke test

Reads $DATA_ROOT/dataset/<name>/{train,valid}.jsonl (from data/40_build_dataset.py).
Writes $DATA_ROOT/runs/<name>/:
  step_<N>/   Hugging Face checkpoint (model + processor) + trainer_state.pt for resuming
  best/       checkpoint with the lowest normalized WER on valid (real speech)
  log.jsonl   one line per log/eval event

Design notes:
  - Labels are tokenizer(text, add_special_tokens=False) + [EOS]; the model builds decoder
    inputs by shifting right with decoder_start_token_id (= BOS). Moonshine has no
    language/task tokens; never pass language= or task= to generate().
  - Batches are bucketed by duration with a cap on total audio seconds (max_batch_seconds).
  - bf16 autocast, fp32 master weights, AdamW, warmup + cosine, grad clip 1.0.
  - Encoder gets a lower LR (encoder_lr_scale): it already hears speech well; the decoder
    has to learn Italian.
"""
import argparse
import glob
import json
import math
import os
import random
import shutil
import sys
import time

import numpy as np
import soundfile as sf
import torch
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from itstt import DIRS, log  # noqa: E402
from itstt import manifest as mf  # noqa: E402
from itstt.textnorm import normalize_for_wer  # noqa: E402
from augment import Augmenter  # noqa: E402

SR = 16000


# ------------------------------------------------------------------ data

class ClipDataset(torch.utils.data.Dataset):
    def __init__(self, recs, tok, max_tokens, augmenter=None):
        self.recs, self.tok, self.aug = recs, tok, augmenter
        self.eos = tok.eos_token_id
        self.labels = []
        keep = []
        for r in recs:
            ids = tok(r["text"], add_special_tokens=False).input_ids + [self.eos]
            if len(ids) <= max_tokens:
                keep.append(r)
                self.labels.append(ids)
        dropped = len(recs) - len(keep)
        if dropped:
            log(f"   dropped {dropped} clips with > {max_tokens} label tokens")
        self.recs = keep

    def __len__(self):
        return len(self.recs)

    def __getitem__(self, i):
        r = self.recs[i]
        x, sr = sf.read(r["audio"], dtype="float32", always_2d=False)
        if x.ndim > 1:
            x = x.mean(axis=1)
        if self.aug is not None:
            x = self.aug(x, synthetic=r["kind"] == "synthetic")
        return x, self.labels[i], i


def worker_init(wid):
    info = torch.utils.data.get_worker_info()
    ds = info.dataset
    seed = (torch.initial_seed() + wid) % 2**32
    np.random.seed(seed)
    if ds.aug is not None:
        ds.aug.rng.seed(seed)


class BucketBatchSampler:
    """Duration-bucketed batches with a cap on total seconds; per-source oversampling weights."""

    def __init__(self, recs, max_seconds, max_size, weights=None, seed=0, shuffle=True):
        self.recs, self.max_s, self.max_n = recs, max_seconds, max_size
        self.w, self.seed, self.shuffle, self.epoch = weights or {}, seed, shuffle, 0

    def _batches(self):
        rng = random.Random(self.seed + self.epoch)
        idx = []
        for i, r in enumerate(self.recs):
            w = self.w.get(r["source"], 1.0)
            k = int(w) + (1 if rng.random() < w - int(w) else 0)
            idx += [i] * k
        if self.shuffle:
            rng.shuffle(idx)
        # sort within large chunks -> similar lengths per batch, still random overall
        chunk = 100 * self.max_n
        batches = []
        for c in range(0, len(idx), chunk):
            part = sorted(idx[c:c + chunk], key=lambda i: self.recs[i]["duration"])
            cur, longest = [], 0.0
            for i in part:
                d = self.recs[i]["duration"] * 1.12  # headroom for speed perturb + padding
                if cur and (max(longest, d) * (len(cur) + 1) > self.max_s or len(cur) >= self.max_n):
                    batches.append(cur)
                    cur, longest = [], 0.0
                cur.append(i)
                longest = max(longest, d)
            if cur:
                batches.append(cur)
        if self.shuffle:
            rng.shuffle(batches)
        return batches

    def __iter__(self):
        yield from self._batches()

    def __len__(self):
        return len(self._batches())


class Collator:
    def __init__(self, feature_extractor):
        self.fe = feature_extractor

    def __call__(self, items):
        audio = [a for a, _, _ in items]
        feats = self.fe(audio, sampling_rate=SR, return_tensors="pt", padding=True,
                        return_attention_mask=True)
        L = max(len(l) for _, l, _ in items)
        labels = torch.full((len(items), L), -100, dtype=torch.long)
        for j, (_, l, _) in enumerate(items):
            labels[j, :len(l)] = torch.tensor(l, dtype=torch.long)
        out = {k: v for k, v in feats.items() if k in ("input_values", "attention_mask")}
        out["labels"] = labels.contiguous()
        out["idx"] = torch.tensor([i for _, _, i in items])
        return out


# ------------------------------------------------------------------ eval

@torch.no_grad()
def evaluate(model, processor, recs, device, batch_seconds=600, max_clips=None, desc="valid"):
    import jiwer
    model.eval()
    recs = recs[:max_clips] if max_clips else recs
    order = sorted(range(len(recs)), key=lambda i: recs[i]["duration"])
    hyps = [None] * len(recs)
    batch = []

    def flush(b):
        audio = []
        for i in b:
            x, _ = sf.read(recs[i]["audio"], dtype="float32", always_2d=False)
            audio.append(x if x.ndim == 1 else x.mean(axis=1))
        f = processor(audio, sampling_rate=SR, return_tensors="pt", padding=True, return_attention_mask=True)
        f = {k: v.to(device) for k, v in f.items() if k in ("input_values", "attention_mask")}
        max_new = min(250, int(max(recs[i]["duration"] for i in b) * 12) + 10)
        with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=device == "cuda"):
            gen = model.generate(**f, max_new_tokens=max_new, do_sample=False, num_beams=1)
        for i, t in zip(b, processor.batch_decode(gen, skip_special_tokens=True)):
            hyps[i] = t.strip()

    longest = 0.0
    for i in order:
        d = recs[i]["duration"]
        if batch and max(longest, d) * (len(batch) + 1) > batch_seconds:
            flush(batch)
            batch, longest = [], 0.0
        batch.append(i)
        longest = max(longest, d)
    if batch:
        flush(batch)

    refs = [r["text"] for r in recs]
    res = {"n": len(recs)}

    def score(R, H, tag):
        pairs = [(r, h) for r, h in zip(R, H) if r.strip()]
        R2, H2 = [p[0] for p in pairs], [p[1] if p[1].strip() else "<empty>" for p in pairs]
        res[f"wer{tag}"] = round(100 * jiwer.wer(R2, H2), 2)
        res[f"cer{tag}"] = round(100 * jiwer.cer(R2, H2), 2)

    score(refs, hyps, "_raw")
    score([normalize_for_wer(r) for r in refs], [normalize_for_wer(h) for h in hyps], "")
    by_src = {}
    for r, h in zip(recs, hyps):
        by_src.setdefault(r["source"], ([], []))
        by_src[r["source"]][0].append(normalize_for_wer(r["text"]))
        by_src[r["source"]][1].append(normalize_for_wer(h) or "<empty>")
    for s, (R, H) in by_src.items():
        res[f"wer:{s}"] = round(100 * jiwer.wer(R, H), 2)
    res["examples"] = [{"ref": refs[i], "hyp": hyps[i]} for i in range(0, len(recs), max(1, len(recs) // 6))][:6]
    model.train()
    return res, hyps


# ------------------------------------------------------------------ main

def lr_lambda(step, warmup, total, min_ratio):
    if step < warmup:
        return (step + 1) / warmup
    p = min(1.0, (step - warmup) / max(1, total - warmup))
    return min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * p))


def save_ckpt(path, model, processor, opt, sched, step, epoch, best):
    tmp = path + ".tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    model.save_pretrained(tmp, safe_serialization=True)
    processor.save_pretrained(tmp)
    torch.save({"opt": opt.state_dict(), "sched": sched.state_dict(), "step": step, "epoch": epoch,
                "best": best, "rng": random.getstate()}, os.path.join(tmp, "trainer_state.pt"))
    shutil.rmtree(path, ignore_errors=True)
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config")
    ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--init-from", help="start weights from this checkpoint dir instead of base_model "
                                        "(e.g. continue the tiny pilot, or small after a first pass)")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    tc, acfg = cfg["train"], cfg.get("augment", {})
    name = cfg["name"] + ("_dry" if args.dry_run else "")
    ds_dir = os.path.join(DIRS["dataset"], cfg["name"])
    run_dir = os.path.join(DIRS["runs"], name)
    os.makedirs(run_dir, exist_ok=True)
    shutil.copy(args.config, os.path.join(run_dir, "config.yaml"))
    logf = open(os.path.join(run_dir, "log.jsonl"), "a")

    def jlog(**kw):
        kw["time"] = time.strftime("%Y-%m-%d %H:%M:%S")
        logf.write(json.dumps(kw, ensure_ascii=False) + "\n")
        logf.flush()

    seed = tc.get("seed", 0)
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        log("!! no GPU: training on CPU (only sensible with --dry-run)")

    from transformers import AutoProcessor, MoonshineStreamingForConditionalGeneration

    # resume?
    ckpts = sorted(glob.glob(os.path.join(run_dir, "step_*")), key=lambda p: int(p.rsplit("_", 1)[1]))
    resume = None if args.fresh or not ckpts else ckpts[-1]
    src = resume or args.init_from or tc["base_model"]
    log(f"-- loading {src}")
    processor = AutoProcessor.from_pretrained(src if resume or args.init_from else tc["base_model"])
    model = MoonshineStreamingForConditionalGeneration.from_pretrained(
        src, attn_implementation=tc.get("attn_implementation", "sdpa"), torch_dtype=torch.float32).to(device)
    tok = processor.tokenizer
    if model.config.decoder_start_token_id is None:
        model.config.decoder_start_token_id = tok.bos_token_id
    gc = model.generation_config
    for k in ("forced_decoder_ids", "suppress_tokens", "begin_suppress_tokens"):
        if getattr(gc, k, None):
            setattr(gc, k, None)
    log(f"   params {sum(p.numel() for p in model.parameters())/1e6:.1f}M | "
        f"bos {tok.bos_token_id} eos {tok.eos_token_id} start {model.config.decoder_start_token_id}")

    train_recs = mf.read_all(os.path.join(ds_dir, "train.jsonl"))
    valid_recs = mf.read_all(os.path.join(ds_dir, "valid.jsonl"))
    if not train_recs:
        sys.exit(f"!! no training data in {ds_dir}; run data/40_build_dataset.py {args.config}")
    if args.dry_run:
        random.shuffle(train_recs)
        train_recs, valid_recs = train_recs[:400], valid_recs[:40]
        tc = {**tc, "max_steps": 20, "eval_every": 20, "save_every": 20, "warmup_steps": 5,
              "eval_max_clips": 40}
    log(f"   train {len(train_recs)} clips ({mf.hours(train_recs):.1f} h), valid {len(valid_recs)}")

    aug = Augmenter(acfg, DIRS["noise"], seed=seed) if tc.get("augment", True) else None
    if aug:
        log("   augmentation sources:", aug.summary())
    ds = ClipDataset(train_recs, tok, tc.get("max_label_tokens", 200), aug)
    sampler = BucketBatchSampler(ds.recs, tc["max_batch_seconds"], tc["max_batch_size"],
                                 tc.get("source_weights"), seed)
    nw = tc.get("num_workers", 8)
    dl = torch.utils.data.DataLoader(ds, batch_sampler=sampler, collate_fn=Collator(processor.feature_extractor),
                                     num_workers=nw, worker_init_fn=worker_init if nw else None,
                                     pin_memory=device == "cuda", **({"prefetch_factor": 4} if nw else {}))

    enc, rest = [], []
    for n, p in model.named_parameters():
        (enc if ".encoder." in n or n.startswith("encoder.") or "model.encoder" in n else rest).append(p)
    lr = tc["lr"]
    groups = [{"params": rest, "lr": lr}, {"params": enc, "lr": lr * tc.get("encoder_lr_scale", 1.0)}]
    opt = torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.98), eps=1e-8, weight_decay=tc.get("weight_decay", 0.01))
    total = tc["max_steps"]
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: lr_lambda(s, tc["warmup_steps"], total, tc.get("min_lr_ratio", 0.05)))
    step, epoch, best = 0, 0, float("inf")
    if resume:
        st = torch.load(os.path.join(resume, "trainer_state.pt"), map_location="cpu", weights_only=False)
        opt.load_state_dict(st["opt"]); sched.load_state_dict(st["sched"])
        step, epoch, best = st["step"], st["epoch"], st["best"]
        random.setstate(st["rng"])
        log(f"   resumed at step {step}, epoch {epoch}, best WER {best}")

    if step == 0 and valid_recs and not args.dry_run:
        res, _ = evaluate(model, processor, valid_recs, device, max_clips=min(300, tc["eval_max_clips"]))
        log(f"   baseline (English model on Italian valid): WER {res['wer']}  CER {res['cer']}")
        jlog(event="eval", step=0, **{k: v for k, v in res.items() if k != "examples"})

    model.train()
    accum = tc.get("grad_accum", 1)
    t0, seen_s, tokens, losses = time.time(), 0.0, 0, []
    while step < total:
        sampler.epoch = epoch
        for bi, batch in enumerate(dl):
            idx = batch.pop("idx")
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=device == "cuda"):
                out = model(**batch)
            loss = out.loss / accum
            if not torch.isfinite(loss):
                log(f"!! non-finite loss at step {step}, skipping batch")
                opt.zero_grad(set_to_none=True)
                continue
            loss.backward()
            losses.append(out.loss.item())
            seen_s += sum(ds.recs[i]["duration"] for i in idx.tolist())
            tokens += int((batch["labels"] != -100).sum())
            if (bi + 1) % accum:
                continue
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
            step += 1

            if step % 50 == 0 or args.dry_run:
                dt = time.time() - t0
                msg = dict(step=step, epoch=epoch, loss=round(float(np.mean(losses)), 4),
                           lr=f"{sched.get_last_lr()[0]:.2e}", grad_norm=round(float(gn), 3),
                           audio_h_per_h=round(seen_s / dt, 1), tok_s=int(tokens / dt))
                if device == "cuda":
                    msg["mem_GB"] = round(torch.cuda.max_memory_allocated() / 2**30, 1)
                log("  ", msg)
                jlog(event="train", **msg)
                t0, seen_s, tokens, losses = time.time(), 0.0, 0, []

            if valid_recs and step % tc["eval_every"] == 0:
                res, _ = evaluate(model, processor, valid_recs, device, max_clips=tc["eval_max_clips"])
                log(f"== eval step {step}: WER {res['wer']} (raw {res['wer_raw']})  CER {res['cer']}  "
                    + " ".join(f"{k}={v}" for k, v in res.items() if k.startswith("wer:")))
                for ex in res["examples"][:3]:
                    log(f"     ref: {ex['ref']}\n     hyp: {ex['hyp']}")
                jlog(event="eval", step=step, **{k: v for k, v in res.items()})
                if res["wer"] < best:
                    best = res["wer"]
                    save_ckpt(os.path.join(run_dir, "best"), model, processor, opt, sched, step, epoch, best)
                    log(f"   new best {best} -> {run_dir}/best")

            if step % tc["save_every"] == 0:
                save_ckpt(os.path.join(run_dir, f"step_{step}"), model, processor, opt, sched, step, epoch, best)
                old = sorted(glob.glob(os.path.join(run_dir, "step_*")), key=lambda p: int(p.rsplit("_", 1)[1]))
                for p in old[:-tc.get("keep_last", 3)]:
                    shutil.rmtree(p, ignore_errors=True)
            if step >= total:
                break
        epoch += 1
        log(f"-- epoch {epoch} done (step {step})")
    save_ckpt(os.path.join(run_dir, "final"), model, processor, opt, sched, step, epoch, best)
    log(f"done. best valid WER {best}. checkpoints in {run_dir}")


if __name__ == "__main__":
    main()
