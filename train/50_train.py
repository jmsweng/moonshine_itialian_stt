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
import re
import shutil
import sys
import time

os.environ.setdefault("TORCH_BLAS_PREFER_HIPBLASLT", "0")

import numpy as np
import soundfile as sf
import torch
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from itstt import DIRS, log  # noqa: E402
from itstt import manifest as mf  # noqa: E402
from itstt.audio import resample  # noqa: E402
from itstt.textnorm import normalize_for_wer  # noqa: E402
from augment import Augmenter  # noqa: E402

SR = 16000


# ------------------------------------------------------------------ data

class ClipDataset(torch.utils.data.Dataset):
    def __init__(self, recs, tok, max_tokens, augmenter=None):
        self.recs, self.tok, self.aug = recs, tok, augmenter
        self.eos = tok.eos_token_id
        from tqdm import tqdm
        self.labels = []
        keep = []
        for r in tqdm(recs, desc="tokenizing", unit="clip", leave=False, disable=len(recs) < 5000):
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
        if sr != SR:
            x = resample(x, sr, SR)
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
        self.w, self.seed, self.shuffle, self.epoch, self.start_batch = weights or {}, seed, shuffle, 0, 0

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
        yield from self._batches()[self.start_batch:]

    def __len__(self):
        return max(0, len(self._batches()) - self.start_batch)


def _pad_to_frame(feats, frame_len=80):
    """Right-pad input_values (and attention_mask) to a multiple of Moonshine's frame_len (80)."""
    rem = feats["input_values"].shape[-1] % frame_len
    if rem:
        pad = frame_len - rem
        feats["input_values"] = torch.nn.functional.pad(feats["input_values"], (0, pad))
        if "attention_mask" in feats and feats["attention_mask"] is not None:
            feats["attention_mask"] = torch.nn.functional.pad(feats["attention_mask"], (0, pad))
    return feats


class Collator:
    def __init__(self, feature_extractor, frame_len=80):
        self.fe = feature_extractor
        self.frame_len = frame_len

    def __call__(self, items):
        audio = [a for a, _, _ in items]
        feats = self.fe(audio, sampling_rate=SR, return_tensors="pt", padding=True,
                        return_attention_mask=True)
        L = max(len(l) for _, l, _ in items)
        labels = torch.full((len(items), L), -100, dtype=torch.long)
        for j, (_, l, _) in enumerate(items):
            labels[j, :len(l)] = torch.tensor(l, dtype=torch.long)
        out = {k: v for k, v in feats.items() if k in ("input_values", "attention_mask")}
        out = _pad_to_frame(out, self.frame_len)
        out["labels"] = labels.contiguous()
        out["idx"] = torch.tensor([i for _, _, i in items])
        return out


# ------------------------------------------------------------------ eval

@torch.no_grad()
def evaluate(model, processor, recs, device, batch_seconds=600, max_clips=None, desc="valid", postprocess=None):
    import jiwer
    from tqdm import tqdm
    model.eval()
    recs = recs[:max_clips] if max_clips else recs
    order = sorted(range(len(recs)), key=lambda i: recs[i]["duration"])
    hyps = [None] * len(recs)
    batch = []
    pbar = tqdm(total=len(recs), desc=f"eval {desc}", unit="clip", leave=False)

    def flush(b):
        audio = []
        for i in b:
            x, _ = sf.read(recs[i]["audio"], dtype="float32", always_2d=False)
            audio.append(x if x.ndim == 1 else x.mean(axis=1))
        f = processor(audio, sampling_rate=SR, return_tensors="pt", padding=True, return_attention_mask=True)
        f = {k: v for k, v in f.items() if k in ("input_values", "attention_mask")}
        frame_len = getattr(getattr(model.config, "encoder_config", None), "frame_len", 80)
        f = _pad_to_frame(f, frame_len)
        f = {k: v.to(device) for k, v in f.items()}
        max_new = min(250, int(max(recs[i]["duration"] for i in b) * 12) + 10)
        with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=device == "cuda"):
            gen = model.generate(**f, max_new_tokens=max_new, do_sample=False, num_beams=1)
        for i, t in zip(b, processor.batch_decode(gen, skip_special_tokens=True)):
            hyps[i] = t.strip()
        pbar.update(len(b))

    longest = 0.0
    for i in order:
        d = recs[i]["duration"]
        if batch and (max(longest, d) * (len(batch) + 1) > batch_seconds or len(batch) >= 96):
            flush(batch)
            batch, longest = [], 0.0
        batch.append(i)
        longest = max(longest, d)
    if batch:
        flush(batch)
    pbar.close()

    if postprocess is not None:
        hyps = [postprocess(h) for h in hyps]

    refs = [r["text"] for r in recs]
    res = {"n": len(recs)}

    def score(R, H, tag):
        pairs = [(r, h) for r, h in zip(R, H) if r.strip()]
        if not pairs:
            return
        R2, H2 = [p[0] for p in pairs], [p[1] for p in pairs]
        res[f"wer{tag}"] = round(100 * jiwer.wer(R2, H2), 2)
        res[f"cer{tag}"] = round(100 * jiwer.cer(R2, H2), 2)

    score(refs, hyps, "_raw")
    score([normalize_for_wer(r) for r in refs], [normalize_for_wer(h) for h in hyps], "")
    by_src = {}
    for r, h in zip(recs, hyps):
        nr = normalize_for_wer(r["text"])
        if not nr.strip():
            continue
        by_src.setdefault(r["source"], ([], []))
        by_src[r["source"]][0].append(nr)
        by_src[r["source"]][1].append(normalize_for_wer(h))
    for s, (R, H) in by_src.items():
        if R:
            res[f"wer:{s}"] = round(100 * jiwer.wer(R, H), 2)
    res["examples"] = [{"ref": refs[i], "hyp": hyps[i]} for i in range(0, len(recs), max(1, len(recs) // 6))][:6]
    if device == "cuda":
        torch.cuda.empty_cache()
    model.train()
    return res, hyps


# ------------------------------------------------------------------ main

def lr_lambda(step, warmup, total, min_ratio):
    if step < warmup:
        return (step + 1) / warmup
    p = min(1.0, (step - warmup) / max(1, total - warmup))
    return min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * p))


def _fmt_eta(sec):
    sec = max(0, int(sec))
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    if h:
        return f"{h}h{m:02d}m"
    if m:
        return f"{m}m{s:02d}s"
    return f"{s}s"


def list_step_ckpts(run_dir):
    paths = [p for p in glob.glob(os.path.join(run_dir, "step_*"))
             if re.fullmatch(r"step_\d+", os.path.basename(p))]
    return sorted(paths, key=lambda p: int(os.path.basename(p).split("_", 1)[1]))


def save_ckpt(path, model, processor, opt, sched, step, epoch, best, batch_idx=0):
    tmp = path + ".tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    model.save_pretrained(tmp, safe_serialization=True)
    processor.save_pretrained(tmp)
    torch.save({"opt": opt.state_dict(), "sched": sched.state_dict(), "step": step, "epoch": epoch,
                "batch_idx": batch_idx, "best": best, "rng": random.getstate(),
                "np_rng": np.random.get_state(), "torch_rng": torch.get_rng_state()},
               os.path.join(tmp, "trainer_state.pt"))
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
    elif torch.version.hip and not tc.get("cudnn_enabled", False):
        # MIOpen's bf16 Conv1d backward solver crashes (hipErrorLaunchFailure) on gfx1201;
        # Moonshine only has tiny frontend Conv1ds, so PyTorch's native HIP GEMM conv path is fast & stable.
        torch.backends.cudnn.enabled = False
        try:
            torch.backends.cuda.preferred_blas_library("cublas")
        except Exception:
            pass
        log("   ROCm detected: disabled MIOpen & hipBLASLt (rocBLAS + fp32 Conv1d) for gfx1201 stability")
    if device == "cuda" and tc.get("math_sdp", False):
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_math_sdp(True)
        log("   SDPA: forced math backend (flash/mem_efficient disabled for gfx1201 stability)")

    from transformers import AutoProcessor, MoonshineStreamingForConditionalGeneration

    # resume?
    ckpts = list_step_ckpts(run_dir)
    resume = None if args.fresh or not ckpts else ckpts[-1]
    src = resume or args.init_from or tc["base_model"]
    log(f"-- loading {src}")
    processor = AutoProcessor.from_pretrained(src if resume or args.init_from else tc["base_model"])
    model = MoonshineStreamingForConditionalGeneration.from_pretrained(
        src, attn_implementation=tc.get("attn_implementation", "sdpa"), dtype=torch.float32).to(device)
    if device == "cuda" and torch.version.hip:
        def _wrap_fp32(orig):
            def _fp32_conv(x, *args, **kwargs):
                with torch.autocast(device_type="cuda", enabled=False):
                    out = orig(x.float(), *args, **kwargs)
                if isinstance(out, tuple):
                    return (out[0].to(x.dtype),) + out[1:]
                return out.to(x.dtype)
            return _fp32_conv

        n_conv = 0
        for m in model.modules():
            if isinstance(m, torch.nn.Conv1d):
                m.forward = _wrap_fp32(m.forward)
                n_conv += 1
        if n_conv:
            log(f"   ROCm: wrapped {n_conv} Conv1d layer(s) in fp32")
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
    frame_len = getattr(getattr(model.config, "encoder_config", None), "frame_len", 80)
    nw = tc.get("num_workers", 8)
    dl = torch.utils.data.DataLoader(ds, batch_sampler=sampler,
                                     collate_fn=Collator(processor.feature_extractor, frame_len=frame_len),
                                     num_workers=nw, worker_init_fn=worker_init if nw else None,
                                     pin_memory=device == "cuda", **({"prefetch_factor": 4} if nw else {}))

    enc_decay, enc_nodecay, rest_decay, rest_nodecay = [], [], [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_enc = ".encoder." in n or n.startswith("encoder.") or "model.encoder" in n
        no_decay = p.ndim < 2 or n.endswith(".bias") or "norm" in n.lower()
        if is_enc:
            (enc_nodecay if no_decay else enc_decay).append(p)
        else:
            (rest_nodecay if no_decay else rest_decay).append(p)
    enc_n = sum(p.numel() for p in enc_decay + enc_nodecay)
    rest_n = sum(p.numel() for p in rest_decay + rest_nodecay)
    log(f"   param groups: encoder {enc_n/1e6:.1f}M, rest {rest_n/1e6:.1f}M")
    if enc_n == 0:
        log("!! warning: 0 parameters matched encoder group; check named_parameters() prefix")
    lr = tc["lr"]
    enc_lr = lr * tc.get("encoder_lr_scale", 1.0)
    wd = tc.get("weight_decay", 0.01)
    groups = [g for g in (
        {"params": rest_decay, "lr": lr, "weight_decay": wd},
        {"params": rest_nodecay, "lr": lr, "weight_decay": 0.0},
        {"params": enc_decay, "lr": enc_lr, "weight_decay": wd},
        {"params": enc_nodecay, "lr": enc_lr, "weight_decay": 0.0},
    ) if g["params"]]
    opt = torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.98), eps=1e-8)
    total = tc["max_steps"]
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: lr_lambda(s, tc["warmup_steps"], total, tc.get("min_lr_ratio", 0.05)))
    step, epoch, best, start_batch = 0, 0, float("inf"), 0
    if resume:
        st = torch.load(os.path.join(resume, "trainer_state.pt"), map_location="cpu", weights_only=False)
        opt.load_state_dict(st["opt"]); sched.load_state_dict(st["sched"])
        step, epoch, best = st["step"], st["epoch"], st["best"]
        start_batch = st.get("batch_idx", 0)
        random.setstate(st["rng"])
        if "np_rng" in st:
            np.random.set_state(st["np_rng"])
        if "torch_rng" in st:
            torch.set_rng_state(st["torch_rng"])
        log(f"   resumed at step {step}, epoch {epoch} (batch {start_batch}), best WER {best}")

    if step == 0 and valid_recs and not args.dry_run:
        res, _ = evaluate(model, processor, valid_recs, device, max_clips=min(300, tc["eval_max_clips"]))
        log(f"   baseline (English model on Italian valid): WER {res['wer']}  CER {res['cer']}")
        jlog(event="eval", step=0, **{k: v for k, v in res.items() if k != "examples"})

    model.train()
    accum = tc.get("grad_accum", 1)
    ls = tc.get("label_smoothing", 0.0)
    run_t0, start_step = time.time(), step
    t0, seen_s, tokens, losses = run_t0, 0.0, 0, []
    while step < total:
        sampler.epoch = epoch
        sampler.start_batch = start_batch
        micro = 0
        opt.zero_grad(set_to_none=True)
        for bi, batch in enumerate(dl, start=start_batch):
            idx = batch.pop("idx")
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=device == "cuda"):
                out = model(**batch)
            if ls > 0:
                logits = out.logits.float()
                raw_loss = torch.nn.functional.cross_entropy(
                    logits.reshape(-1, logits.size(-1)),
                    batch["labels"].reshape(-1),
                    ignore_index=-100,
                    label_smoothing=ls,
                )
            else:
                raw_loss = out.loss
            loss = raw_loss / accum
            if not torch.isfinite(loss):
                log(f"!! non-finite loss at step {step}, skipping batch")
                del out, raw_loss, loss
                if ls > 0:
                    del logits
                opt.zero_grad(set_to_none=True)
                if device == "cuda":
                    torch.cuda.empty_cache()
                micro = 0
                continue
            loss.backward()
            losses.append(raw_loss.item())
            seen_s += sum(ds.recs[i]["duration"] for i in idx.tolist())
            tokens += int((batch["labels"] != -100).sum())
            micro += 1
            if micro < accum:
                continue
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            if not torch.isfinite(gn):
                log(f"!! non-finite grad norm ({gn}) at step {step}, skipping step")
                opt.zero_grad(set_to_none=True)
                micro = 0
                continue
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
            micro = 0
            step += 1

            if step % 50 == 0 or args.dry_run:
                now = time.time()
                dt = now - t0
                done_steps = max(1, step - start_step)
                eta_s = (now - run_t0) / done_steps * (total - step)
                msg = dict(step=step, total=total, epoch=epoch, loss=round(float(np.mean(losses)), 4),
                           lr=f"{sched.get_last_lr()[0]:.2e}", grad_norm=round(float(gn), 3),
                           audio_h_per_h=round(seen_s / dt, 1), tok_s=int(tokens / dt),
                           eta=_fmt_eta(eta_s))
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
                    save_ckpt(os.path.join(run_dir, "best"), model, processor, opt, sched, step, epoch, best, bi + 1)
                    log(f"   new best {best} -> {run_dir}/best")

            if step % tc["save_every"] == 0:
                save_ckpt(os.path.join(run_dir, f"step_{step}"), model, processor, opt, sched, step, epoch, best, bi + 1)
                for p in list_step_ckpts(run_dir)[:-tc.get("keep_last", 3)]:
                    shutil.rmtree(p, ignore_errors=True)
            if step >= total:
                break
        start_batch = 0
        opt.zero_grad(set_to_none=True)
        epoch += 1
        log(f"-- epoch {epoch} done (step {step})")
    save_ckpt(os.path.join(run_dir, "final"), model, processor, opt, sched, step, epoch, best)
    log(f"done. best valid WER {best}. checkpoints in {run_dir}")


if __name__ == "__main__":
    main()
