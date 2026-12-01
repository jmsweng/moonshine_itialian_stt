#!/usr/bin/env python3
"""Pseudo-label real spontaneous Italian speech from espnet/yodas2 using Whisper Large v3 Turbo.

Streams one shard at a time (downloads audio tar + text json to a temp dir, slices utterances,
transcribes in bf16 on GPU, writes kept 16 kHz mono FLAC clips, then deletes the raw tar),
so raw archives never accumulate on disk (~65 GB FLAC per 1,000 kept hours).

Quality & anti-hallucination filters:
  - Duration 1.0..20.0 s, non-silent RMS check
  - Clean Italian text, no repeated 3-grams, no YouTube boilerplate hallucinations
  - Plausible speech rate (3..26 chars/s)
  - Consensus check: drops clips where Whisper and YODAS's YouTube caption disagree (CER > 0.45),
    which filters out music, non-Italian speech, misaligned timestamps, and hallucinations while
    keeping Whisper's native casing, punctuation, accents, and digits.
  - Leakage guard: drops any sentence matching held-out FLEURS / Common Voice dev/test.

Usage:
  python data/15_pseudo_label.py --target-hours 1000
  python data/15_pseudo_label.py --target-hours 0.5 --max-shards 1   # quick smoke test
"""
import argparse
import json
import os
import re
import shutil
import sys
import tarfile
import tempfile
from concurrent.futures import ThreadPoolExecutor

os.environ.setdefault("TORCH_BLAS_PREFER_HIPBLASLT", "0")

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from itstt import DIRS, ensure_dirs, log  # noqa: E402
from itstt import manifest as mf  # noqa: E402
from itstt.audio import load_audio, write_flac, SR  # noqa: E402
from itstt.textnorm import normalize_label, normalize_for_wer, dedupe_key, is_clean  # noqa: E402

BOILERPLATE_RE = re.compile(
    r"^(?:sottotitoli|grazie per la visione|iscriviti al canale|al prossimo video|"
    r"amara\.org|grazie a tutti\.?|ciao a tutti\.?)$",
    re.IGNORECASE,
)


def has_repeats(s, n=3, max_rep=2):
    w = s.lower().split()
    if len(w) < n * 2:
        return False
    grams = [tuple(w[i:i + n]) for i in range(len(w) - n + 1)]
    return (len(grams) - len(set(grams))) >= max_rep


def parse_utt_bounds(utt_id):
    """Parse '<audio_id>-<idx>-<start_cs>-<end_cs>' -> (start_s, end_s) or None."""
    parts = utt_id.rsplit("-", 2)
    if len(parts) != 3:
        return None
    try:
        s_cs, e_cs = int(parts[1]), int(parts[2])
        if e_cs <= s_cs:
            return None
        return s_cs / 100.0, e_cs / 100.0
    except ValueError:
        return None


def load_held_texts():
    held = set()
    for name in ("fleurs_dev", "fleurs_test", "cv_dev", "cv_test", "kiosk_test"):
        p = os.path.join(DIRS["manifests"], f"{name}.jsonl")
        for r in mf.read_all(p):
            held.add(dedupe_key(r["text"]))
    return held


def load_teacher(model_id, device):
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor
    if device == "cuda" and torch.version.hip:
        torch.backends.cudnn.enabled = False
        try:
            torch.backends.cuda.preferred_blas_library("cublas")
        except Exception:
            pass
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    log(f"-- loading teacher {model_id} ({dtype} on {device})")
    processor = AutoProcessor.from_pretrained(model_id)
    model = AutoModelForSpeechSeq2Seq.from_pretrained(
        model_id, dtype=dtype, attn_implementation="sdpa"
    ).to(device).eval()
    return processor, model, dtype


@torch.no_grad()
def transcribe_batch(audios, processor, model, device, dtype):
    inputs = processor(
        audios, sampling_rate=SR, return_tensors="pt", padding=True, return_attention_mask=True
    )
    feats = inputs["input_features"].to(device=device, dtype=dtype)
    attn = inputs.get("attention_mask")
    kw = {"attention_mask": attn.to(device)} if attn is not None else {}
    gen = model.generate(
        feats,
        language="italian",
        task="transcribe",
        do_sample=False,
        num_beams=1,
        max_new_tokens=220,
        max_length=None,
        **kw,
    )
    return [t.strip() for t in processor.batch_decode(gen, skip_special_tokens=True)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", default="espnet/yodas2")
    ap.add_argument("--subsets", nargs="+", default=["it000", "it100", "it101"],
                    help="YODAS2 Italian subsets in priority order (it000 = manual subs, it100/101 = auto)")
    ap.add_argument("--teacher", default="openai/whisper-large-v3-turbo",
                    help="Whisper teacher model ID")
    ap.add_argument("--target-hours", type=float, default=1000.0)
    ap.add_argument("--batch-size", type=int, default=96)
    ap.add_argument("--max-cer", type=float, default=0.45,
                    help="max CER between Whisper and YouTube caption (filters hallucinations/non-Italian)")
    ap.add_argument("--max-shards", type=int, default=0, help="optional cap on shards per run (0 = unlimited)")
    args = ap.parse_args()
    ensure_dirs()

    import jiwer
    from huggingface_hub import HfApi, hf_hub_download
    from tqdm import tqdm

    manifest_path = os.path.join(DIRS["manifests"], "yodas_it_train.jsonl")
    done_dir = os.path.join(DIRS["manifests"], "parts", "yodas_it")
    os.makedirs(done_dir, exist_ok=True)

    existing = mf.read_all(manifest_path)
    seen_ids = {r["id"] for r in existing}
    total_s = sum(r["duration"] for r in existing)
    held_text = load_held_texts()
    log(f"-- yodas_it existing: {len(existing)} clips ({total_s/3600:.1f} h) | target: {args.target_hours:.1f} h")
    if total_s >= args.target_hours * 3600:
        log("already at target hours; nothing to do")
        return

    log(f"-- listing shards in {args.repo} for {args.subsets}")
    api = HfApi()
    all_files = set(api.list_repo_files(args.repo, repo_type="dataset"))
    todo_shards = []
    for sub in args.subsets:
        pref = f"data/{sub}/audio/"
        tars = sorted(f for f in all_files if f.startswith(pref) and f.endswith(".tar.gz"))
        for tf in tars:
            sid = os.path.basename(tf)[:-7]
            txt_f = f"data/{sub}/text/{sid}.json"
            marker = os.path.join(done_dir, f"{sub}_{sid}.done")
            if txt_f in all_files and not os.path.exists(marker):
                todo_shards.append((sub, sid, tf, txt_f, marker))
    if args.max_shards:
        todo_shards = todo_shards[:args.max_shards]
    log(f"   {len(todo_shards)} remaining shards across {args.subsets}")
    if not todo_shards:
        log("no remaining shards; nothing to do")
        return

    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor, model, dtype = load_teacher(args.teacher, device)

    def download_shard(tar_remote, txt_remote):
        tmp = tempfile.mkdtemp(prefix="yodas_")
        try:
            txt_local = hf_hub_download(args.repo, txt_remote, repo_type="dataset", local_dir=tmp)
            tar_local = hf_hub_download(args.repo, tar_remote, repo_type="dataset", local_dir=tmp)
            return tmp, tar_local, txt_local
        except Exception:
            shutil.rmtree(tmp, ignore_errors=True)
            raise

    kept_run, dropped_cer, dropped_filt = 0, 0, 0
    buf_limit = 4 * args.batch_size
    prefetched = None

    with mf.Writer(manifest_path) as writer, \
            ThreadPoolExecutor(max_workers=1) as dl_pool, \
            ThreadPoolExecutor(max_workers=4) as flac_pool:
        try:
            prefetched = dl_pool.submit(download_shard, todo_shards[0][2], todo_shards[0][3])
            for idx, (sub, sid, tar_remote, txt_remote, marker) in enumerate(todo_shards):
                if total_s >= args.target_hours * 3600:
                    break
                log(f"-- shard {sub}/{sid}  (total so far: {total_s/3600:.1f}/{args.target_hours:.1f} h)")
                try:
                    tmp, tar_local, txt_local = prefetched.result()
                except Exception as e:
                    log(f"!! download failed for {sub}/{sid}: {e}")
                    prefetched = (dl_pool.submit(download_shard, todo_shards[idx + 1][2], todo_shards[idx + 1][3])
                                  if idx + 1 < len(todo_shards) and total_s < args.target_hours * 3600 else None)
                    continue

                prefetched = (dl_pool.submit(download_shard, todo_shards[idx + 1][2], todo_shards[idx + 1][3])
                              if idx + 1 < len(todo_shards) and total_s < args.target_hours * 3600 else None)

                prev_writes = []  # [(future, rec)] overlapped with next GPU transcribe

                def drain_writes():
                    for fut, rec in prev_writes:
                        fut.result()
                        writer.write(rec)
                    prev_writes.clear()

                def flush_chunk(chunk):
                    nonlocal total_s, kept_run, dropped_cer, dropped_filt
                    if not chunk:
                        return
                    audios = [p[3] for p in chunk]
                    try:
                        hyps = transcribe_batch(audios, processor, model, device, dtype)
                    except torch.OutOfMemoryError:
                        torch.cuda.empty_cache()
                        hyps = []
                        for k in range(0, len(audios), 24):
                            hyps.extend(transcribe_batch(audios[k:k + 24], processor, model, device, dtype))

                    drain_writes()

                    for (uid, aid, yt, x, dur), hyp in zip(chunk, hyps):
                        hyp = normalize_label(hyp)
                        if not is_clean(hyp, max_words=45, min_words=2):
                            dropped_filt += 1
                            continue
                        if BOILERPLATE_RE.match(hyp) or has_repeats(hyp):
                            dropped_filt += 1
                            continue
                        cps = len(hyp) / dur
                        if cps < 3.0 or cps > 26.0:
                            dropped_filt += 1
                            continue
                        if dedupe_key(hyp) in held_text:
                            dropped_filt += 1
                            continue
                        ny, nh = normalize_for_wer(yt), normalize_for_wer(hyp)
                        if ny and nh:
                            if jiwer.cer(ny, nh) > args.max_cer:
                                dropped_cer += 1
                                continue
                        cid = f"yodas:{sub}:{uid}"
                        if cid in seen_ids:
                            continue
                        safe = re.sub(r"[^A-Za-z0-9_\-]", "_", uid)
                        out_flac = os.path.join(DIRS["audio"], "yodas_it", sub, sid, safe + ".flac")
                        fut = flac_pool.submit(write_flac, out_flac, x)
                        rec = {
                            "id": cid, "audio": out_flac, "text": hyp, "duration": round(dur, 3),
                            "source": "yodas_it", "kind": "real", "split": "train",
                            "speaker": f"yodas:{aid}", "text_style": "cased",
                        }
                        prev_writes.append((fut, rec))
                        seen_ids.add(cid)
                        total_s += dur
                        kept_run += 1

                def flush_pending(pending):
                    if not pending:
                        return
                    # Sort by caption length so Whisper decoder padding is minimal per batch
                    pending.sort(key=lambda p: len(p[2]))
                    for k in range(0, len(pending), args.batch_size):
                        flush_chunk(pending[k:k + args.batch_size])
                    pending.clear()

                try:
                    meta_list = json.load(open(txt_local, encoding="utf-8"))
                    by_aid = {item["audio_id"]: item["text"] for item in meta_list}
                    pending = []

                    with tarfile.open(tar_local, "r|gz") as tf, \
                            tqdm(total=len(by_aid), desc=f"{sub}/{sid}", unit="vid", leave=False) as pbar:
                        for m in tf:
                            if not m.isfile():
                                continue
                            if total_s >= args.target_hours * 3600:
                                break
                            aid = os.path.splitext(os.path.basename(m.name))[0]
                            utts = by_aid.get(aid)
                            if not utts:
                                continue
                            pbar.update(1)
                            try:
                                raw_bytes = tf.extractfile(m).read()
                                wav = load_audio(raw_bytes, sr=SR)
                            except Exception:
                                continue
                            n_wav = len(wav)
                            for uid, yt in utts.items():
                                cid = f"yodas:{sub}:{uid}"
                                if cid in seen_ids:
                                    continue
                                b = parse_utt_bounds(uid)
                                if not b:
                                    continue
                                s0, s1 = b
                                dur = s1 - s0
                                if not (1.0 <= dur <= 20.0):
                                    continue
                                i0, i1 = int(s0 * SR), min(n_wav, int(s1 * SR))
                                if i1 - i0 < SR:
                                    continue
                                seg = wav[i0:i1]
                                if float(np.sqrt(np.mean(seg ** 2))) < 1e-3:
                                    continue
                                pending.append((uid, aid, yt, seg, len(seg) / SR))
                                if len(pending) >= buf_limit:
                                    flush_pending(pending)
                    flush_pending(pending)
                    drain_writes()
                finally:
                    drain_writes()
                    shutil.rmtree(tmp, ignore_errors=True)

                if total_s < args.target_hours * 3600:
                    open(marker, "w").close()
                log(f"   done {sub}/{sid}: +{kept_run} kept, {dropped_cer} cer-drop, {dropped_filt} filt-drop | "
                    f"total {total_s/3600:.2f} h")
        finally:
            if prefetched is not None and prefetched.done() and not prefetched.cancelled():
                try:
                    ptmp, _, _ = prefetched.result()
                    shutil.rmtree(ptmp, ignore_errors=True)
                except Exception:
                    pass

    log(f"== finished: {len(seen_ids)} clips ({total_s/3600:.1f} h) -> {manifest_path}")


if __name__ == "__main__":
    main()
