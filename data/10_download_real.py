#!/usr/bin/env python3
"""Download real Italian speech from the Hugging Face hub and convert to 16 kHz FLAC + manifests.

Sources (all public, no login needed):
  mls        facebook/multilingual_librispeech, config "italian"  ~250 h train, CC BY 4.0
             audiobooks; transcripts are lowercase without punctuation (see 13_restore_punct.py)
  voxpopuli  facebook/voxpopuli, "it"   ~90 h transcribed (17 GB Parquet), CC0; European Parliament,
             cased + punctuated
  fleurs     google/fleurs, "it_it"     dev + test by default (EVAL ONLY), CC BY 4.0
             --fleurs-train also imports its ~10 h train split (off by default: read Wikipedia
             sentences are the same domain as the FLEURS test set and would flatter the score)

Raw files are downloaded with huggingface_hub (resumable) into $DATA_ROOT/raw/<source>, then
converted in parallel. Re-running skips work already done.

Usage:
  python data/10_download_real.py --sources mls voxpopuli fleurs
  python data/10_download_real.py --sources mls --max-hours 20     # quick pilot subset
"""
import argparse
import csv
import glob
import io
import os
import re
import sys
import tarfile
from concurrent.futures import ProcessPoolExecutor, as_completed

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from itstt import DIRS, ensure_dirs, log  # noqa: E402
from itstt import manifest as mf  # noqa: E402
from itstt.audio import load_audio, write_flac, SR  # noqa: E402
from itstt.textnorm import normalize_label  # noqa: E402

csv.field_size_limit(10**9)
MIN_S, MAX_S = 0.5, 30.0


def snapshot(repo, patterns, dest):
    from huggingface_hub import snapshot_download
    log(f"-- downloading {repo} {patterns} -> {dest}")
    return snapshot_download(repo_id=repo, repo_type="dataset", allow_patterns=patterns,
                             local_dir=dest, max_workers=8)


def split_of(path):
    p = path.lower()
    for name, canon in (("train", "train"), ("validation", "dev"), ("dev", "dev"), ("test", "test")):
        if re.search(rf"(^|[/_\-.]){name}([/_\-.]|$)", p):
            return canon
    return None


def clip_path(source, split, cid):
    safe = re.sub(r"[^A-Za-z0-9_\-]", "_", cid)
    return os.path.join(DIRS["audio"], source, split, safe[-3:], safe + ".flac")


def part_paths(source, unit):
    base = os.path.join(DIRS["manifests"], "parts", source, re.sub(r"[^A-Za-z0-9_\-.]", "_", unit))
    return base + ".jsonl", base + ".done"


# ------------------------------------------------------------------- MLS (parquet)

# Column names differ between datasets; first one present wins.
PARQUET_COLS = {
    "mls": {"id": ["id", "file", "original_path"], "text": ["transcript", "text"],
            "speaker": ["speaker_id"], "style": "lower"},
    # VoxPopuli: raw_text is cased + punctuated; normalized_text is lowercase. Clips with an
    # empty raw_text are skipped rather than trained on lowercase text.
    "voxpopuli": {"id": ["audio_id", "id"], "text": ["raw_text"],
                  "speaker": ["speaker_id"], "style": "cased"},
}


def parquet_worker(source, pq_path, split, budget_s):
    import pyarrow.parquet as pq
    spec = PARQUET_COLS[source]
    out, done = part_paths(source, os.path.basename(pq_path))
    if os.path.exists(done):
        return out, 0.0
    prev = mf.read_all(out) if os.path.exists(out) else []
    have = {r["id"] for r in prev}
    tot = sum(r["duration"] for r in prev)  # hours already converted count toward the cap
    if budget_s and tot >= budget_s:
        return out, 0.0
    pf = pq.ParquetFile(pq_path)
    names = set(pf.schema_arrow.names)
    pick = lambda keys: next((k for k in keys if k in names), None)  # noqa: E731
    idc, textc, spkc = pick(spec["id"]), pick(spec["text"]), pick(spec["speaker"])
    if "audio" not in names or not idc or not textc:
        raise RuntimeError(f"{pq_path}: unexpected columns {sorted(names)}")
    cols = [c for c in ("audio", idc, textc, spkc) if c]
    with mf.Writer(out) as w:
        for batch in pf.iter_batches(batch_size=64, columns=cols):
            for r in batch.to_pylist():
                cid = f"{source}:{r[idc]}"
                text = (r.get(textc) or "").strip()
                if cid in have or not text:
                    continue
                a = r["audio"]
                x = load_audio(a["bytes"] if isinstance(a, dict) else a)
                d = len(x) / SR
                if not (MIN_S <= d <= MAX_S):
                    continue
                path = clip_path(source, split, str(r[idc]))
                write_flac(path, x)
                w.write({"id": cid, "audio": path, "text": normalize_label(text), "duration": round(d, 3),
                         "source": source, "kind": "real", "split": split,
                         "speaker": f"{source}:{r.get(spkc, '') if spkc else ''}", "text_style": spec["style"]})
                tot += d
                if budget_s and tot >= budget_s:
                    return out, tot
    open(done, "w").close()
    return out, tot


def run_parquet_source(source, files, dest, args):
    n_train = sum(split_of(os.path.relpath(f, dest)) == "train" for f in files)
    budget = args.max_hours * 3600 / max(1, n_train) if args.max_hours else 0
    jobs = []
    with ProcessPoolExecutor(args.workers) as ex:
        for f in files:
            sp = split_of(os.path.relpath(f, dest))
            if sp is None:
                log("   skip (unknown split):", f)
                continue
            jobs.append(ex.submit(parquet_worker, source, f, sp, budget if sp == "train" else 0))
        run_jobs(jobs, source)


def do_mls(args):
    dest = os.path.join(DIRS["raw"], "mls")
    snapshot("facebook/multilingual_librispeech", ["italian/*", "*italian*"], dest)
    files = [f for f in glob.glob(os.path.join(dest, "**", "*.parquet"), recursive=True)
             if "italian" in f.lower() and "hours" not in f.lower()]
    if not files:
        sys.exit("!! no Italian MLS parquet files found under " + dest)
    run_parquet_source("mls", files, dest, args)


# ------------------------------------------------------------------- tar + tsv sources

def read_tsv(path, header=True):
    with open(path, encoding="utf-8", newline="") as f:
        rd = csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE)
        rows = list(rd)
    if not header:
        return rows
    hdr, body = rows[0], rows[1:]
    return [dict(zip(hdr, r)) for r in body]


def tar_worker(source, tar_path, split, meta, budget_s):
    """meta: {member_stem: dict(id, text, speaker)}"""
    out, done = part_paths(source, os.path.basename(tar_path))
    if os.path.exists(done):
        return out, 0.0
    have = mf.existing_ids(out)
    tot = 0.0
    with mf.Writer(out) as w, tarfile.open(tar_path, "r|*") as tf:
        for m in tf:
            if not m.isfile():
                continue
            stem = os.path.splitext(os.path.basename(m.name))[0]
            info = meta.get(stem) or meta.get(os.path.basename(m.name))
            if not info:
                continue
            cid = f"{source}:{info['id']}"
            if cid in have:
                continue
            x = load_audio(tf.extractfile(m).read())
            d = len(x) / SR
            if not (MIN_S <= d <= MAX_S):
                continue
            path = clip_path(source, split, info["id"])
            write_flac(path, x)
            w.write({"id": cid, "audio": path, "text": normalize_label(info["text"]), "duration": round(d, 3),
                     "source": source, "kind": "real", "split": split,
                     "speaker": f"{source}:{info.get('speaker', '')}", "text_style": "cased"})
            tot += d
            if budget_s and tot >= budget_s:
                return out, tot
    open(done, "w").close()
    return out, tot


def do_voxpopuli(args):
    # The hub copy is Parquet under it/ (converted from the original tar + tsv layout).
    dest = os.path.join(DIRS["raw"], "voxpopuli")
    snapshot("facebook/voxpopuli", ["it/*.parquet"], dest)
    files = sorted(glob.glob(os.path.join(dest, "it", "*.parquet")))
    if not files:
        sys.exit("!! no Italian VoxPopuli parquet files found under " + dest)
    run_parquet_source("voxpopuli", files, dest, args)


def do_fleurs(args):
    dest = os.path.join(DIRS["raw"], "fleurs")
    snapshot("google/fleurs", ["data/it_it/*", "data/it_it/**"], dest)
    base = os.path.join(dest, "data", "it_it")
    splits = ["dev", "test"] + (["train"] if args.fleurs_train else [])
    jobs = []
    with ProcessPoolExecutor(args.workers) as ex:
        for sp in splits:
            tsv = os.path.join(base, f"{sp}.tsv")
            tar = os.path.join(base, "audio", f"{sp}.tar.gz")
            if not (os.path.exists(tsv) and os.path.exists(tar)):
                log(f"!! FLEURS {sp}: missing {tsv} or {tar}")
                continue
            meta = {}
            for row in read_tsv(tsv, header=False):
                # columns: id, file_name, raw_transcription, transcription, phonemes?, num_samples, gender
                fi = next((i for i, c in enumerate(row) if c.endswith(".wav")), 1)
                fname, raw = row[fi], row[fi + 1]
                meta[os.path.splitext(fname)[0]] = {"id": os.path.splitext(fname)[0], "text": raw,
                                                    "speaker": f"{row[0]}"}  # FLEURS has no speaker ids; sentence id
            jobs.append(ex.submit(tar_worker, "fleurs", tar, sp, meta, 0))
        run_jobs(jobs, "fleurs")


# ------------------------------------------------------------------- common

def run_jobs(jobs, source):
    from tqdm import tqdm
    tot = 0.0
    for j in tqdm(as_completed(jobs), total=len(jobs), desc=source):
        try:
            _, s = j.result()
            tot += s
        except Exception as e:
            log(f"!! {source} job failed: {type(e).__name__}: {e}  (re-run to retry)")
    log(f"   {source}: +{tot/3600:.1f} h this run")
    merge_parts(source)


def merge_parts(source):
    """Concatenate part manifests into manifests/<source>_<split>.jsonl."""
    by_split = {}
    for p in sorted(glob.glob(os.path.join(DIRS["manifests"], "parts", source, "*.jsonl"))):
        for r in mf.read(p):
            by_split.setdefault(r["split"], {})[r["id"]] = r
    for sp, recs in by_split.items():
        out = os.path.join(DIRS["manifests"], f"{source}_{sp}.jsonl")
        mf.write_all(out, recs.values())
        log(f"   wrote {out}: {len(recs)} clips, {mf.hours(recs.values()):.1f} h")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sources", nargs="+", default=["fleurs", "voxpopuli", "mls"],
                    choices=["mls", "voxpopuli", "fleurs"])
    ap.add_argument("--max-hours", type=float, default=0, help="cap TRAIN hours per source (0 = all)")
    ap.add_argument("--fleurs-train", action="store_true", help="also import FLEURS train (not recommended)")
    ap.add_argument("--workers", type=int, default=int(os.environ.get("NUM_WORKERS", os.cpu_count() or 4)))
    args = ap.parse_args()
    ensure_dirs()
    for s in args.sources:
        {"mls": do_mls, "voxpopuli": do_voxpopuli, "fleurs": do_fleurs}[s](args)


if __name__ == "__main__":
    main()
