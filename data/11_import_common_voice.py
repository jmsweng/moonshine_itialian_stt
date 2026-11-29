#!/usr/bin/env python3
"""Import Mozilla Common Voice Italian (downloaded by hand from Mozilla Data Collective).

Common Voice is no longer on the Hugging Face hub. Download it yourself:
  1. Sign in at https://datacollective.mozillafoundation.org and search
     "Common Voice Scripted Speech - Italian" (pick the newest version, e.g. 24.0 or 25.0;
     ~10 GB MP3, ~360 h validated, ~7,300 speakers, CC0).
  2. Accept the terms, download the .tar.gz to $DATA_ROOT/raw/cv/.
  3. python data/11_import_common_voice.py --archive $DATA_ROOT/raw/cv/<file>.tar.gz

What gets imported:
  train, dev, test    the official splits (test/dev go to EVAL only; never trained on)
  --train-from validated (default on) also adds validated clips to train when their
                      speaker AND sentence are absent from dev and test. The official
                      train.tsv is a small subset of validated; `validated` contains every
                      test clip, so it is never used without this filter.
  invalidated / other are never used.

Also writes $DATA_ROOT/text/cv_sentences.txt (all validated sentence texts) for the text corpus.
"""
import argparse
import csv
import glob
import os
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from itstt import DIRS, ensure_dirs, log  # noqa: E402
from itstt import manifest as mf  # noqa: E402
from itstt.audio import load_with_ffmpeg, write_flac, SR  # noqa: E402
from itstt.textnorm import normalize_label, dedupe_key  # noqa: E402

csv.field_size_limit(10**9)


def read_tsv(path):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE))


def find_lang_dir(root):
    for p in glob.glob(os.path.join(root, "**", "validated.tsv"), recursive=True):
        if os.path.isdir(os.path.join(os.path.dirname(p), "clips")):
            return os.path.dirname(p)
    sys.exit(f"!! could not find <lang>/validated.tsv + clips/ under {root}")


def convert(job):
    src, dst = job
    if os.path.exists(dst):
        import soundfile as sf
        return sf.info(dst).frames / SR
    try:
        x = load_with_ffmpeg(src)
    except subprocess.CalledProcessError:
        return None
    if not (0.5 <= len(x) / SR <= 30):
        return None
    return write_flac(dst, x)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--archive", help="the .tar.gz from Mozilla Data Collective")
    g.add_argument("--dir", help="an already-extracted corpus directory")
    ap.add_argument("--train-from", choices=["train", "validated"], default="validated")
    ap.add_argument("--min-upvotes", type=int, default=2)
    ap.add_argument("--workers", type=int, default=int(os.environ.get("NUM_WORKERS", os.cpu_count() or 4)))
    args = ap.parse_args()
    ensure_dirs()

    root = args.dir
    if args.archive:
        root = os.path.join(DIRS["raw"], "cv", "extracted")
        marker = os.path.join(root, ".extracted")
        if not os.path.exists(marker):
            os.makedirs(root, exist_ok=True)
            log(f"-- extracting {args.archive} (~10 GB, several minutes)")
            comp = ["--use-compress-program=pigz"] if subprocess.run(["which", "pigz"], capture_output=True).returncode == 0 else ["-z"]
            subprocess.run(["tar", *comp, "-xf", args.archive, "-C", root], check=True)
            open(marker, "w").close()
    lang = find_lang_dir(root)
    log("-- corpus:", lang)

    rows = {s: read_tsv(os.path.join(lang, f"{s}.tsv")) for s in ("train", "dev", "test", "validated")
            if os.path.exists(os.path.join(lang, f"{s}.tsv"))}
    for s, r in rows.items():
        log(f"   {s}.tsv: {len(r)} rows")

    held_speakers = {r["client_id"] for s in ("dev", "test") for r in rows.get(s, [])}
    held_sents = {dedupe_key(r["sentence"]) for s in ("dev", "test") for r in rows.get(s, [])}
    held_paths = {r["path"] for s in ("dev", "test") for r in rows.get(s, [])}

    plan = {"dev": rows.get("dev", []), "test": rows.get("test", [])}
    train = {r["path"]: r for r in rows.get("train", [])}
    if args.train_from == "validated":
        added = 0
        for r in rows["validated"]:
            if r["path"] in train or r["path"] in held_paths:
                continue
            if r["client_id"] in held_speakers or dedupe_key(r["sentence"]) in held_sents:
                continue
            try:
                if int(r.get("up_votes") or 0) < args.min_upvotes:
                    continue
            except ValueError:
                pass
            train[r["path"]] = r
            added += 1
        log(f"   +{added} validated clips added to train (speaker- and sentence-disjoint from dev/test)")
    plan["train"] = list(train.values())

    # leakage check
    tr_sents = {dedupe_key(r["sentence"]) for r in plan["train"]}
    tr_spk = {r["client_id"] for r in plan["train"]}
    log(f"   leakage check: sentences in train∩(dev∪test) = {len(tr_sents & held_sents)}, "
        f"speakers = {len(tr_spk & held_speakers)} (official train.tsv may share a few speakers)")

    for split, recs in plan.items():
        jobs, meta = [], []
        for r in recs:
            text = normalize_label(r["sentence"])
            if not text:
                continue
            cid = os.path.splitext(r["path"])[0]
            dst = os.path.join(DIRS["audio"], "cv", split, cid[-3:], cid + ".flac")
            jobs.append((os.path.join(lang, "clips", r["path"]), dst))
            meta.append({"id": f"cv:{cid}", "audio": dst, "text": text, "source": "cv", "kind": "real",
                         "split": split, "speaker": f"cv:{r['client_id'][:16]}", "text_style": "cased",
                         "gender": r.get("gender", ""), "accent": r.get("accents", r.get("accent", ""))})
        log(f"-- converting {split}: {len(jobs)} clips with {args.workers} workers")
        from tqdm import tqdm
        out = []
        with ProcessPoolExecutor(args.workers) as ex:
            for m, d in zip(meta, tqdm(ex.map(convert, jobs, chunksize=64), total=len(jobs), desc=f"cv {split}")):
                if d:
                    m["duration"] = round(d, 3)
                    out.append(m)
        path = os.path.join(DIRS["manifests"], f"cv_{split}.jsonl")
        mf.write_all(path, out)
        log(f"   wrote {path}: {len(out)} clips, {mf.hours(out):.1f} h")

    # sentences for the text corpus (dev/test sentences excluded)
    sents = sorted({normalize_label(r["sentence"]) for r in rows["validated"]
                    if dedupe_key(r["sentence"]) not in held_sents})
    p = os.path.join(DIRS["text"], "cv_sentences.txt")
    with open(p, "w", encoding="utf-8") as f:
        f.write("\n".join(sents) + "\n")
    log(f"   wrote {p}: {len(sents)} sentences")


if __name__ == "__main__":
    main()
