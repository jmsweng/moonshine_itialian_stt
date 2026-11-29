#!/usr/bin/env python3
"""Build the TTS text corpus: clean, canonicalize, dedupe, remove anything in an eval set,
and produce the spoken form for TTS.

Inputs (whichever exist):
  text/llm_sentences.jsonl   in-domain, from 20_generate_sentences.py   (all kept)
  text/tatoeba_ita.txt       from 21_fetch_text.py                      (capped, --max-tatoeba)
  text/cv_sentences.txt      from 11_import_common_voice.py             (capped, --max-cv)
  --extra FILE ...           any one-sentence-per-line files            (all kept)

Eval leakage: every sentence in an eval manifest (fleurs_*, cv_dev/test, kiosk_*) and in
tools/kiosk_phrases_it.txt is removed, so synthetic training audio never says an eval sentence.

Output: text/corpus.jsonl  {id, text (label), tts_text (spoken form), origin, scenario}
"""
import argparse
import glob
import hashlib
import json
import os
import random
import re
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from itstt import DIRS, ROOT, ensure_dirs, log  # noqa: E402
from itstt import manifest as mf  # noqa: E402
from itstt.textnorm import normalize_label, dedupe_key, is_clean, verbalize, capitalize_first  # noqa: E402


def canonical_label(s, numbers="digits"):
    """Project label conventions on top of normalize_label()."""
    s = normalize_label(s)
    # currency: "€ 12,50" / "12,50 €" / "EUR 5" -> "12,50 euro"
    s = re.sub(r"(?:€|EUR)\s?(\d[\d.]*(?:,\d{1,2})?)", r"\1 euro", s)
    s = re.sub(r"(\d[\d.]*(?:,\d{1,2})?)\s?(?:€|EUR\b)", r"\1 euro", s)
    s = re.sub(r"\s+", " ", s).strip()
    if numbers == "words":
        s = verbalize(s)
    return capitalize_first(s)


def eval_keys():
    keys = set()
    pats = ["fleurs_*.jsonl", "cv_dev.jsonl", "cv_test.jsonl", "kiosk_*.jsonl", "*_test.jsonl"]
    for pat in pats:
        for p in glob.glob(os.path.join(DIRS["manifests"], pat)):
            for r in mf.read(p):
                keys.add(dedupe_key(r["text"]))
    kp = os.path.join(ROOT, "tools", "kiosk_phrases_it.txt")
    if os.path.exists(kp):
        for line in open(kp, encoding="utf-8"):
            if line.strip() and not line.startswith("#"):
                keys.add(dedupe_key(line))
    return keys


def lines(path):
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield line


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--numbers", choices=["digits", "words"], default="digits",
                    help="how numbers appear in LABELS (TTS always hears words)")
    ap.add_argument("--max-tatoeba", type=int, default=150000)
    ap.add_argument("--max-cv", type=int, default=40000)
    ap.add_argument("--max-words", type=int, default=25)
    ap.add_argument("--extra", nargs="*", default=[])
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    ensure_dirs()
    rng = random.Random(args.seed)
    banned = eval_keys()
    log(f"eval sentences excluded: {len(banned)}")

    seen = set(banned)
    out, stats = [], Counter()

    def add(raw, origin, scenario="", cap=None):
        if cap is not None and stats[origin] >= cap:
            return
        try:
            label = canonical_label(raw, args.numbers)
        except Exception:
            stats[origin + ":error"] += 1
            return
        if not is_clean(label, max_words=args.max_words):
            stats[origin + ":unclean"] += 1
            return
        k = dedupe_key(label)
        if k in seen:
            stats[origin + (":eval" if k in banned else ":dup")] += 1
            return
        try:
            spoken = verbalize(label)
        except Exception:
            stats[origin + ":verbalize_error"] += 1
            return
        if re.search(r"\d", spoken):
            stats[origin + ":digits_left"] += 1
            return
        seen.add(k)
        sid = origin[:3] + "_" + hashlib.sha1(k.encode()).hexdigest()[:12]
        out.append({"id": sid, "text": label, "tts_text": spoken, "origin": origin, "scenario": scenario})
        stats[origin] += 1

    llm = os.path.join(DIRS["text"], "llm_sentences.jsonl")
    if os.path.exists(llm):
        for line in open(llm, encoding="utf-8"):
            r = json.loads(line)
            add(r["text"], "llm", r.get("scenario", ""))
    for p in args.extra:
        for s in lines(p):
            add(s, "extra:" + os.path.basename(p))

    tat = os.path.join(DIRS["text"], "tatoeba_ita.txt")
    if os.path.exists(tat):
        sents = list(lines(tat))
        rng.shuffle(sents)
        for s in sents:
            # Tatoeba is full of "Tom" and "Mary" sentences; keep a few.
            if re.search(r"\b(Tom|Mary)\b", s) and rng.random() < 0.85:
                continue
            add(s, "tatoeba", cap=args.max_tatoeba)
    cv = os.path.join(DIRS["text"], "cv_sentences.txt")
    if os.path.exists(cv):
        sents = list(lines(cv))
        rng.shuffle(sents)
        for s in sents:
            add(s, "cv_text", cap=args.max_cv)

    path = os.path.join(DIRS["text"], "corpus.jsonl")
    mf.write_all(path, out)
    log(f"wrote {path}: {len(out)} sentences")
    for k, v in sorted(stats.items()):
        log(f"   {k}: {v}")
    for r in rng.sample(out, min(8, len(out))):
        log(f"   [{r['origin']}] {r['text']}\n        -> {r['tts_text']}")


if __name__ == "__main__":
    main()
