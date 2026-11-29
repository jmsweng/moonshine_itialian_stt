#!/usr/bin/env python3
"""Add punctuation + sentence casing to lowercase transcripts (MLS).

Moonshine outputs cased, punctuated text. MLS labels are lowercase with no punctuation;
training on them as-is teaches the model to drop punctuation. This restores . , ? : with
oliverguhr/fullstop-punctuation-multilang-large (XLM-R, trained on en/de/fr/it, MIT)
and capitalizes sentence starts. Proper nouns stay lowercase (MLS gets text_style=restored
so train.py can down-weight it, and evaluate.py also reports case/punctuation-insensitive WER).

Usage: python data/13_restore_punct.py manifests/mls_train.jsonl [manifests/mls_dev.jsonl ...]
Writes <name>.restored.jsonl next to each input; 40_build_dataset.py prefers it when present.
"""
import os
import re
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from itstt import DIRS, log  # noqa: E402
from itstt import manifest as mf  # noqa: E402
from itstt.textnorm import capitalize_first  # noqa: E402

MODEL = "oliverguhr/fullstop-punctuation-multilang-large"


def restore_batch(texts, tok, model, device):
    words = [t.split() for t in texts]
    enc = tok(words, is_split_into_words=True, truncation=True, max_length=512,
              padding=True, return_tensors="pt")
    with torch.no_grad(), torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=device == "cuda"):
        logits = model(**{k: v.to(device) for k, v in enc.items()}).logits
    pred = logits.argmax(-1).cpu().tolist()
    id2label = model.config.id2label
    out = []
    for b, ws in enumerate(words):
        punct = [""] * len(ws)
        seen = set()
        for t, wid in enumerate(enc.word_ids(b)):
            if wid is None or wid in seen:
                continue
            seen.add(wid)
            lab = id2label[pred[b][t]]
            punct[wid] = "" if lab in ("0", "O") else (", " if lab == "-" else lab)  # '-' = dash; use comma
        s = ""
        for w, p in zip(ws, punct):
            s += w + p.strip() + " "
        s = s.strip()
        if not re.search(r"[.?!]$", s):
            s = s.rstrip(",:;") + "."
        # capitalize after sentence end
        s = re.sub(r"([.?!]\s+)([a-zàèéìòù])", lambda m: m.group(1) + m.group(2).upper(), capitalize_first(s))
        out.append(s)
    return out


def main():
    paths = sys.argv[1:] or [os.path.join(DIRS["manifests"], f"mls_{s}.jsonl") for s in ("train", "dev", "test")]
    from transformers import AutoTokenizer, AutoModelForTokenClassification
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForTokenClassification.from_pretrained(MODEL).to(device).eval()
    from tqdm import tqdm
    for p in paths:
        if not os.path.isabs(p) and not os.path.exists(p):
            p = os.path.join(DIRS["manifests"], os.path.basename(p))
        if not os.path.exists(p):
            log("skip missing", p)
            continue
        recs = mf.read_all(p)
        out_path = p.replace(".jsonl", ".restored.jsonl")
        bs = 64
        for i in tqdm(range(0, len(recs), bs), desc=os.path.basename(p)):
            chunk = recs[i:i + bs]
            for r, t in zip(chunk, restore_batch([r["text"] for r in chunk], tok, model, device)):
                r["text_orig"] = r["text"]
                r["text"] = t
                r["text_style"] = "restored"
        mf.write_all(out_path, recs)
        log(f"wrote {out_path}")
        for r in recs[:5]:
            log("   ", r["text_orig"], "\n -> ", r["text"])


if __name__ == "__main__":
    main()
