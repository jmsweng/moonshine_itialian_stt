#!/usr/bin/env python3
"""Download general Italian sentence corpora.

  tatoeba   Italian sentences from Tatoeba (CC BY 2.0 FR), several hundred thousand,
            short conversational sentences. Written to $DATA_ROOT/text/tatoeba_ita.txt
Common Voice sentences come from data/11_import_common_voice.py (text/cv_sentences.txt).
Any other plain-text file (one sentence per line) can be passed to 22_prepare_text.py --extra.
"""
import bz2
import csv
import os
import sys
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from itstt import DIRS, ensure_dirs, log  # noqa: E402

TATOEBA = "https://downloads.tatoeba.org/exports/per_language/ita/ita_sentences.tsv.bz2"


def main():
    ensure_dirs()
    raw = os.path.join(DIRS["raw"], "ita_sentences.tsv.bz2")
    if not os.path.exists(raw):
        log("-- downloading", TATOEBA)
        urllib.request.urlretrieve(TATOEBA, raw + ".tmp")
        os.replace(raw + ".tmp", raw)
    out = os.path.join(DIRS["text"], "tatoeba_ita.txt")
    n = 0
    csv.field_size_limit(10**9)
    with bz2.open(raw, "rt", encoding="utf-8") as f, open(out, "w", encoding="utf-8") as o:
        for row in csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
            if len(row) >= 3 and row[1] == "ita":
                o.write(row[2].strip() + "\n")
                n += 1
    log(f"wrote {out}: {n} sentences")


if __name__ == "__main__":
    main()
