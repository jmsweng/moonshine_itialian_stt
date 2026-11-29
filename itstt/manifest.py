"""JSONL manifests.

One line per clip. Keys used everywhere (the official `moonshine-voice finetune`
trainer reads `audio` + `text`; the rest is ours):
  id          unique id, prefixed by source (e.g. "mls:1234_5678_000001")
  audio       absolute path to a 16 kHz mono FLAC
  text        label: cased, punctuated, NFC Italian (see itstt.textnorm)
  duration    seconds
  source      mls | voxpopuli | fleurs | cv | tts_piper | tts_kokoro | tts_xtts | kiosk ...
  kind        real | synthetic
  split       train | dev | test
  speaker     speaker id within the source (for speaker-disjoint splits)
  text_style  cased | lower | restored   (MLS is lowercase without punctuation)
"""
import json
import os


def read(path):
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def read_all(path):
    return list(read(path)) if os.path.exists(path) else []


def existing_ids(path):
    """For resuming: ids already written to a manifest."""
    if not os.path.exists(path):
        return set()
    ids = set()
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                ids.add(json.loads(line)["id"])
            except Exception:
                pass  # tolerate a truncated last line from a killed run
    return ids


class Writer:
    """Append-only JSONL writer, flushed per line so an interrupted run can resume."""

    def __init__(self, path, mode="a"):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        self.f = open(path, mode, encoding="utf-8")

    def write(self, rec):
        self.f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        self.f.flush()

    def close(self):
        self.f.close()

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()


def write_all(path, recs):
    with Writer(path, "w") as w:
        for r in recs:
            w.write(r)


def hours(recs):
    return sum(r.get("duration", 0) for r in recs) / 3600
