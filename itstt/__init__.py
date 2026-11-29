"""Shared helpers for the Italian Moonshine STT toolkit."""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# Same default as config.env: store/ in the repo. Scripts still need `source config.env`
# for HF_HOME and the rest, but a forgotten source no longer writes data somewhere else.
DATA_ROOT = os.path.abspath(os.path.expanduser(os.environ.get("DATA_ROOT", os.path.join(ROOT, "store"))))

# Layout under DATA_ROOT
DIRS = {
    "raw": os.path.join(DATA_ROOT, "raw"),            # untouched downloads (tarballs, tsv)
    "audio": os.path.join(DATA_ROOT, "audio"),        # converted 16 kHz mono FLAC, per source
    "manifests": os.path.join(DATA_ROOT, "manifests"),  # per-source JSONL manifests
    "text": os.path.join(DATA_ROOT, "text"),          # text corpora
    "noise": os.path.join(DATA_ROOT, "noise"),        # MUSAN, RIRs, kiosk noise
    "dataset": os.path.join(DATA_ROOT, "dataset"),    # final train/valid/eval manifests
    "runs": os.path.join(DATA_ROOT, "runs"),          # training runs / checkpoints
    "export": os.path.join(DATA_ROOT, "export"),      # exported .onnx / .ort models
}


def ensure_dirs():
    for d in DIRS.values():
        os.makedirs(d, exist_ok=True)


def log(*a):
    print(*a, file=sys.stderr, flush=True)
