#!/usr/bin/env bash
# Set up the training box: system packages, venv, ROCm PyTorch, Python deps,
# moonshine-voice[finetune], and the reference repos.
#
# Assumes Ubuntu/Debian with the ROCm kernel driver already working
# (`rocminfo` lists gfx1201). Re-runnable: each step skips what's already done.
#
# Usage: bash setup/00_install.sh            # everything
#        SKIP_APT=1 bash setup/00_install.sh  # no sudo / not Debian
set -euo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"
source "$HERE/config.env"

echo "== Italian STT setup =="
echo "DATA_ROOT=$DATA_ROOT  VENV=$VENV"
mkdir -p "$DATA_ROOT" "$HF_HOME" "$REPOS_DIR"

# ---------------------------------------------------------------- system deps
if [[ "${SKIP_APT:-0}" != "1" ]] && command -v apt-get >/dev/null; then
  echo "-- apt packages (ffmpeg, sox, espeak-ng, libsndfile, git-lfs, aria2)"
  sudo apt-get update -y
  sudo apt-get install -y ffmpeg sox libsox-fmt-mp3 espeak-ng libsndfile1 \
       git git-lfs aria2 python3-venv python3-dev build-essential pigz
fi

if command -v rocminfo >/dev/null; then
  if rocminfo | grep -q gfx120; then echo "-- ROCm sees a gfx120x GPU: ok"
  else echo "!! rocminfo does not list gfx120x. Fix the ROCm driver before training."; fi
else
  echo "!! rocminfo not found. Install ROCm (see the AMD Radeon AI PRO guide) before training."
fi

# ---------------------------------------------------------------- venv
PY="${PYTHON:-python3.12}"
command -v "$PY" >/dev/null || PY=python3
if [[ ! -x "$VENV/bin/python" ]]; then
  echo "-- creating venv with $PY"
  "$PY" -m venv "$VENV"
fi
source "$VENV/bin/activate"
python -m pip install -U pip wheel setuptools

# ---------------------------------------------------------------- torch (ROCm)
if python -c "import torch,sys; sys.exit(0 if torch.version.hip else 1)" 2>/dev/null; then
  echo "-- ROCm torch already installed: $(python -c 'import torch;print(torch.__version__)')"
else
  echo "-- installing ROCm PyTorch from $TORCH_INDEX_URL"
  python -m pip install --index-url "$TORCH_INDEX_URL" torch torchaudio
fi

# ---------------------------------------------------------------- python deps
# Install the rest WITHOUT letting pip replace torch with a CUDA build.
python -m pip install -r "$HERE/setup/requirements.txt"
python -m pip install "moonshine-voice[finetune]"
# moonshine-voice[finetune] may pull a CUDA/CPU torch; check and repair.
if ! python -c "import torch,sys; sys.exit(0 if torch.version.hip else 1)"; then
  echo "!! a dependency replaced ROCm torch; reinstalling ROCm torch"
  python -m pip install --force-reinstall --no-deps --index-url "$TORCH_INDEX_URL" torch torchaudio
fi

# Optional synthesis engines (CPU-only / pure torch; no CUDA-only extras).
python -m pip install "piper-tts>=1.3" "kokoro>=0.9" "misaki[en]" || \
  echo "!! piper/kokoro install failed; synthesis step will tell you what's missing"
# XTTS-v2 (voice cloning) is optional and heavier; install on demand:
#   pip install coqui-tts      # check it does not pull bitsandbytes/deepspeed

# ---------------------------------------------------------------- repos
clone() { [[ -d "$REPOS_DIR/$2/.git" ]] || git clone --depth 1 "$1" "$REPOS_DIR/$2"; }
clone https://github.com/moonshine-ai/moonshine.git moonshine            # quantize-streaming-model.sh
clone https://github.com/pierre-cheneau/finetune-moonshine-asr.git finetune-moonshine-asr  # reference

# ---------------------------------------------------------------- record versions
python - <<'EOF'
import importlib, torch
mods = ["transformers", "datasets", "moonshine_voice", "onnxruntime", "jiwer", "soundfile"]
print("torch", torch.__version__, "hip", torch.version.hip, "gpu", torch.cuda.is_available())
for m in mods:
    try:
        mod = importlib.import_module(m); print(m, getattr(mod, "__version__", "?"))
    except Exception as e:
        print(m, "MISSING", e)
EOF
python -m pip freeze > "$DATA_ROOT/pip-freeze.txt"
echo "== done. Next: source $VENV/bin/activate && python setup/01_check_env.py"
