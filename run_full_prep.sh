#!/usr/bin/env bash
# Prepare the full dataset for configs/full_small.yaml (resumable; stops after building manifests).
#
# Usage:
#   bash run_full_prep.sh                 # run all prep steps (1..5)
#   SYNTH_HOURS=0 bash run_full_prep.sh   # skip extra TTS synthesis (keep existing 22 h)
#   bash run_full_prep.sh 1               # run a single step (1..5)
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; cd "$HERE"
source config.env
[[ -x "$VENV/bin/python" ]] && source "$VENV/bin/activate"
unset HIP_VISIBLE_DEVICES

CFG=configs/full_small.yaml
STEP="${1:-all}"
SYNTH_HOURS="${SYNTH_HOURS:-120}"
# Piper is CPU-only (we keep the ~10+ h already rendered from the pilot); run Kokoro on GPU by default.
# Override with SYNTH_ENGINES="piper kokoro" to render more Piper clips too.
SYNTH_ENGINES="${SYNTH_ENGINES:-kokoro}"
run() { [[ "$STEP" == all || "$STEP" == "$1" ]]; }

echo "== Disk space on DATA_ROOT ($DATA_ROOT):"
df -h "$DATA_ROOT"

# --- 1. Full VoxPopuli (~90 h) + MLS (~250 h) real speech (resumes from pilot)
if run 1; then
  echo "== [1/5] Downloading & converting full VoxPopuli + MLS"
  python data/10_download_real.py --sources voxpopuli mls
fi

# --- 2. Restore punctuation on full MLS (GPU)
if run 2; then
  echo "== [2/5] Restoring punctuation on MLS"
  python data/13_restore_punct.py
fi

# --- 3. In-domain text corpus (LLM sentences if LLM_BASE_URL is set)
if run 3; then
  echo "== [3/5] Preparing text corpus"
  if [[ -n "${LLM_BASE_URL:-}" ]]; then
    python text/20_generate_sentences.py --per-scenario 1500
  else
    echo "   LLM_BASE_URL not set: skipping LLM travel/kiosk sentence generation"
  fi
  python text/22_prepare_text.py
fi

# --- 4. Synthetic speech (Kokoro on GPU by default; skipping extra CPU-only Piper clips)
if run 4; then
  if [[ "$SYNTH_HOURS" != "0" ]]; then
    echo "== [4/5] Synthesizing ~${SYNTH_HOURS} h ($SYNTH_ENGINES)"
    # shellcheck disable=SC2086
    python synth/30_synthesize.py --engines $SYNTH_ENGINES --hours "$SYNTH_HOURS" \
      --kokoro-device "${KOKORO_DEVICE:-cuda}"
  else
    echo "== [4/5] SYNTH_HOURS=0: skipping extra synthesis"
  fi
fi

# --- 5. Assemble full_small train/valid/eval manifests
if run 5; then
  echo "== [5/5] Building full_small dataset manifests"
  python data/40_build_dataset.py "$CFG"
  echo ""
  echo "== Done! Next steps:"
  echo "   1. Review $DATA_ROOT/dataset/full_small/stats.json"
  echo "   2. Smoke test: python train/50_train.py $CFG --dry-run 2>&1 | grep -v --line-buffered _container_"
  echo "   3. Train:      python train/50_train.py $CFG 2>&1 | grep -v --line-buffered _container_ | tee full_small.log"
fi
