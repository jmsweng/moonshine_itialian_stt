#!/usr/bin/env bash
# Stage-2 clean cooldown fine-tune from full_small/best (drops MLS, normalizes numbers, lighter aug).
#
# Usage:
#   bash run_cooldown.sh            # run all steps (1..4)
#   bash run_cooldown.sh 2          # run a single step (1=dataset, 2=train, 3=eval, 4=export)
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; cd "$HERE"
source config.env
[[ -x "$VENV/bin/python" ]] && source "$VENV/bin/activate"
unset HIP_VISIBLE_DEVICES

CFG=configs/cooldown_small.yaml
INIT="${INIT_CKPT:-$DATA_ROOT/runs/full_small/best}"
STEP="${1:-all}"
run() { [[ "$STEP" == all || "$STEP" == "$1" ]]; }

# --- 1. Build clean cooldown dataset (no MLS, digits normalized)
if run 1; then
  echo "== [1/4] Building cooldown_small dataset"
  python data/40_build_dataset.py "$CFG"
fi

# --- 2. Cooldown fine-tune from full_small/best
if run 2; then
  echo "== [2/4] Cooldown training from $INIT"
  python train/50_train.py "$CFG" --init-from "$INIT"
fi

# --- 3. Evaluate (raw and with --itn)
if run 3; then
  BEST="$DATA_ROOT/runs/cooldown_small/best"
  echo "== [3/4] Evaluating $BEST"
  python train/51_evaluate.py "$BEST" --config "$CFG"
  echo "== [3/4] Evaluating $BEST with --itn"
  python train/51_evaluate.py "$BEST" --config "$CFG" --itn
fi

# --- 4. Export to .ort + CPU load test
if run 4; then
  echo "== [4/4] Exporting cooldown_small/best to .ort"
  bash export/60_export.sh "$DATA_ROOT/runs/cooldown_small/best" small
fi
