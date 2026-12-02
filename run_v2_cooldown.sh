#!/usr/bin/env bash
# Stage-2 clean cooldown fine-tune from v2_small/best (drops MLS, lighter aug, 3,000 steps @ lr 1e-5).
#
# Usage:
#   bash run_v2_cooldown.sh         # run all steps (1..4)
#   bash run_v2_cooldown.sh 2       # run a single step (1=dataset, 2=train, 3=eval, 4=export)
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; cd "$HERE"
source config.env
[[ -x "$VENV/bin/python" ]] && source "$VENV/bin/activate"
unset HIP_VISIBLE_DEVICES

CFG=configs/v2_cooldown_small.yaml
INIT="${INIT_CKPT:-$DATA_ROOT/runs/v2_small/best}"
BEST="$DATA_ROOT/runs/v2_cooldown_small/best"
STEP="${1:-all}"
run() { [[ "$STEP" == all || "$STEP" == "$1" ]]; }

# --- 1. Build clean cooldown dataset (no MLS, digits normalized)
if run 1; then
  echo "== [1/4] Building v2_cooldown_small dataset"
  python data/40_build_dataset.py "$CFG"
fi

# --- 2. Cooldown fine-tune from v2_small/best (auto-resume on transient ROCm aborts)
if run 2; then
  echo "== [2/4] Cooldown training from $INIT"
  MAX_RETRIES="${MAX_RETRIES:-10}"
  for attempt in $(seq 1 "$MAX_RETRIES"); do
    t0=$(date +%s)
    set +e
    python train/50_train.py "$CFG" --init-from "$INIT"
    rc=$?
    set -e
    [[ "$rc" -eq 0 ]] && break
    elapsed=$(( $(date +%s) - t0 ))
    if [[ "$elapsed" -lt 90 || "$attempt" -ge "$MAX_RETRIES" ]]; then
      echo "!! training exited ($rc) after ${elapsed}s (attempt $attempt/$MAX_RETRIES); aborting"
      exit "$rc"
    fi
    echo "!! training exited ($rc) after ${elapsed}s; checking GPU health before auto-resume..."
    sleep 10
    if ! python -c "import torch; assert torch.cuda.is_available(); x = torch.ones(1024, device='cuda'); assert (x @ x).item() == 1024.0"; then
      echo "!! GPU health check failed (reboot needed); aborting"
      exit "$rc"
    fi
    echo "== GPU healthy; resuming from latest checkpoint (attempt $((attempt + 1))/$MAX_RETRIES)"
  done
fi

# --- 3. Evaluate (raw and with --itn)
if run 3; then
  echo "== [3/4] Evaluating $BEST"
  python train/51_evaluate.py "$BEST" --config "$CFG"
  echo "== [3/4] Evaluating $BEST with --itn"
  python train/51_evaluate.py "$BEST" --config "$CFG" --itn
fi

# --- 4. Export to .ort + CPU load test
if run 4; then
  echo "== [4/4] Exporting v2_cooldown_small/best to .ort"
  bash export/60_export.sh "$BEST" small
fi
