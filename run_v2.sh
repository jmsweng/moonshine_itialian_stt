#!/usr/bin/env bash
# v2 pipeline: pseudo-label 1,000 h of real spontaneous Italian from espnet/yodas2
# with Whisper Large v3 Turbo, then warm-start fine-tune v2_small -> eval -> export .ort.
#
# Usage:
#   bash run_v2.sh                     # run all steps (1..5)
#   TARGET_HOURS=500 bash run_v2.sh    # pseudo-label 500 h instead of 1,000 h
#   bash run_v2.sh 1                   # run a single step (1=pseudo-label, 2=dataset, 3=train, 4=eval, 5=export)
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; cd "$HERE"
source config.env
[[ -x "$VENV/bin/python" ]] && source "$VENV/bin/activate"
unset HIP_VISIBLE_DEVICES

CFG=configs/v2_small.yaml
INIT="${INIT_CKPT:-$DATA_ROOT/runs/cooldown_small/best}"
TARGET_HOURS="${TARGET_HOURS:-1000}"
STEP="${1:-all}"
run() { [[ "$STEP" == all || "$STEP" == "$1" ]]; }

echo "== Disk space on DATA_ROOT ($DATA_ROOT):"
df -h "$DATA_ROOT"

# --- 1. Pseudo-label YODAS2 Italian with Whisper Large v3 Turbo (resumable, streams & deletes raw tars)
if run 1; then
  echo "== [1/5] Pseudo-labeling ${TARGET_HOURS} h from espnet/yodas2 (Whisper Large v3 Turbo)"
  python data/15_pseudo_label.py --target-hours "$TARGET_HOURS"
fi

# --- 2. Build v2_small dataset manifests
if run 2; then
  echo "== [2/5] Building v2_small dataset"
  python data/40_build_dataset.py "$CFG"
fi

# --- 3. Train v2_small (warm-start from cooldown_small/best; auto-resume on transient ROCm aborts)
if run 3; then
  echo "== [3/5] Training v2_small (init from $INIT)"
  MAX_RETRIES="${MAX_RETRIES:-25}"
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

# --- 4. Evaluate v2_small/best
if run 4; then
  BEST="$DATA_ROOT/runs/v2_small/best"
  echo "== [4/5] Evaluating $BEST"
  python train/51_evaluate.py "$BEST" --config "$CFG"
  python train/51_evaluate.py "$BEST" --config "$CFG" --itn
fi

# --- 5. Export to .ort + CPU load test
if run 5; then
  echo "== [5/5] Exporting v2_small/best to .ort"
  bash export/60_export.sh "$DATA_ROOT/runs/v2_small/best" small
fi
