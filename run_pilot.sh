#!/usr/bin/env bash
# Pilot pipeline, step by step. Run the whole thing, or one step:  bash run_pilot.sh 3
# Steps are re-runnable; each skips work already done.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; cd "$HERE"
source config.env
[[ -x "$VENV/bin/python" ]] && source "$VENV/bin/activate"
CFG=configs/pilot_tiny.yaml
STEP="${1:-all}"
run() { [[ "$STEP" == all || "$STEP" == "$1" ]]; }

if run 0; then bash setup/00_install.sh; source "$VENV/bin/activate"; fi
if run 1; then python setup/01_check_env.py; fi

# --- real speech
if run 2; then
  python data/10_download_real.py --sources fleurs voxpopuli mls --max-hours 25
  if ls "$DATA_ROOT"/raw/cv/*.tar.gz >/dev/null 2>&1; then
    python data/11_import_common_voice.py --archive "$(ls "$DATA_ROOT"/raw/cv/*.tar.gz | tail -1)"
  else
    echo "!! Common Voice not found in $DATA_ROOT/raw/cv/ — download it from Mozilla Data Collective (see README)."
  fi
  python data/13_restore_punct.py
fi
if run 3; then bash data/12_download_noise.sh; fi

# --- text + synthetic speech
if run 4; then
  python text/21_fetch_text.py
  if [[ -n "${LLM_BASE_URL:-}" ]]; then python text/20_generate_sentences.py --per-scenario 1500
  else echo "!! LLM_BASE_URL not set: skipping in-domain sentence generation (see README)"; fi
  python text/22_prepare_text.py
fi
if run 5; then python synth/30_synthesize.py --engines piper kokoro --hours 22 --weights 0.4 0.6; fi

# --- dataset, smoke test, train, evaluate, export
if run 6; then python data/40_build_dataset.py "$CFG"; fi
if run 7; then python train/50_train.py "$CFG" --dry-run; fi
if run 8; then python train/50_train.py "$CFG"; fi
if run 9; then python train/51_evaluate.py "$DATA_ROOT/runs/pilot_tiny/best" --config "$CFG"; fi
if run 10; then bash export/60_export.sh "$DATA_ROOT/runs/pilot_tiny/best" tiny; fi
