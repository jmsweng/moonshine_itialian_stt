#!/usr/bin/env bash
# Cross-check / fallback: run Moonshine's own trainer (`moonshine-voice finetune`) on the same
# manifests, as a full fine-tune with English replay off.
#
# The official trainer is built for domain adaptation of an English model (small corpora,
# early stopping, 50% English replay), not for teaching a new language.
# --model takes a Hugging Face id or a local save_pretrained folder (moonshine-voice 0.1.6).
# train/50_train.py is the main path; use this to compare
# on the pilot, or if 50_train.py has a problem you can't get past.
#
# Usage: bash train/52_official_finetune.sh configs/pilot_tiny.yaml [extra flags...]
set -euo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"
source "$HERE/config.env"
source "$VENV/bin/activate"
CFG="$1"; shift || true
NAME=$(python -c "import yaml,sys;print(yaml.safe_load(open('$CFG'))['name'])")
BASE=$(python -c "import yaml,sys;print(yaml.safe_load(open('$CFG'))['train']['base_model'])")
DS="$DATA_ROOT/dataset/$NAME"
OUT="$DATA_ROOT/runs/${NAME}_official"; mkdir -p "$DATA_ROOT/runs"

HELP=$(python -m moonshine_voice.lora --help 2>&1 || true)
# Find how this version selects the base checkpoint.
BASE_FLAG=""
for f in --model --base-model --model-name --hf-model --model-id; do
  if grep -qE -- "\[$f [A-Z_]+\]" <<<"$HELP"; then BASE_FLAG="$f"; break; fi
done
if [[ -z "$BASE_FLAG" ]]; then
  echo "!! Could not find a base-model flag in 'moonshine-voice finetune --help'."
  echo "   The trainer may default to English Streaming Medium. Read the help text:"
  echo "   $DATA_ROOT/moonshine_finetune_help.txt (written by setup/01_check_env.py)"
  echo "   and pass the right flag as an extra argument, e.g.  --model-arch tiny"
  echo "   Continuing WITHOUT a base-model flag in 10 s (Ctrl-C to stop)..."
  sleep 10
fi

ARGS=(--train-manifest "$DS/train.jsonl" --eval-manifest "$DS/valid.jsonl" --eval
      --adapt full --output-dir "$OUT")
grep -q -- "--no-replay" <<<"$HELP" && ARGS+=(--no-replay)
grep -q -- "--sites" <<<"$HELP" && ARGS+=(--sites both)
[[ -n "$BASE_FLAG" ]] && ARGS+=("$BASE_FLAG" "$BASE")

echo "python -m moonshine_voice.lora ${ARGS[*]} $*"
python -m moonshine_voice.lora "${ARGS[@]}" "$@" 2>&1 | tee "$OUT.log"
