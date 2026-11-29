#!/usr/bin/env bash
# Export a trained checkpoint to the moonshine-voice runtime format and test-load it.
#
#   bash export/60_export.sh $DATA_ROOT/runs/pilot_tiny/best tiny
#   bash export/60_export.sh $DATA_ROOT/runs/full_small/best small
#
# Steps:
#  1. get the published tokenizer.bin + a reference streaming model folder (English, matching
#     our moonshine-streaming-tiny/small base's 32,000-token vocab) from the moonshine-voice cache
#  2. moonshine_voice.lora --export --graphs all  -> float ONNX graphs (frontend, encoder,
#     adapter, cross_kv, decoder_kv) + streaming_config.json + tokenizer.bin
#  3. quantize-streaming-model.sh -> .ort files
#  4. compare the file list against the reference model, then load with Transcriber and
#     transcribe FLEURS test clips on CPU (export/61_test_export.py)
# Output: $DATA_ROOT/export/<run>-<size>/{float,ort}/ ; copy ort/ to the Pi as
#   backend/models/<size>-streaming-it
set -euo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"
source "$HERE/config.env"
source "$VENV/bin/activate"
CKPT="$(realpath "$1")"; SIZE="${2:-tiny}"
RUN="$(basename "$(dirname "$CKPT")")-$(basename "$CKPT")"
OUT="$DATA_ROOT/export/$RUN-$SIZE"; mkdir -p "$OUT"

echo "== 1. reference model + tokenizer.bin"
REF=$(python - "$SIZE" <<'EOF'
import sys, os
size = sys.argv[1]
import moonshine_voice as mv
arch_name = {"tiny": "TINY_STREAMING", "small": "SMALL_STREAMING"}[size]
try:
    from moonshine_voice import ModelArch
except ImportError:
    from moonshine_voice.moonshine_api import ModelArch
arch = getattr(ModelArch, arch_name)
get = getattr(mv, "get_model_for_language", None)
path = None
for kw in ({"model_arch": arch}, {"arch": arch}, {}):
    try:
        res = get("en", **kw)
        path = res[0] if isinstance(res, (tuple, list)) else res
        break
    except TypeError:
        continue
print(path)
EOF
)
echo "   reference model: $REF"
TOK="$REF/tokenizer.bin"
[[ -f "$TOK" ]] || TOK=$(find "$(dirname "$REF")" -name tokenizer.bin | head -1)
[[ -f "$TOK" ]] || { echo "!! tokenizer.bin not found; run: python -m moonshine_voice.download --stt --language en"; exit 1; }
echo "   tokenizer: $TOK"

echo "== 2. export float ONNX graphs"
python -m moonshine_voice.lora --export --model "$CKPT" --output-dir "$OUT/float" \
       --tokenizer-bin "$TOK" --graphs all
ls -la "$OUT/float"

echo "== 3. quantize to .ort"
Q="$REPOS_DIR/moonshine/scripts/quantize-streaming-model.sh"
[[ -f "$Q" ]] || Q=$(find "$REPOS_DIR/moonshine" -name quantize-streaming-model.sh | head -1)
[[ -f "$Q" ]] || { echo "!! quantize-streaming-model.sh not found in $REPOS_DIR/moonshine"; exit 1; }
MARK=$(mktemp)
( cd "$(dirname "$Q")/.." && bash "$Q" "$OUT/float" ) 2>&1 | tee "$OUT/quantize.log"
# The script's output location isn't documented: look in our export dir, then the repo.
ORT=$(find "$OUT" "$(dirname "$Q")/.." -name '*.ort' -newer "$MARK" -type f 2>/dev/null | head -1)
ORT_DIR=""; [[ -n "$ORT" ]] && ORT_DIR=$(dirname "$ORT")
echo "   .ort files written to: ${ORT_DIR:-<none found>}"
if [[ -z "$ORT_DIR" ]]; then
  echo "!! no .ort files under $OUT. Check $OUT/quantize.log for where the script wrote them,"
  echo "   then run: python export/61_test_export.py <ort_dir> $SIZE"
  exit 1
fi
mkdir -p "$OUT/ort"
[[ "$ORT_DIR" != "$OUT/ort" ]] && cp -a "$ORT_DIR"/. "$OUT/ort/"
cp -n "$OUT/float/streaming_config.json" "$OUT/float/tokenizer.bin" "$OUT/ort/" 2>/dev/null || true

echo "== 4. compare with reference ($REF)"
diff <(cd "$REF" && ls | sort) <(cd "$OUT/ort" && ls | sort) && echo "   file list matches the reference" \
  || echo "   ^ differences ('<' only in reference, '>' only in ours). Missing graphs will fail to load."

python "$HERE/export/61_test_export.py" "$OUT/ort" "$SIZE"
echo "== done: $OUT/ort  -> copy to the Pi as backend/models/${SIZE}-streaming-it"
