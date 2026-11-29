#!/usr/bin/env bash
# Noise and room impulse responses for on-the-fly augmentation.
#   MUSAN (OpenSLR 17, ~11 GB, CC BY 4.0): noise, music, babble speech
#   RIRS_NOISES (OpenSLR 28, ~1.2 GB, Apache 2.0): simulated + real room impulse responses
# Plus your own kiosk recordings: put 10-20 min of room noise from the actual kiosk mic in
#   $DATA_ROOT/noise/kiosk/*.wav   (tools/record_kiosk.py --noise records it)
set -euo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"
source "$HERE/config.env"
N="$DATA_ROOT/noise"; mkdir -p "$N/kiosk" "$DATA_ROOT/raw/noise"
cd "$DATA_ROOT/raw/noise"

fetch() {  # resumable download, mirrors first
  local name="$1"; shift
  [[ -f "$name.ok" ]] && return
  for url in "$@"; do
    echo "-- $url"
    if command -v aria2c >/dev/null; then aria2c -c -x 8 -s 8 -o "$name" "$url" && break
    else wget -c -O "$name" "$url" && break; fi
  done
  touch "$name.ok"
}

fetch musan.tar.gz \
  https://www.openslr.org/resources/17/musan.tar.gz \
  https://us.openslr.org/resources/17/musan.tar.gz \
  https://openslr.elda.org/resources/17/musan.tar.gz
fetch rirs_noises.zip \
  https://www.openslr.org/resources/28/rirs_noises.zip \
  https://us.openslr.org/resources/28/rirs_noises.zip \
  https://openslr.elda.org/resources/28/rirs_noises.zip

[[ -d "$N/musan" ]] || tar -xzf musan.tar.gz -C "$N"
[[ -d "$N/RIRS_NOISES" ]] || unzip -q rirs_noises.zip -d "$N"

# File lists used by train/augment.py
find "$N/musan/noise" -name '*.wav' > "$N/list_noise.txt"
find "$N/musan/music" -name '*.wav' > "$N/list_music.txt"
find "$N/musan/speech" -name '*.wav' > "$N/list_babble.txt"
find "$N/RIRS_NOISES/simulated_rirs" -name '*.wav' > "$N/list_rir.txt"
find "$N/RIRS_NOISES/real_rirs_isotropic_noises" -iname '*rir*.wav' >> "$N/list_rir.txt"
find "$N/kiosk" -name '*.wav' > "$N/list_kiosk.txt" || true
wc -l "$N"/list_*.txt
echo "Kiosk noise files: $(wc -l < "$N/list_kiosk.txt")  (record some with tools/record_kiosk.py --noise)"
echo "You can delete $DATA_ROOT/raw/noise/*.tar.gz/*.zip now to free ~12 GB."
