#!/usr/bin/env python3
"""Record the real-speech kiosk eval set (and kiosk room noise) through the kiosk mic.

Run this on the Pi (or any machine with the kiosk's microphone attached):
  pip install sounddevice soundfile numpy
  python record_kiosk.py --speaker anna            # push-to-talk through kiosk_phrases_it.txt
  python record_kiosk.py --noise --minutes 15      # room noise for augmentation, nobody talking
  python record_kiosk.py --list-devices

Each speaker's clips go to ./kiosk_eval/<speaker>/NNN.wav plus ./kiosk_eval/manifest.jsonl
(relative paths). Copy the kiosk_eval folder to the training box and run:
  python tools/record_kiosk.py --import /path/to/kiosk_eval
which converts to FLAC under $DATA_ROOT/audio/kiosk and writes manifests/kiosk_test.jsonl.
Noise recordings go to ./kiosk_noise/; copy them into $DATA_ROOT/noise/kiosk/ and re-run
data/12_download_noise.sh to refresh the noise lists.

Aim for 5+ different people, mixed ages/genders, native and non-native, normal kiosk distance.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

SR = 16000
HERE = os.path.dirname(os.path.abspath(__file__))


def phrases(path):
    return [l.strip() for l in open(path, encoding="utf-8") if l.strip() and not l.startswith("#")]


def record_until_enter(device):
    import sounddevice as sd
    frames = []

    def cb(indata, n, t, status):
        frames.append(indata.copy())
    with sd.InputStream(samplerate=SR, channels=1, dtype="float32", device=device, callback=cb):
        input()
    return np.concatenate(frames)[:, 0] if frames else np.zeros(0, np.float32)


def do_record(args):
    import soundfile as sf
    items = phrases(args.phrases)
    out = os.path.join(args.out, args.speaker)
    os.makedirs(out, exist_ok=True)
    man = os.path.join(args.out, "manifest.jsonl")
    done = set()
    if os.path.exists(man):
        done = {json.loads(l)["id"] for l in open(man, encoding="utf-8")}
    print(f"{len(items)} phrases. Enter = start, Enter = stop; 'r' + Enter = redo last; 'q' + Enter = quit.\n")
    i = 0
    with open(man, "a", encoding="utf-8") as m:
        while i < len(items):
            cid = f"kiosk:{args.speaker}:{i:03d}"
            if cid in done and not args.redo:
                i += 1
                continue
            print(f"[{i+1}/{len(items)}]  {items[i]}")
            cmd = input("   Enter to start > ").strip().lower()
            if cmd == "q":
                break
            print("   recording... Enter to stop")
            x = record_until_enter(args.device)
            d = len(x) / SR
            peak = float(np.max(np.abs(x))) if len(x) else 0
            print(f"   {d:.1f} s, peak {peak:.2f}{'  (TOO QUIET?)' if peak < 0.05 else ''}{'  (CLIPPED)' if peak > 0.99 else ''}")
            nxt = input("   Enter = keep, r = redo > ").strip().lower()
            if nxt == "r":
                continue
            rel = os.path.join(args.speaker, f"{i:03d}.wav")
            sf.write(os.path.join(args.out, rel), x, SR)
            m.write(json.dumps({"id": cid, "audio": rel, "text": items[i], "speaker": f"kiosk:{args.speaker}",
                                "duration": round(d, 3), "recorded": time.strftime("%Y-%m-%d %H:%M")},
                               ensure_ascii=False) + "\n")
            m.flush()
            i += 1


def do_noise(args):
    import sounddevice as sd
    import soundfile as sf
    os.makedirs(args.noise_out, exist_ok=True)
    n = int(args.minutes * 60 * SR)
    print(f"Recording {args.minutes} min of room noise. Keep the room as it normally is, nobody speaking into the mic.")
    x = sd.rec(n, samplerate=SR, channels=1, dtype="float32", device=args.device)
    sd.wait()
    p = os.path.join(args.noise_out, time.strftime("kiosk_noise_%Y%m%d_%H%M.wav"))
    sf.write(p, x[:, 0], SR)
    print("wrote", p)


def do_import(args):
    sys.path.insert(0, os.path.dirname(HERE))
    from itstt import DIRS, ensure_dirs
    from itstt import manifest as mf
    from itstt.audio import load_audio, write_flac
    from itstt.textnorm import normalize_label
    ensure_dirs()
    src = args.import_dir
    recs = []
    for l in open(os.path.join(src, "manifest.jsonl"), encoding="utf-8"):
        r = json.loads(l)
        x = load_audio(os.path.join(src, r["audio"]))
        dst = os.path.join(DIRS["audio"], "kiosk", r["id"].replace(":", "_") + ".flac")
        d = write_flac(dst, x)
        recs.append({"id": r["id"], "audio": dst, "text": normalize_label(r["text"]), "duration": round(d, 3),
                     "source": "kiosk", "kind": "real", "split": "test", "speaker": r["speaker"],
                     "text_style": "cased"})
    out = os.path.join(DIRS["manifests"], "kiosk_test.jsonl")
    mf.write_all(out, recs)
    print(f"wrote {out}: {len(recs)} clips, {mf.hours(recs)*60:.1f} min, "
          f"{len({r['speaker'] for r in recs})} speakers")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--speaker")
    ap.add_argument("--phrases", default=os.path.join(HERE, "kiosk_phrases_it.txt"))
    ap.add_argument("--out", default="kiosk_eval")
    ap.add_argument("--device", default=None, help="sounddevice input device index or name")
    ap.add_argument("--redo", action="store_true")
    ap.add_argument("--noise", action="store_true")
    ap.add_argument("--minutes", type=float, default=15)
    ap.add_argument("--noise-out", default="kiosk_noise")
    ap.add_argument("--import", dest="import_dir")
    ap.add_argument("--list-devices", action="store_true")
    args = ap.parse_args()
    if args.device is not None and args.device.isdigit():
        args.device = int(args.device)
    if args.list_devices:
        import sounddevice as sd
        print(sd.query_devices())
    elif args.import_dir:
        do_import(args)
    elif args.noise:
        do_noise(args)
    elif args.speaker:
        do_record(args)
    else:
        ap.error("give --speaker NAME, --noise, --import DIR or --list-devices")


if __name__ == "__main__":
    main()
