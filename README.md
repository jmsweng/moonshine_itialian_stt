# Italian Moonshine STT: data collection + training toolkit

Scripts for the Linux/ROCm training box (Radeon AI PRO R9700, 64 GB RAM). They build an
Italian speech dataset (real + synthetic), fine-tune `moonshine-ai/moonshine-streaming-tiny`
(pilot) and then `-small` (ship), and export to the moonshine-voice `.ort` format for the Pi.

Plan source: the "Italian STT Training Handoff" doc and the Translator project roadmap.

## Quick start

```bash
# 1. clone this repo on the training box; data goes to ./store/ (git-ignored, ~140 GB peak)
#    edit DATA_ROOT in config.env only to put it on another disk
bash setup/00_install.sh              # apt deps, venv, ROCm torch, moonshine-voice[finetune]
source ~/venvs/italian-stt/bin/activate
python setup/01_check_env.py          # GPU + model + tokenizer + CLI check -> env_report.json

# 2. pilot, step by step (each step can be re-run; it resumes)
bash run_pilot.sh 2    # real speech: FLEURS, VoxPopuli, MLS (+ Common Voice if downloaded)
bash run_pilot.sh 3    # MUSAN noise + room impulse responses
bash run_pilot.sh 4    # text corpus (Tatoeba + LLM sentences if LLM_BASE_URL is set)
bash run_pilot.sh 5    # synthetic speech (Piper + Kokoro), ~22 h
bash run_pilot.sh 6    # assemble train/valid/eval (configs/pilot_tiny.yaml)
bash run_pilot.sh 7    # 20-step smoke test of training
bash run_pilot.sh 8    # pilot training run
bash run_pilot.sh 9    # score on real speech
bash run_pilot.sh 10   # export to .ort + load test with Transcriber
```

## Three things you have to do by hand

1. **Common Voice Italian.** It's no longer on Hugging Face. Sign in at
   [Mozilla Data Collective](https://datacollective.mozillafoundation.org), find
   "Common Voice Scripted Speech 25.0 - Italian" (or the newest), accept the terms, and save the
   `.tar.gz` into `$DATA_ROOT/raw/cv/`. It's the biggest and most varied real source
   (~360 h validated, ~7,300 speakers), so the pilot is weaker without it.
2. **An LLM for in-domain sentences** (`text/20_generate_sentences.py`). Any OpenAI-compatible
   endpoint works: Ollama/llama.cpp/vLLM on the box itself, or a hosted API:
   `export LLM_BASE_URL=http://localhost:11434/v1 LLM_MODEL=qwen3:32b LLM_API_KEY=none`.
   Spot-check the output: small local models write stiff Italian.
3. **Kiosk recordings** (`tools/record_kiosk.py`, run on the Pi with the kiosk mic):
   - eval set: 5+ people reading `tools/kiosk_phrases_it.txt` (101 phrases), push-to-talk;
   - 10–20 min of room noise (`--noise`) for augmentation.
   Copy `kiosk_eval/` back and run `python tools/record_kiosk.py --import kiosk_eval`; copy
   `kiosk_noise/*.wav` into `$DATA_ROOT/noise/kiosk/` and re-run `data/12_download_noise.sh`.
   This is the number that decides whether tiny is good enough or small is needed.

## What each script does

| Step | Script | Output |
|---|---|---|
| setup | `setup/00_install.sh` | venv with ROCm torch, transformers, moonshine-voice[finetune], piper, kokoro; clones moonshine (quantize script) and finetune-moonshine-asr (reference) |
| | `setup/01_check_env.py` | `env_report.json`: GPU, bf16 speed, which attention backend works (sdpa/eager/flash), tokenizer special tokens, peak VRAM for 8/32/64 × 15 s, `finetune --help` flags |
| real speech | `data/10_download_real.py` | MLS (~250 h, audiobooks), VoxPopuli (~90 h, parliament), FLEURS dev/test (eval) → 16 kHz FLAC + `manifests/<source>_<split>.jsonl` |
| | `data/11_import_common_voice.py` | CV train/dev/test; adds `validated` clips to train only when speaker *and* sentence are absent from dev/test |
| | `data/13_restore_punct.py` | MLS is lowercase without punctuation; restores `. , ? :` and sentence case (XLM-R punctuation model) |
| | `data/12_download_noise.sh` | MUSAN + RIRS_NOISES + your kiosk noise, as file lists |
| text | `text/21_fetch_text.py` | Tatoeba Italian sentences |
| | `text/20_generate_sentences.py` | in-domain sentences: 12 travel scenarios × registers × roles, numbers/prices/times/places |
| | `text/22_prepare_text.py` | `text/corpus.jsonl`: cleaned labels + spoken form for TTS; drops every sentence in an eval set or the kiosk list |
| synthetic | `synth/30_synthesize.py` | Piper (2 Italian voices) + Kokoro (~60 virtual speakers from voice blends) + optional XTTS-v2 cloning of real training speakers |
| dataset | `data/40_build_dataset.py` | `dataset/<name>/train.jsonl`, `valid.jsonl`, `eval_*.jsonl`, `stats.json`; per-source hour caps, synthetic ≤ 40 %, leak filters; `--hf` also writes a 🤗 `datasets` copy |
| train | `train/50_train.py` | full fine-tune, bf16, duration-bucketed batches, on-the-fly augmentation (`train/augment.py`), eval WER on real valid every N steps, `best/` checkpoint, resumable |
| | `train/51_evaluate.py` | WER/CER (normalized + raw cased/punctuated), per source, plus empty / too-long / repeated-n-gram rates (hallucination signals) |
| | `train/52_official_finetune.sh` | same data through `moonshine-voice finetune --adapt full --no-replay`, for comparison |
| export | `export/60_export.sh` | `moonshine_voice.lora --export --graphs all` → `quantize-streaming-model.sh` → `.ort`; compares files with the official Spanish streaming model |
| | `export/61_test_export.py` | loads the `.ort` model with `Transcriber`, WER on FLEURS test + CPU speed: should match `51_evaluate.py` |

## Decisions baked in (change them if you disagree)

- **Numbers are digits in labels** ("alle 14:30", "12,50 euro"), words in TTS input. This
  matches FLEURS references and is what the kiosk should display. For words instead:
  `text/22_prepare_text.py --numbers words` (only affects synthetic labels; real corpora keep
  their own conventions).
- **Prices are written "12,50 euro"** in synthetic labels (not "€").
- **FLEURS train is not used**; FLEURS is eval only. `--fleurs-train` to override.
- **Synthetic ≤ 40 %** of training hours; MLS is down-weighted (restored punctuation is imperfect).
- **Learning rates**: 1e-4 (tiny), 6e-5 (small), encoder at half. The official trainer's
  default for full fine-tuning is 1e-5, but that's for nudging English, not learning a
  language. If the loss spikes in the first 2,000 steps, halve it.
- **Valid set** (checkpoint selection) = FLEURS dev + 1,500 CV dev clips. **Eval** = FLEURS
  test, CV test, kiosk. Never trained on, never used to pick checkpoints.

## What has and hasn't been tested

**Run on the training box** (Pop!_OS, R9700, torch 2.11.0+rocm7.13.0, transformers 5.24.1,
moonshine-voice 0.1.6, Python 3.12): install; all data downloads and imports (FLEURS,
VoxPopuli, MLS, Common Voice 27.0, MUSAN, RIRs, Tatoeba); MLS punctuation restore; text prep;
Piper + Kokoro synthesis; the pilot dataset build (50 h, 40% synthetic); `01_check_env.py` on
GPU. Findings: the tokenizer is 32,000 tokens and adds BOS but not EOS by default (the trainer
handles this); streaming-tiny is 44.1M params; `sdpa` and `eager` give the same loss on GPU
and `sdpa` uses half the memory; flash-attention isn't installed (not needed); tiny in bf16
peaks at ~7.9 GB for 64 × 15 s of audio; the official trainer picks its base with `--model`.

ROCm prints many `a_grid_desc_..._container_{...}` lines (composable-kernel debug output) and
a MIOpen "File is unreadable ... gfx1201 ... fdb.txt" warning. Both are harmless. To hide the
first while watching training: `... 2>&1 | grep -v _container_`.

**Not yet run:** training (`run_pilot.sh 7` dry run, then 8), evaluation, the official
exporter and quantize script, and loading the export with `Transcriber`. Known unknowns:

- the exact `transcribe_without_streaming` return type in moonshine-voice 0.1.6
  (`61_test_export.py` prints the methods it finds if it fails);
- where `quantize-streaming-model.sh` writes its output (60_export.sh searches for new
  `.ort` files and tells you if it can't find them).

If something fails, send back `env_report.json` and the error.

## Disk and time (rough)

| | Disk |
|---|---|
| Common Voice archive + extracted MP3 + FLAC | ~45 GB (delete archive/MP3 after import) |
| MLS parquet + FLAC | ~22 GB |
| VoxPopuli (17 GB Parquet) + FLEURS | ~25 GB |
| MUSAN + RIRs | ~25 GB (delete archives after) |
| Synthetic 300 h FLAC | ~20 GB |
| Checkpoints | tiny ~0.5 GB, small ~1.5 GB each (×4 kept) |

Synthesis speed depends on CPU cores; Piper and Kokoro run many CPU workers in parallel,
XTTS runs one GPU process (much slower; leave it for the full run).

## Licenses to check before publishing a model

MLS CC BY 4.0 · VoxPopuli CC0 · FLEURS CC BY 4.0 · Common Voice CC0 · Tatoeba CC BY 2.0 FR ·
MUSAN CC BY 4.0 · RIRS_NOISES Apache 2.0 · Piper voices: per-voice (see each model card) ·
Kokoro Apache 2.0 · XTTS-v2 Coqui Public Model License (non-commercial) · Moonshine
streaming checkpoints: check the model card.
