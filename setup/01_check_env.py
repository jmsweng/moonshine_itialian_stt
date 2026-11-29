#!/usr/bin/env python3
"""Check that the training box can actually train Moonshine Streaming under ROCm.

What it does (about 2-5 minutes, downloads ~150 MB):
  1. GPU visible to torch (ROCm/HIP), bf16 matmul works.
  2. Loads moonshine-ai/moonshine-streaming-tiny with each attention backend
     (sdpa, eager, flash_attention_2) and runs forward + backward + generate.
  3. Inspects the tokenizer: special tokens, whether it adds BOS/EOS itself,
     and that Italian text round-trips (accents, apostrophes).
  4. Measures peak VRAM for a batch of 15 s clips so you can size batches.
  5. Checks the `moonshine-voice finetune` CLI and its export module, and saves --help.

Writes a report to $DATA_ROOT/env_report.json. Paste it back to Claude if anything fails.
"""
import json
import os
import subprocess
import sys
import time
import traceback

REPORT = {}


def section(name):
    print(f"\n=== {name} ===")


def main():
    data_root = os.environ.get("DATA_ROOT", os.path.expanduser("~/italian-stt-data"))
    os.makedirs(data_root, exist_ok=True)
    model_id = os.environ.get("BASE_TINY", "moonshine-ai/moonshine-streaming-tiny")

    section("torch / GPU")
    import torch
    REPORT["torch"] = torch.__version__
    REPORT["hip"] = torch.version.hip
    REPORT["gpu_available"] = torch.cuda.is_available()
    print("torch", torch.__version__, "| HIP", torch.version.hip, "| GPU", torch.cuda.is_available())
    if not torch.cuda.is_available():
        print("!! No GPU visible. Check ROCm (rocminfo), group membership (render, video), "
              "and HIP_VISIBLE_DEVICES / HSA_OVERRIDE_GFX_VERSION in config.env.")
    else:
        for i in range(torch.cuda.device_count()):
            p = torch.cuda.get_device_properties(i)
            print(f"  device {i}: {p.name}  {p.total_memory/2**30:.1f} GB")
        REPORT["device"] = torch.cuda.get_device_name(0)
        a = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16)
        torch.cuda.synchronize(); t = time.time()
        for _ in range(20):
            a @ a
        torch.cuda.synchronize()
        tflops = 20 * 2 * 4096**3 / (time.time() - t) / 1e12
        REPORT["bf16_matmul_tflops"] = round(tflops, 1)
        print(f"  bf16 matmul: {tflops:.1f} TFLOPS")
    device = "cuda" if torch.cuda.is_available() else "cpu"

    section("transformers / model")
    import transformers
    REPORT["transformers"] = transformers.__version__
    try:
        from transformers import AutoProcessor, MoonshineStreamingForConditionalGeneration
    except ImportError:
        print("!! This transformers has no MoonshineStreamingForConditionalGeneration.\n"
              "   pip install -U git+https://github.com/huggingface/transformers.git")
        REPORT["model_class"] = "missing"
        save(data_root)
        sys.exit(1)

    processor = AutoProcessor.from_pretrained(model_id)
    tok = processor.tokenizer

    section("tokenizer")
    sample = "Scusi, dov'è la stazione? Vorrei un caffè e un'acqua frizzante, per favore."
    enc_default = tok(sample).input_ids
    enc_plain = tok(sample, add_special_tokens=False).input_ids
    info = {
        "class": type(tok).__name__,
        "vocab_size": tok.vocab_size if hasattr(tok, "vocab_size") else len(tok),
        "bos": [tok.bos_token, tok.bos_token_id],
        "eos": [tok.eos_token, tok.eos_token_id],
        "pad": [tok.pad_token, tok.pad_token_id],
        "unk": [tok.unk_token, tok.unk_token_id],
        "adds_special_tokens_by_default": enc_default != enc_plain,
        "default_first_last": [enc_default[0], enc_default[-1]],
        "n_tokens_sample": len(enc_plain),
        "roundtrip_ok": tok.decode(enc_plain, skip_special_tokens=True).strip() == sample,
        "decoded": tok.decode(enc_plain, skip_special_tokens=True),
    }
    REPORT["tokenizer"] = info
    for k, v in info.items():
        print(f"  {k}: {v}")
    if not info["roundtrip_ok"]:
        print("!! Italian text does not round-trip exactly. Check apostrophe/accent normalization.")

    import numpy as np
    sr = 16000
    rng = np.random.default_rng(0)
    batch_audio = [rng.standard_normal(sr * s).astype(np.float32) * 0.05 for s in (3, 7, 15, 15)]
    texts = [sample] * len(batch_audio)

    REPORT["attn"] = {}
    best = None
    for attn in ("sdpa", "eager", "flash_attention_2"):
        section(f"model with attn_implementation={attn}")
        try:
            model = MoonshineStreamingForConditionalGeneration.from_pretrained(
                model_id, attn_implementation=attn).to(device)
            cfg = model.config
            if attn == "sdpa":
                REPORT["config"] = {
                    "decoder_start_token_id": cfg.decoder_start_token_id,
                    "bos_token_id": cfg.bos_token_id, "eos_token_id": cfg.eos_token_id,
                    "pad_token_id": cfg.pad_token_id,
                    "n_params_M": round(sum(p.numel() for p in model.parameters()) / 1e6, 1),
                }
                print("  config:", REPORT["config"])
            feats = processor(batch_audio, sampling_rate=sr, return_tensors="pt", padding=True)
            feats = {k: v.to(device) for k, v in feats.items()}
            labels = [tok(t, add_special_tokens=False).input_ids + [tok.eos_token_id] for t in texts]
            L = max(map(len, labels))
            lab = torch.full((len(labels), L), -100, dtype=torch.long)
            for i, l in enumerate(labels):
                lab[i, :len(l)] = torch.tensor(l)
            lab = lab.to(device)

            model.train()
            if device == "cuda":
                torch.cuda.reset_peak_memory_stats()
            t = time.time()
            with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=device == "cuda"):
                out = model(**feats, labels=lab)
            out.loss.backward()
            if device == "cuda":
                torch.cuda.synchronize()
            step_s = time.time() - t
            peak = torch.cuda.max_memory_allocated() / 2**30 if device == "cuda" else 0
            model.eval()
            with torch.no_grad():
                gen = model.generate(**feats, max_new_tokens=40)
            r = {"ok": True, "loss": round(out.loss.item(), 3), "fwd_bwd_s": round(step_s, 3),
                 "peak_GB_4x(3-15s)": round(peak, 2),
                 "generate_shape": list(gen.shape)}
            print("  ", r)
            REPORT["attn"][attn] = r
            if best is None:
                best = attn
            del model
            if device == "cuda":
                torch.cuda.empty_cache()
        except Exception as e:
            REPORT["attn"][attn] = {"ok": False, "error": f"{type(e).__name__}: {e}"[:500]}
            print("   failed:", type(e).__name__, str(e)[:300])
    REPORT["recommended_attn"] = best
    print(f"\n  -> use attn_implementation={best} in configs/*.yaml")

    if best and device == "cuda":
        section("batch sizing (tiny, bf16 autocast, 15 s clips)")
        model = MoonshineStreamingForConditionalGeneration.from_pretrained(
            model_id, attn_implementation=best).to(device)
        model.train()
        sizing = {}
        for n in (8, 32, 64):
            try:
                torch.cuda.reset_peak_memory_stats()
                aud = [rng.standard_normal(sr * 15).astype(np.float32) * 0.05] * n
                f = {k: v.to(device) for k, v in processor(aud, sampling_rate=sr, return_tensors="pt",
                                                             padding=True).items()}
                lab = torch.tensor([labels[0]] * n, device=device)
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    loss = model(**f, labels=lab).loss
                loss.backward()
                model.zero_grad(set_to_none=True)
                sizing[f"{n}x15s"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
                print(f"  {n} x 15 s = {n*15} s audio/batch: peak {sizing[f'{n}x15s']} GB")
            except torch.OutOfMemoryError:
                sizing[f"{n}x15s"] = "OOM"
                print(f"  {n} x 15 s: OOM")
                torch.cuda.empty_cache()
                break
        REPORT["batch_sizing_GB"] = sizing

    section("moonshine-voice finetune CLI")
    try:
        import moonshine_voice
        REPORT["moonshine_voice"] = getattr(moonshine_voice, "__version__", "?")
        print("  moonshine_voice", REPORT["moonshine_voice"])
    except Exception as e:
        REPORT["moonshine_voice"] = f"MISSING {e}"
        print("!! moonshine_voice not importable:", e)
    for mod in ("moonshine_voice.lora", "moonshine_voice.lora.export"):
        try:
            __import__(mod)
            print(f"  import {mod}: ok")
            REPORT[f"import:{mod}"] = True
        except Exception as e:
            print(f"  import {mod}: FAILED {e}")
            REPORT[f"import:{mod}"] = str(e)
    try:
        help_txt = subprocess.run([sys.executable, "-m", "moonshine_voice.lora", "--help"],
                                  capture_output=True, text=True, timeout=120).stdout
        path = os.path.join(data_root, "moonshine_finetune_help.txt")
        open(path, "w").write(help_txt)
        flags = sorted({w.split("=")[0].strip(",") for w in help_txt.split() if w.startswith("--")})
        REPORT["finetune_flags"] = flags
        base_flags = [f for f in flags if "model" in f or "base" in f or "arch" in f]
        print("  flags:", " ".join(flags))
        print("  model-selection flags:", base_flags or "none found (see help text)")
        print("  full help saved to", path)
    except Exception as e:
        print("  could not run finetune --help:", e)

    save(data_root)


def save(data_root):
    path = os.path.join(data_root, "env_report.json")
    with open(path, "w") as f:
        json.dump(REPORT, f, indent=2, default=str)
    print(f"\nReport written to {path}")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.exit(1)
