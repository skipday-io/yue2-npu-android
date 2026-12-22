#!/usr/bin/env python3
"""Numerical parity test: C++ GGML/llama.cpp engine (F16 GGUFs) vs ComfyUI PyTorch BF16 reference.
Tests all 4 critical boundaries:
  1. AR prompt logits
  2. AR conditioning prefix KV cache (layer 0 K & V)
  3. NAR single-step velocity prediction at sigma=0.5 (multiplier=1.0)
  4. Oobleck VAE decoded waveform
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from tokenizers import Tokenizer

COMFY_ROOT = Path("/home/home/projects/ComfyUI")
sys.path.insert(0, str(COMFY_ROOT))

import comfy.ops  # noqa: E402
import comfy.text_encoders.yue2 as cyue  # noqa: E402
import comfy.ldm.yue2.model as cnar  # noqa: E402
from comfy.ldm.audio.autoencoder import AudioOobleckVAE  # noqa: E402

CKPT = COMFY_ROOT / "models/checkpoints/yue2_3b_bf16.safetensors"
TOK_JSON = Path("/home/home/projects/yue_android/models/tokenizer.json")
F16_DIR = Path("/home/home/projects/yue_android/models/f16")
YUE2_CLI = Path("/home/home/projects/yue_android/engine/build-host/yue2-cli")
DUMP_DIR = Path("/home/home/projects/yue_android/models/parity_tmp")

STYLE = "upbeat indie pop, warm acoustic guitar, soft drums, 115 bpm"
LYRICS = "[Verse 1]\nMorning sun across the floor\nCoffee waiting by the door"
TEST_CODES = [100, 250, 500, 1234, 4321, 999, 2048, 3072, 1500, 800,
              600, 700, 850, 950, 1100, 1200, 1300, 1400, 1550, 1650,
              1750, 1850, 1950, 2050, 2150]  # 25 frames = 1.0s


def cos_sim(a: np.ndarray, b: np.ndarray) -> float:
    af = a.astype(np.float64).ravel()
    bf = b.astype(np.float64).ravel()
    na = np.linalg.norm(af)
    nb = np.linalg.norm(bf)
    if na == 0 or nb == 0:
        return 0.0
    return float(np.dot(af, bf) / (na * nb))


def snr_db(ref: np.ndarray, got: np.ndarray) -> float:
    rf = ref.astype(np.float64).ravel()
    df = rf - got.astype(np.float64).ravel()
    p_sig = np.mean(rf * rf)
    p_err = max(np.mean(df * df), 1e-20)
    return float(10.0 * np.log10(p_sig / p_err))


def main() -> None:
    DUMP_DIR.mkdir(parents=True, exist_ok=True)
    hf_tok = Tokenizer.from_file(str(TOK_JSON))
    instr = cyue.INSTRUCTIONS["off"]
    prompt = f"{instr}\n[Tags]\n{STYLE}\n[Lyrics]\n{LYRICS}\n"
    prefix_music = [cyue.EOD] + hf_tok.encode(prompt).ids + [cyue.ABC_START, cyue.ABC_END, cyue.MUSIC_START]
    semantic = [cyue.CODEC_OFFSET + c for c in TEST_CODES]
    full_ids = prefix_music + semantic + [cyue.MUSIC_END]
    print(f"Prompt prefix len={len(prefix_music)}, frames={len(TEST_CODES)}, full ar_len={len(full_ids)}")

    # Prepare NAR test input noise x ~ N(0, I) shaped [64, 25]
    torch.manual_seed(123)
    nar_x = torch.randn(1, 64, len(TEST_CODES), dtype=torch.float32)
    nar_x.numpy().tofile(DUMP_DIR / "nar_x_input.f32")

    # 1. Run PyTorch BF16 Reference on CPU/CUDA (use CUDA for speed, bf16)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    print(f"Running PyTorch reference on {device} ({dtype})...")

    # --- AR reference ---
    ar_sd = {}
    with safe_open(str(CKPT), framework="pt", device="cpu") as sf:
        for k in sf.keys():
            if k.startswith("text_encoders.model."):
                ar_sd[k[len("text_encoders."):]] = sf.get_tensor(k)

    ar = cyue.YuE2TEModel(device="cpu", dtype=dtype)
    ar.load_sd(ar_sd)
    ar.eval().to(device)
    ar.execution_device = device
    del ar_sd

    with torch.no_grad():
        # Logits on prefix_music
        logits_ref, _, _ = ar._prefill([prefix_music], len(prefix_music), dtype)
        logits_ref_np = logits_ref[0].float().cpu().numpy()

        # Conditioning KV cache on full_ids
        cond_ref, chunks_ref = ar._acoustic_conditioning(prefix_music, semantic, dtype)
        # Extract layer 0 K, V: shape [1, ar_len, 28, 2, 8, 128]
        cond_6d = cond_ref.view(1, len(full_ids), 28, 2, 8, 128)
        # Permute to match GGML [n_kv_heads=8, ar_len, head_dim=128] (numpy C order)
        k0_ref_np = cond_6d[0, :, 0, 0, :, :].permute(1, 0, 2).float().cpu().numpy()
        v0_ref_np = cond_6d[0, :, 0, 1, :, :].permute(1, 0, 2).float().cpu().numpy()

    del ar
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # --- NAR reference ---
    nar_sd = {}
    with safe_open(str(CKPT), framework="pt", device="cpu") as sf:
        for k in sf.keys():
            if k.startswith("model.diffusion_model."):
                nar_sd[k[len("model.diffusion_model."):]] = sf.get_tensor(k)

    nar = cnar.YuE2(dtype=dtype, device="cpu", operations=comfy.ops.disable_weight_init)
    nar.load_state_dict(nar_sd, strict=True)
    nar.eval().to(device)
    del nar_sd

    with torch.no_grad():
        t_tensor = torch.tensor([0.5], device=device, dtype=dtype)
        v_ref = nar(nar_x.to(device=device, dtype=dtype), t_tensor, cond_ref.to(device=device, dtype=dtype), chunks_ref)
        v_ref_np = v_ref[0].float().cpu().numpy()  # [64, 25]

    del nar, cond_ref
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # --- VAE reference ---
    vae = AudioOobleckVAE(
        channels=64, c_mults=[1, 2, 4, 8, 16, 32], strides=[2, 2, 4, 4, 5, 6], sample_latent=False
    )
    dec_sd = {}
    with safe_open(str(CKPT), framework="pt", device="cpu") as sf:
        for k in sf.keys():
            if k.startswith("vae.decoder."):
                dec_sd[k[len("vae.decoder."):]] = sf.get_tensor(k)
    vae.decoder.load_state_dict(dec_sd, strict=True)
    vae.decoder.eval()
    with torch.no_grad():
        wav_ref_np = vae.decoder(nar_x).float().cpu().numpy()  # [1, 2, 48000]
    del vae, dec_sd

    # 2. Run C++ yue2-cli with dump-dir & fixed codes (1 step so it's fast)
    codes_csv = ",".join(str(c) for c in TEST_CODES)
    cmd = [
        str(YUE2_CLI),
        "--ar", str(F16_DIR / "yue2-ar-f16.gguf"),
        "--nar", str(F16_DIR / "yue2-nar-f16.gguf"),
        "--vae", str(F16_DIR / "yue2-vae-f16.gguf"),
        "--style", STYLE,
        "--lyrics", LYRICS,
        "--cot", "off",
        "--codes", codes_csv,
        "--steps", "1",
        "--sampler", "euler",
        "--device", "cpu",
        "--skip-vae",
        "--dump-dir", str(DUMP_DIR),
    ]
    print("Running C++ yue2-cli (CPU, AR+NAR parity)...")
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        print("STDOUT:", res.stdout)
        print("STDERR:", res.stderr)
        raise SystemExit("yue2-cli failed!")

    # Run VAE-only raw output
    vae_out_path = DUMP_DIR / "vae_out.f32"
    cmd_vae = [
        str(YUE2_CLI),
        "--vae", str(F16_DIR / "yue2-vae-f16.gguf"),
        "--vae-only", str(DUMP_DIR / "nar_x_input.f32"),
        "--vae-frames", str(len(TEST_CODES)),
        "--device", "cpu",
        "--vae-raw-out",
        "--out", str(vae_out_path),
    ]
    print("Running C++ yue2-cli (CPU, VAE parity)...")
    res_vae = subprocess.run(cmd_vae, capture_output=True, text=True)
    if res_vae.returncode != 0:
        print("VAE STDOUT:", res_vae.stdout)
        print("VAE STDERR:", res_vae.stderr)
        raise SystemExit("yue2-cli --vae-only failed!")

    # 3. Compare all 4 boundaries
    ar_logits_got = np.fromfile(DUMP_DIR / "ar_logits.f32", dtype=np.float32)
    k0_got = np.fromfile(DUMP_DIR / "cond_k0.f32", dtype=np.float32).reshape(k0_ref_np.shape)
    v0_got = np.fromfile(DUMP_DIR / "cond_v0.f32", dtype=np.float32).reshape(v0_ref_np.shape)
    nar_v_got = np.fromfile(DUMP_DIR / "nar_v_out.f32", dtype=np.float32).reshape(v_ref_np.shape)
    vae_got = np.fromfile(vae_out_path, dtype=np.float32).reshape(wav_ref_np.shape)

    print("\n================ PARITY RESULTS (C++ F16 vs PyTorch BF16) ================")
    checks = [
        ("AR logits (codec slice)", logits_ref_np[cyue.CODEC_OFFSET:cyue.CODEC_OFFSET + cyue.CODEC_SIZE], ar_logits_got[cyue.CODEC_OFFSET:cyue.CODEC_OFFSET + cyue.CODEC_SIZE], 0.995),
        ("AR logits (full vocab)",  logits_ref_np, ar_logits_got, 0.995),
        ("AR cond KV L0 Key",       k0_ref_np, k0_got, 0.995),
        ("AR cond KV L0 Value",     v0_ref_np, v0_got, 0.995),
        ("NAR velocity (t=0.5)",    v_ref_np, nar_v_got, 0.995),
        ("VAE decoded audio",       wav_ref_np, vae_got, 0.999),
    ]
    all_pass = True
    for name, ref, got, min_cos in checks:
        c = cos_sim(ref, got)
        s = snr_db(ref, got)
        mad = float(np.max(np.abs(ref - got)))
        ok = c >= min_cos and np.isfinite(c)
        all_pass = all_pass and ok
        print(f"  [{'PASS' if ok else 'FAIL'}] {name:26s} cos={c:.6f}  SNR={s:6.2f} dB  max_abs={mad:.5f}")
    print("==========================================================================")
    if not all_pass:
        raise SystemExit("Parity test FAILED!")
    print("ALL 4 PARITY GATES PASSED!")


if __name__ == "__main__":
    main()
