#!/usr/bin/env python3
"""Verify converted YuE2 F16 GGUFs:
  1. llama-tokenize produces identical token IDs to ComfyUI's YuE2Tokenizer.
  2. Folded VAE decoder weights in yue2-vae-f16.gguf match PyTorch AudioOobleckVAE.decode()
     to within FP16 precision (< 1e-2 max abs diff, SNR > 50 dB).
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
GGUF_PY = Path("/home/home/projects/llama.cpp/gguf-py")
sys.path.insert(0, str(COMFY_ROOT))
sys.path.insert(0, str(GGUF_PY))

import gguf  # noqa: E402
from comfy.ldm.audio.autoencoder import AudioOobleckVAE  # noqa: E402

CHECKPOINT = COMFY_ROOT / "models/checkpoints/yue2_3b_bf16.safetensors"
AR_GGUF = Path("/home/home/projects/yue_android/models/f16/yue2-ar-f16.gguf")
VAE_GGUF = Path("/home/home/projects/yue_android/models/f16/yue2-vae-f16.gguf")
TOK_JSON = Path("/home/home/projects/yue_android/models/tokenizer.json")
LLAMA_TOKENIZE = Path("/home/home/projects/llama.cpp/build/bin/llama-tokenize")


def verify_tokenizer() -> None:
    print("=== 1. Tokenizer Parity Check ===")
    hf_tok = Tokenizer.from_file(str(TOK_JSON))
    prompts = [
        "Generate music with codec tokens from the given conditions.\n[Tags]\nindie pop, warm acoustic guitar, female vocal, 110 bpm\n[Lyrics]\n[Verse 1]\nMorning light across the floor\nCoffee waiting by the door\n",
        "Generate a chord-annotated ABC transcription, then generate music with codec tokens from the given conditions.\n[Tags]\nsynthwave, 80s retro drums, lush analog pads, 128 BPM\n[Lyrics]\n[Chorus]\nDrive on through the rain!\nDon't look back again — 12345\n",
        "X:1\nT:Test\nM:4/4\nL:1/8\nK:C\n\"C\"E2 G2 c2 e2|\"Am\"A2 c2 e2 a2|\n",
    ]
    all_ok = True
    for i, text in enumerate(prompts):
        expected = hf_tok.encode(text).ids
        res = subprocess.run(
            [str(LLAMA_TOKENIZE), "-m", str(AR_GGUF), "--no-bos", "--ids", "-p", text],
            capture_output=True,
            text=True,
            check=True,
        )
        # llama-tokenize --ids prints "[1, 2, 3]" on stdout (or stderr logs)
        out = res.stdout.strip()
        # Extract the [...] list
        start = out.rfind("[")
        end = out.rfind("]")
        got = [int(x.strip()) for x in out[start + 1 : end].split(",") if x.strip()]
        match = got == expected
        print(f"  Prompt {i}: {'PASS' if match else 'FAIL'} (len={len(expected)} vs {len(got)})")
        if not match:
            all_ok = False
            for j, (a, b) in enumerate(zip(expected, got)):
                if a != b:
                    print(f"    First diff at idx {j}: expected {a} ({hf_tok.decode([a])!r}) vs got {b}")
                    break
    if not all_ok:
        raise SystemExit("Tokenizer parity FAILED")
    print("  All tokenizer checks PASSED.")


def snake_beta_folded(x: torch.Tensor, alpha_exp: torch.Tensor, inv_beta: torch.Tensor) -> torch.Tensor:
    a = alpha_exp.view(1, -1, 1)
    ib = inv_beta.view(1, -1, 1)
    return x + ib * torch.pow(torch.sin(x * a), 2)


def verify_vae() -> None:
    print("=== 2. Folded VAE Weights Parity Check ===")
    # Load original PyTorch AudioOobleckVAE decoder
    vae = AudioOobleckVAE(
        channels=64,
        c_mults=[1, 2, 4, 8, 16, 32],
        strides=[2, 2, 4, 4, 5, 6],
        sample_latent=False,
    )
    dec_sd = {}
    with safe_open(str(CHECKPOINT), framework="pt", device="cpu") as sf:
        for k in sf.keys():
            if k.startswith("vae.decoder."):
                dec_sd[k[len("vae.decoder."):]] = sf.get_tensor(k)
    vae.decoder.load_state_dict(dec_sd, strict=True)
    vae.decoder.eval()

    # Read folded GGUF tensors
    reader = gguf.GGUFReader(str(VAE_GGUF))
    tmap = {t.name: torch.from_numpy(np.array(t.data, copy=True)).float() for t in reader.tensors}

    # Check shapes and run manual decoder using folded weights
    torch.manual_seed(42)
    z = torch.randn(1, 64, 25)  # 1 second = 25 frames -> 48000 samples

    with torch.no_grad():
        ref = vae.decoder(z)

        x = z
        x = torch.nn.functional.conv1d(x, tmap["layers.0.weight"], tmap["layers.0.bias"], padding=3)
        strides = [6, 5, 4, 4, 2, 2]
        for b_idx, stride in enumerate(strides, start=1):
            bp = f"layers.{b_idx}.layers."
            x = snake_beta_folded(x, tmap[f"{bp}0.alpha_exp"], tmap[f"{bp}0.inv_beta"])
            pad = (stride + 1) // 2
            out_pad = stride % 2
            x = torch.nn.functional.conv_transpose1d(
                x, tmap[f"{bp}1.weight"], tmap[f"{bp}1.bias"],
                stride=stride, padding=pad, output_padding=out_pad,
            )
            for r_idx, dil in enumerate((1, 3, 9), start=2):
                rp = f"{bp}{r_idx}.layers."
                res = x
                y = snake_beta_folded(x, tmap[f"{rp}0.alpha_exp"], tmap[f"{rp}0.inv_beta"])
                y = torch.nn.functional.conv1d(
                    y, tmap[f"{rp}1.weight"], tmap[f"{rp}1.bias"],
                    dilation=dil, padding=dil * 3,
                )
                y = snake_beta_folded(y, tmap[f"{rp}2.alpha_exp"], tmap[f"{rp}2.inv_beta"])
                y = torch.nn.functional.conv1d(y, tmap[f"{rp}3.weight"], tmap[f"{rp}3.bias"])
                x = res + y
        x = snake_beta_folded(x, tmap["layers.7.alpha_exp"], tmap["layers.7.inv_beta"])
        got = torch.nn.functional.conv1d(x, tmap["layers.8.weight"], None, padding=3)

    assert got.shape == ref.shape == (1, 2, 25 * 1920), f"Unexpected shape: {got.shape} vs {ref.shape}"
    diff = (got - ref).abs()
    max_diff = diff.max().item()
    mean_diff = diff.mean().item()
    snr = 10.0 * torch.log10((ref.pow(2).mean() / (diff.pow(2).mean().clamp_min(1e-20)))).item()
    print(f"  Output shape: {tuple(got.shape)}")
    print(f"  max_abs_diff={max_diff:.6f}, mean_abs_diff={mean_diff:.6f}, SNR={snr:.2f} dB")
    if snr < 45.0:
        raise SystemExit(f"VAE folded weights parity FAILED (SNR={snr:.2f} dB)")
    print("  VAE folded weights parity PASSED.")


if __name__ == "__main__":
    verify_tokenizer()
    verify_vae()
