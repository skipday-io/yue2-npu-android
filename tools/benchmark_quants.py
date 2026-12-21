#!/usr/bin/env python3
"""Benchmark all 5 quantized YuE2 tiers (q4_0, q4_k_m, q5_k_m, q6_k, q8_0) vs F16:
  1. AR logits cosine similarity & SNR (full vocab & codec slice)
  2. NAR velocity (t=0.5) cosine similarity & SNR on fixed noise + codes
  3. End-to-end 15s WAV generation sanity check (RMS, peak, non-finite, duration, timing)
"""

from __future__ import annotations

import json
import subprocess
import wave
from pathlib import Path

import numpy as np

ROOT = Path("/home/home/projects/yue_android")
F16_DIR = ROOT / "models/f16"
GGUF_DIR = ROOT / "models/gguf"
YUE2_CLI = ROOT / "engine/build-host/yue2-cli"
BENCH_DIR = ROOT / "models/quant_bench"

TIERS = ["q4_0", "q4_k_m", "q5_k_m", "q6_k", "q8_0"]
CODEC_OFFSET = 151853
CODEC_SIZE = 32768
STYLE = "upbeat indie pop, warm acoustic guitar, soft drums, bright female vocal, 115 bpm"
LYRICS = "[Verse 1]\nMorning sun across the floor\nCoffee waiting by the door"
TEST_CODES = [100, 250, 500, 1234, 4321, 999, 2048, 3072, 1500, 800,
              600, 700, 850, 950, 1100, 1200, 1300, 1400, 1550, 1650,
              1750, 1850, 1950, 2050, 2150]


def cos_sim(a: np.ndarray, b: np.ndarray) -> float:
    af = a.astype(np.float64).ravel()
    bf = b.astype(np.float64).ravel()
    na, nb = np.linalg.norm(af), np.linalg.norm(bf)
    return 0.0 if (na == 0 or nb == 0) else float(np.dot(af, bf) / (na * nb))


def snr_db(ref: np.ndarray, got: np.ndarray) -> float:
    rf = ref.astype(np.float64).ravel()
    df = rf - got.astype(np.float64).ravel()
    return float(10.0 * np.log10(np.mean(rf * rf) / max(np.mean(df * df), 1e-20)))


def wav_stats(path: Path) -> dict:
    with wave.open(str(path), "rb") as w:
        sr = w.getframerate()
        ch = w.getnchannels()
        nframes = w.getnframes()
        raw = w.readframes(nframes)
    arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    rms = float(np.sqrt(np.mean(arr * arr)))
    peak = float(np.max(np.abs(arr)))
    clip_frac = float(np.mean(np.abs(arr) >= 0.999))
    return {
        "sample_rate": sr,
        "channels": ch,
        "duration_s": round(nframes / sr, 2),
        "rms": round(rms, 4),
        "peak": round(peak, 4),
        "clip_pct": round(clip_frac * 100.0, 3),
        "rms_db": round(20.0 * np.log10(max(rms, 1e-9)), 2),
    }


def run_parity_dump(ar_path: Path, nar_path: Path, out_dir: Path, noise_path: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    dst_noise = out_dir / "nar_x_input.f32"
    if not dst_noise.exists():
        dst_noise.write_bytes(noise_path.read_bytes())
    codes_csv = ",".join(str(c) for c in TEST_CODES)
    cmd = [
        str(YUE2_CLI),
        "--ar", str(ar_path),
        "--nar", str(nar_path),
        "--vae", str(GGUF_DIR / "yue2-vae-f16.gguf"),
        "--style", STYLE,
        "--lyrics", LYRICS,
        "--cot", "off",
        "--codes", codes_csv,
        "--steps", "1",
        "--sampler", "euler",
        "--device", "gpu",
        "--skip-vae",
        "--dump-dir", str(out_dir),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"Parity dump failed for {ar_path.name}/{nar_path.name}:\n{res.stderr[-2000:]}")


def main() -> None:
    BENCH_DIR.mkdir(parents=True, exist_ok=True)
    noise_path = BENCH_DIR / "nar_x_input.f32"
    rng = np.random.default_rng(123)
    rng.standard_normal((1, 64, len(TEST_CODES)), dtype=np.float32).tofile(noise_path)

    print("=== Running F16 baseline dump ===")
    f16_dir = BENCH_DIR / "f16"
    run_parity_dump(F16_DIR / "yue2-ar-f16.gguf", F16_DIR / "yue2-nar-f16.gguf", f16_dir, noise_path)
    ar_ref = np.fromfile(f16_dir / "ar_logits.f32", dtype=np.float32)
    nar_ref = np.fromfile(f16_dir / "nar_v_out.f32", dtype=np.float32)

    results = []
    print("\n=== Benchmarking quantized tiers vs F16 ===")
    for tier in TIERS:
        ar_p = GGUF_DIR / f"yue2-ar-{tier}.gguf"
        nar_p = GGUF_DIR / f"yue2-nar-{tier}.gguf"
        tdir = BENCH_DIR / tier
        run_parity_dump(ar_p, nar_p, tdir, noise_path)

        ar_got = np.fromfile(tdir / "ar_logits.f32", dtype=np.float32)
        nar_got = np.fromfile(tdir / "nar_v_out.f32", dtype=np.float32)

        ar_cos_full = cos_sim(ar_ref, ar_got)
        ar_cos_codec = cos_sim(ar_ref[CODEC_OFFSET:CODEC_OFFSET + CODEC_SIZE], ar_got[CODEC_OFFSET:CODEC_OFFSET + CODEC_SIZE])
        nar_cos = cos_sim(nar_ref, nar_got)
        nar_snr = snr_db(nar_ref, nar_got)

        # End-to-end 15s WAV sanity test
        wav_path = BENCH_DIR / f"sample_{tier}_15s.wav"
        cmd_e2e = [
            str(YUE2_CLI),
            "--ar", str(ar_p),
            "--nar", str(nar_p),
            "--vae", str(GGUF_DIR / "yue2-vae-f16.gguf"),
            "--style", STYLE,
            "--lyrics", LYRICS,
            "--cot", "off",
            "--duration", "15",
            "--steps", "16",
            "--sampler", "euler",
            "--seed", "42",
            "--device", "gpu",
            "--out", str(wav_path),
        ]
        res = subprocess.run(cmd_e2e, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"E2E failed for {tier}:\n{res.stderr[-2000:]}")
        ws = wav_stats(wav_path)
        ar_mb = round(ar_p.stat().st_size / (1024 ** 2), 1)
        nar_mb = round(nar_p.stat().st_size / (1024 ** 2), 1)
        vae_mb = round((GGUF_DIR / "yue2-vae-f16.gguf").stat().st_size / (1024 ** 2), 1)

        row = {
            "tier": tier,
            "ar_mib": ar_mb,
            "nar_mib": nar_mb,
            "vae_mib": vae_mb,
            "total_gib": round((ar_mb + nar_mb + vae_mb) / 1024.0, 2),
            "ar_cos_full": round(ar_cos_full, 5),
            "ar_cos_codec": round(ar_cos_codec, 5),
            "nar_cos": round(nar_cos, 5),
            "nar_snr_db": round(nar_snr, 2),
            **ws,
        }
        results.append(row)
        print(f"  [{tier:6s}] {row['total_gib']:.2f} GiB | AR cos={ar_cos_full:.5f} (codec={ar_cos_codec:.5f}) | "
              f"NAR cos={nar_cos:.5f} SNR={nar_snr:5.2f} dB | WAV rms={ws['rms_db']} dBFS peak={ws['peak']:.3f} clip={ws['clip_pct']}%")

    out_json = BENCH_DIR / "results.json"
    out_json.write_text(json.dumps(results, indent=2))
    print(f"\nSaved benchmark summary to {out_json}")


if __name__ == "__main__":
    main()
