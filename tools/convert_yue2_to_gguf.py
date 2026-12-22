#!/usr/bin/env python3
"""Convert pure YuE2-3B BF16 safetensors checkpoint into 3 F16 GGUF files:
  1. yue2-ar-f16.gguf   (standard llama.cpp qwen3 architecture + full tokenizer)
  2. yue2-nar-f16.gguf  (yue2_nar bidirectional flow-matching DiT)
  3. yue2-vae-f16.gguf  (yue2_vae AudioOobleckVAE decoder, weight_norm & SnakeBeta folded)

Also writes models/tokenizer.json for reference and parity verification.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

LLAMA_CPP_GGUF_PY = Path("/home/home/projects/llama.cpp/gguf-py")
if str(LLAMA_CPP_GGUF_PY) not in sys.path:
    sys.path.insert(0, str(LLAMA_CPP_GGUF_PY))

import gguf  # noqa: E402

# Verified YuE2-3B constants from ComfyUI (comfy/text_encoders/yue2.py, comfy/ldm/yue2/model.py)
VOCAB_SIZE = 184704
HIDDEN_SIZE = 2048
INTERMEDIATE_SIZE = 6144
NUM_LAYERS = 28
NUM_HEADS = 16
NUM_KV_HEADS = 8
HEAD_DIM = 128
MAX_POS_EMBED = 24576
RMS_NORM_EPS = 1e-6
ROPE_THETA = 1000000.0
LATENT_DIM = 64
FRAMES_PER_SECOND = 25
SAMPLE_RATE = 48000
UPSAMPLE_RATIO = 1920

EOD_ID = 151643
ABC_START_ID = 151847
ABC_END_ID = 151848
MUSIC_START_ID = 151851
MUSIC_END_ID = 151852
CODEC_OFFSET = 151853
CODEC_SIZE = 32768

VAE_CHANNELS = 64
VAE_C_MULTS = [1, 2, 4, 8, 16, 32]
VAE_STRIDES = [2, 2, 4, 4, 5, 6]
VAE_OUT_CHANNELS = 2
VAE_SNAKE_EPS = 1e-9


def to_f32(t: torch.Tensor) -> np.ndarray:
    return t.detach().to(dtype=torch.float32, device="cpu").contiguous().numpy()


def to_f16(t: torch.Tensor) -> np.ndarray:
    return t.detach().to(dtype=torch.float32, device="cpu").numpy().astype(np.float16)


def add_qwen3_arch_metadata(writer: gguf.GGUFWriter, arch: str, model_name: str, is_ar: bool) -> None:
    writer.add_name(model_name)
    writer.add_string("general.license", "cc-by-nc-4.0")
    writer.add_string("general.source.url", "https://huggingface.co/m-a-p/YuE2-3B")
    writer.add_string("general.base_model.0.name", "YuE2-3B")
    writer.add_string("general.base_model.0.organization", "m-a-p")
    writer.add_file_type(gguf.LlamaFileType.MOSTLY_F16)
    writer.add_quantization_version(gguf.GGML_QUANT_VERSION)

    writer.add_block_count(NUM_LAYERS)
    writer.add_context_length(MAX_POS_EMBED)
    writer.add_embedding_length(HIDDEN_SIZE)
    writer.add_feed_forward_length(INTERMEDIATE_SIZE)
    writer.add_head_count(NUM_HEADS)
    writer.add_head_count_kv(NUM_KV_HEADS)
    writer.add_key_length(HEAD_DIM)
    writer.add_value_length(HEAD_DIM)
    writer.add_layer_norm_rms_eps(RMS_NORM_EPS)
    writer.add_rope_freq_base(ROPE_THETA)

    if is_ar:
        writer.add_uint32("yue2.eod_id", EOD_ID)
        writer.add_uint32("yue2.abc_start_id", ABC_START_ID)
        writer.add_uint32("yue2.abc_end_id", ABC_END_ID)
        writer.add_uint32("yue2.music_start_id", MUSIC_START_ID)
        writer.add_uint32("yue2.music_end_id", MUSIC_END_ID)
        writer.add_uint32("yue2.codec_offset", CODEC_OFFSET)
        writer.add_uint32("yue2.codec_size", CODEC_SIZE)
        writer.add_uint32("yue2.frames_per_second", FRAMES_PER_SECOND)
    else:
        writer.add_uint32("yue2.latent_dim", LATENT_DIM)
        writer.add_uint32("yue2.time_embed_dim", 256)
        writer.add_uint32("yue2.frames_per_second", FRAMES_PER_SECOND)
        writer.add_float32("yue2.flow_shift", 1.0)
        writer.add_float32("yue2.flow_multiplier", 1.0)


def add_tokenizer_to_gguf(writer: gguf.GGUFWriter, tok_json_bytes: bytes) -> None:
    tok = json.loads(tok_json_bytes.decode("utf-8"))
    vocab: dict[str, int] = tok["model"]["vocab"]
    raw_merges = tok["model"]["merges"]

    tokens = [""] * VOCAB_SIZE
    scores = [0.0] * VOCAB_SIZE
    token_types = [gguf.TokenType.NORMAL.value] * VOCAB_SIZE

    for token_str, token_id in vocab.items():
        if token_id < VOCAB_SIZE:
            tokens[token_id] = token_str

    special_names = {
        EOD_ID: "<|endoftext|>",
        ABC_START_ID: "<|abc_start|>",
        ABC_END_ID: "<|abc_end|>",
        MUSIC_START_ID: "<|music_start|>",
        MUSIC_END_ID: "<|music_end|>",
    }

    for tid in range(len(vocab), VOCAB_SIZE):
        if tid in special_names:
            tokens[tid] = special_names[tid]
            token_types[tid] = gguf.TokenType.CONTROL.value
        elif CODEC_OFFSET <= tid < CODEC_OFFSET + CODEC_SIZE:
            tokens[tid] = f"<|audio_{tid - CODEC_OFFSET}|>"
            token_types[tid] = gguf.TokenType.USER_DEFINED.value
        else:
            tokens[tid] = f"<|unused_{tid}|>"
            token_types[tid] = gguf.TokenType.UNUSED.value

    merges = []
    for m in raw_merges:
        if isinstance(m, list):
            merges.append(f"{m[0]} {m[1]}")
        else:
            merges.append(m)

    writer.add_tokenizer_model("gpt2")
    writer.add_tokenizer_pre("qwen2")
    writer.add_token_list(tokens)
    writer.add_token_scores(scores)
    writer.add_token_types(token_types)
    writer.add_token_merges(merges)
    writer.add_eos_token_id(EOD_ID)
    writer.add_pad_token_id(EOD_ID)
    writer.add_add_bos_token(False)
    writer.add_add_eos_token(False)
    writer.add_add_space_prefix(False)


def convert_ar(sf, out_path: Path, tok_out_path: Path) -> None:
    print(f"[AR] Writing {out_path} ...")
    t0 = time.time()
    tok_bytes = sf.get_tensor("text_encoders.yue2_tokenizer_json").numpy().tobytes()
    tok_out_path.write_bytes(tok_bytes)

    writer = gguf.GGUFWriter(str(out_path), "qwen3")
    add_qwen3_arch_metadata(writer, "qwen3", "YuE2-3B-AR", is_ar=True)
    add_tokenizer_to_gguf(writer, tok_bytes)

    p = "text_encoders.model."
    writer.add_tensor("token_embd.weight", to_f16(sf.get_tensor(p + "embed_tokens.weight")))
    writer.add_tensor("output.weight", to_f16(sf.get_tensor(p + "lm_head.weight")))
    writer.add_tensor("output_norm.weight", to_f32(sf.get_tensor(p + "norm.weight")))

    q_dim = NUM_HEADS * HEAD_DIM
    kv_dim = NUM_KV_HEADS * HEAD_DIM
    for i in range(NUM_LAYERS):
        lp = f"{p}layers.{i}."
        writer.add_tensor(f"blk.{i}.attn_norm.weight", to_f32(sf.get_tensor(lp + "input_layernorm.weight")))
        writer.add_tensor(f"blk.{i}.ffn_norm.weight", to_f32(sf.get_tensor(lp + "post_attention_layernorm.weight")))
        writer.add_tensor(f"blk.{i}.attn_q_norm.weight", to_f32(sf.get_tensor(lp + "self_attn.q_norm.weight")))
        writer.add_tensor(f"blk.{i}.attn_k_norm.weight", to_f32(sf.get_tensor(lp + "self_attn.k_norm.weight")))

        qkv = sf.get_tensor(lp + "self_attn.qkv_proj.weight")
        q, k, v = torch.split(qkv, [q_dim, kv_dim, kv_dim], dim=0)
        writer.add_tensor(f"blk.{i}.attn_q.weight", to_f16(q))
        writer.add_tensor(f"blk.{i}.attn_k.weight", to_f16(k))
        writer.add_tensor(f"blk.{i}.attn_v.weight", to_f16(v))
        writer.add_tensor(f"blk.{i}.attn_output.weight", to_f16(sf.get_tensor(lp + "self_attn.o_proj.weight")))

        gate_up = sf.get_tensor(lp + "mlp.gate_up_proj.weight")
        gate, up = torch.split(gate_up, [INTERMEDIATE_SIZE, INTERMEDIATE_SIZE], dim=0)
        writer.add_tensor(f"blk.{i}.ffn_gate.weight", to_f16(gate))
        writer.add_tensor(f"blk.{i}.ffn_up.weight", to_f16(up))
        writer.add_tensor(f"blk.{i}.ffn_down.weight", to_f16(sf.get_tensor(lp + "mlp.down_proj.weight")))

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    sz_gb = out_path.stat().st_size / (1024 ** 3)
    print(f"[AR] Done in {time.time() - t0:.1f}s ({sz_gb:.2f} GiB)")


def convert_nar(sf, out_path: Path) -> None:
    print(f"[NAR] Writing {out_path} ...")
    t0 = time.time()
    writer = gguf.GGUFWriter(str(out_path), "yue2_nar")
    add_qwen3_arch_metadata(writer, "yue2_nar", "YuE2-3B-NAR", is_ar=False)

    p = "model.diffusion_model."
    writer.add_tensor("latent_pos_embed.pe", to_f16(sf.get_tensor(p + "latent_pos_embed.pe")))
    writer.add_tensor("vae2llm.weight", to_f16(sf.get_tensor(p + "vae2llm.weight")))
    writer.add_tensor("vae2llm.bias", to_f32(sf.get_tensor(p + "vae2llm.bias")))
    writer.add_tensor("llm2vae.weight", to_f16(sf.get_tensor(p + "llm2vae.weight")))
    writer.add_tensor("llm2vae.bias", to_f32(sf.get_tensor(p + "llm2vae.bias")))
    writer.add_tensor("time_embedder.0.weight", to_f16(sf.get_tensor(p + "time_embedder.mlp.0.weight")))
    writer.add_tensor("time_embedder.0.bias", to_f32(sf.get_tensor(p + "time_embedder.mlp.0.bias")))
    writer.add_tensor("time_embedder.2.weight", to_f16(sf.get_tensor(p + "time_embedder.mlp.2.weight")))
    writer.add_tensor("time_embedder.2.bias", to_f32(sf.get_tensor(p + "time_embedder.mlp.2.bias")))
    writer.add_tensor("output_norm.weight", to_f32(sf.get_tensor(p + "model.norm.weight")))

    q_dim = NUM_HEADS * HEAD_DIM
    kv_dim = NUM_KV_HEADS * HEAD_DIM
    for i in range(NUM_LAYERS):
        lp = f"{p}model.layers.{i}."
        writer.add_tensor(f"blk.{i}.attn_norm.weight", to_f32(sf.get_tensor(lp + "input_layernorm.weight")))
        writer.add_tensor(f"blk.{i}.ffn_norm.weight", to_f32(sf.get_tensor(lp + "post_attention_layernorm.weight")))
        writer.add_tensor(f"blk.{i}.attn_q_norm.weight", to_f32(sf.get_tensor(lp + "self_attn.q_norm.weight")))
        writer.add_tensor(f"blk.{i}.attn_k_norm.weight", to_f32(sf.get_tensor(lp + "self_attn.k_norm.weight")))

        qkv = sf.get_tensor(lp + "self_attn.qkv_proj.weight")
        q, k, v = torch.split(qkv, [q_dim, kv_dim, kv_dim], dim=0)
        writer.add_tensor(f"blk.{i}.attn_q.weight", to_f16(q))
        writer.add_tensor(f"blk.{i}.attn_k.weight", to_f16(k))
        writer.add_tensor(f"blk.{i}.attn_v.weight", to_f16(v))
        writer.add_tensor(f"blk.{i}.attn_output.weight", to_f16(sf.get_tensor(lp + "self_attn.o_proj.weight")))

        gate_up = sf.get_tensor(lp + "mlp.gate_up_proj.weight")
        gate, up = torch.split(gate_up, [INTERMEDIATE_SIZE, INTERMEDIATE_SIZE], dim=0)
        writer.add_tensor(f"blk.{i}.ffn_gate.weight", to_f16(gate))
        writer.add_tensor(f"blk.{i}.ffn_up.weight", to_f16(up))
        writer.add_tensor(f"blk.{i}.ffn_down.weight", to_f16(sf.get_tensor(lp + "mlp.down_proj.weight")))

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    sz_gb = out_path.stat().st_size / (1024 ** 3)
    print(f"[NAR] Done in {time.time() - t0:.1f}s ({sz_gb:.2f} GiB)")


def fold_weight_norm(g: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    g32 = g.detach().to(dtype=torch.float32, device="cpu")
    v32 = v.detach().to(dtype=torch.float32, device="cpu")
    # PyTorch default weight_norm dim=0; weight_g shape is [C0, 1, 1]
    norm = torch.linalg.vector_norm(v32, dim=(1, 2), keepdim=True).clamp_min(1e-12)
    return g32 * (v32 / norm)


def convert_vae(sf, out_path: Path) -> None:
    print(f"[VAE] Writing {out_path} ...")
    t0 = time.time()
    writer = gguf.GGUFWriter(str(out_path), "yue2_vae")
    writer.add_name("YuE2-Oobleck-VAE-Decoder")
    writer.add_string("general.license", "cc-by-nc-4.0")
    writer.add_file_type(gguf.LlamaFileType.MOSTLY_F16)
    writer.add_quantization_version(gguf.GGML_QUANT_VERSION)
    writer.add_uint32("yue2_vae.sample_rate", SAMPLE_RATE)
    writer.add_uint32("yue2_vae.upsample_ratio", UPSAMPLE_RATIO)
    writer.add_uint32("yue2_vae.latent_dim", LATENT_DIM)
    writer.add_uint32("yue2_vae.channels", VAE_CHANNELS)
    writer.add_uint32("yue2_vae.out_channels", VAE_OUT_CHANNELS)
    writer.add_array("yue2_vae.c_mults", VAE_C_MULTS)
    writer.add_array("yue2_vae.strides", VAE_STRIDES)

    keys = set(sf.keys())
    dec_keys = sorted(k for k in keys if k.startswith("vae.decoder."))
    handled = set()

    for k in dec_keys:
        if k in handled:
            continue
        short = k[len("vae.decoder."):]
        if k.endswith(".weight_g"):
            prefix = k[:-len(".weight_g")]
            vk = prefix + ".weight_v"
            w = fold_weight_norm(sf.get_tensor(k), sf.get_tensor(vk))
            name = short[:-len(".weight_g")] + ".weight"
            writer.add_tensor(name, w.numpy().astype(np.float16))
            handled.add(k)
            handled.add(vk)
        elif k.endswith(".alpha"):
            prefix = k[:-len(".alpha")]
            bk = prefix + ".beta"
            alpha = sf.get_tensor(k).detach().to(dtype=torch.float32, device="cpu")
            beta = sf.get_tensor(bk).detach().to(dtype=torch.float32, device="cpu")
            alpha_exp = torch.exp(alpha).numpy()
            inv_beta = (1.0 / (torch.exp(beta) + VAE_SNAKE_EPS)).numpy()
            base = short[:-len(".alpha")]
            writer.add_tensor(base + ".alpha_exp", alpha_exp)
            writer.add_tensor(base + ".inv_beta", inv_beta)
            handled.add(k)
            handled.add(bk)
        elif k.endswith(".bias"):
            writer.add_tensor(short, to_f32(sf.get_tensor(k)))
            handled.add(k)
        elif k.endswith(".weight_v") or k.endswith(".beta"):
            # Handled alongside .weight_g / .alpha
            continue
        else:
            raise ValueError(f"Unexpected VAE key: {k}")

    assert handled == set(dec_keys), f"Unhandled keys: {set(dec_keys) - handled}"
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    sz_mb = out_path.stat().st_size / (1024 ** 2)
    print(f"[VAE] Done in {time.time() - t0:.1f}s ({sz_mb:.1f} MiB, {len(dec_keys)} src tensors folded)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert YuE2-3B BF16 safetensors to F16 GGUF files.")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("/home/home/projects/ComfyUI/models/checkpoints/yue2_3b_bf16.safetensors"),
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("/home/home/projects/yue_android/models/f16"),
    )
    parser.add_argument(
        "--tokenizer-out",
        type=Path,
        default=Path("/home/home/projects/yue_android/models/tokenizer.json"),
    )
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.tokenizer_out.parent.mkdir(parents=True, exist_ok=True)

    with safe_open(str(args.checkpoint), framework="pt", device="cpu") as sf:
        convert_ar(sf, args.out_dir / "yue2-ar-f16.gguf", args.tokenizer_out)
        convert_nar(sf, args.out_dir / "yue2-nar-f16.gguf")
        convert_vae(sf, args.out_dir / "yue2-vae-f16.gguf")


if __name__ == "__main__":
    main()
