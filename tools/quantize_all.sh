#!/usr/bin/env bash
set -euo pipefail

ROOT="/home/home/projects/yue_android"
F16_DIR="${ROOT}/models/f16"
OUT_DIR="${ROOT}/models/gguf"
LLAMA_QUANT="/home/home/projects/llama.cpp/build/bin/llama-quantize"
NAR_QUANT="${ROOT}/engine/build-host/yue2-quantize"
THREADS=$(nproc)

mkdir -p "${OUT_DIR}"

# Copy shared F16 VAE decoder
cp -f "${F16_DIR}/yue2-vae-f16.gguf" "${OUT_DIR}/yue2-vae-f16.gguf"

# AR quantizations (keep lm_head output.weight at Q6_K for 4/5-bit tiers so 32,768 codec tokens stay crisp)
quant_ar() {
    local tier="$1"
    local qtype="$2"
    shift 2
    local dst="${OUT_DIR}/yue2-ar-${tier}.gguf"
    echo "=== [AR] ${tier} (${qtype}) -> ${dst} ==="
    "${LLAMA_QUANT}" "$@" "${F16_DIR}/yue2-ar-f16.gguf" "${dst}" "${qtype}" "${THREADS}"
}

quant_ar q4_0   Q4_0   --output-tensor-type q6_K
quant_ar q4_k_m Q4_K_M --output-tensor-type q6_K
quant_ar q5_k_m Q5_K_M --output-tensor-type q6_K
quant_ar q6_k   Q6_K
quant_ar q8_0   Q8_0

# NAR quantizations (keeps norms, biases, vae2llm, llm2vae, time_embedder, latent_pos_embed in F16/F32)
for tier in q4_0 q4_k_m q5_k_m q6_k q8_0; do
    dst="${OUT_DIR}/yue2-nar-${tier}.gguf"
    echo "=== [NAR] ${tier} -> ${dst} ==="
    "${NAR_QUANT}" "${F16_DIR}/yue2-nar-f16.gguf" "${dst}" "${tier}"
done

echo "=== Generated GGUF files ==="
ls -lh "${OUT_DIR}/"
