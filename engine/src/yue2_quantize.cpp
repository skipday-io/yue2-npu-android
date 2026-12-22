#include "ggml.h"
#include "gguf.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

static ggml_type choose_tensor_type(const std::string & name, ggml_type src_type, const std::string & recipe, int n_layers) {
    if (src_type != GGML_TYPE_F16 && src_type != GGML_TYPE_F32 && src_type != GGML_TYPE_BF16) {
        return src_type;
    }
    // Keep all norms, biases, adapters, and positional embeddings at full precision
    if (name.find("norm") != std::string::npos ||
        name.find("bias") != std::string::npos ||
        name.find("vae2llm") != std::string::npos ||
        name.find("llm2vae") != std::string::npos ||
        name.find("time_embedder") != std::string::npos ||
        name.find("latent_pos_embed") != std::string::npos) {
        return src_type;
    }

    // Parse layer index for mixed recipes (Q4_K_M / Q5_K_M match llama.cpp strategy)
    int layer_idx = -1;
    if (name.rfind("blk.", 0) == 0) {
        layer_idx = std::atoi(name.c_str() + 4);
    }
    const bool is_edge_layer = (layer_idx >= 0) && (layer_idx < n_layers / 8 || layer_idx >= n_layers * 7 / 8 || (layer_idx - n_layers / 8) % 3 == 2);
    const bool is_v_or_down = (name.find("attn_v.weight") != std::string::npos || name.find("ffn_down.weight") != std::string::npos);

    if (recipe == "q4_0")   return GGML_TYPE_Q4_0;
    if (recipe == "q8_0")   return GGML_TYPE_Q8_0;
    if (recipe == "q6_k")   return GGML_TYPE_Q6_K;
    if (recipe == "q4_k_m") return (is_v_or_down && is_edge_layer) ? GGML_TYPE_Q6_K : GGML_TYPE_Q4_K;
    if (recipe == "q5_k_m") return (is_v_or_down && is_edge_layer) ? GGML_TYPE_Q6_K : GGML_TYPE_Q5_K;
    return src_type;
}

static uint32_t recipe_to_ftype(const std::string & recipe) {
    if (recipe == "q4_0")   return 2;  // MOSTLY_Q4_0
    if (recipe == "q8_0")   return 7;  // MOSTLY_Q8_0
    if (recipe == "q4_k_m") return 15; // MOSTLY_Q4_K_M
    if (recipe == "q5_k_m") return 17; // MOSTLY_Q5_K_M
    if (recipe == "q6_k")   return 18; // MOSTLY_Q6_K
    return 1;
}

int main(int argc, char ** argv) {
    if (argc < 4) {
        std::fprintf(stderr, "Usage: %s <input-nar-f16.gguf> <output.gguf> <q4_0|q4_k_m|q5_k_m|q6_k|q8_0>\n", argv[0]);
        return 1;
    }
    const std::string in_path = argv[1];
    const std::string out_path = argv[2];
    std::string recipe = argv[3];
    for (char & c : recipe) c = static_cast<char>(std::tolower(c));

    ggml_context * in_wctx = nullptr;
    gguf_init_params gp{ true, &in_wctx };
    gguf_context * in_gctx = gguf_init_from_file(in_path.c_str(), gp);
    if (!in_gctx || !in_wctx) {
        std::fprintf(stderr, "Failed to open %s\n", in_path.c_str());
        return 1;
    }

    int n_layers = 28;
    int64_t bc_id = gguf_find_key(in_gctx, "yue2_nar.block_count");
    if (bc_id >= 0) n_layers = static_cast<int>(gguf_get_val_u32(in_gctx, bc_id));

    gguf_context * out_gctx = gguf_init_empty();
    gguf_set_kv(out_gctx, in_gctx);
    gguf_set_val_u32(out_gctx, "general.file_type", recipe_to_ftype(recipe));

    const size_t data_offset = gguf_get_data_offset(in_gctx);
    const int64_t n_tensors = gguf_get_n_tensors(in_gctx);
    std::ifstream fin(in_path, std::ios::binary);
    if (!fin) {
        std::fprintf(stderr, "Failed to open input stream\n");
        return 1;
    }

    ggml_init_params octx_params{ ggml_tensor_overhead() * static_cast<size_t>(n_tensors + 16), nullptr, true };
    ggml_context * out_wctx = ggml_init(octx_params);

    std::vector<std::vector<uint8_t>> quantized_buffers(n_tensors);
    std::vector<float> f32_buf;
    std::vector<uint8_t> raw_buf;

    for (int64_t i = 0; i < n_tensors; ++i) {
        const char * cname = gguf_get_tensor_name(in_gctx, i);
        const std::string name = cname;
        ggml_tensor * src = ggml_get_tensor(in_wctx, cname);
        const ggml_type dst_type = choose_tensor_type(name, src->type, recipe, n_layers);

        const size_t off = data_offset + gguf_get_tensor_offset(in_gctx, i);
        const size_t src_bytes = ggml_nbytes(src);
        raw_buf.resize(src_bytes);
        fin.seekg(static_cast<std::streamoff>(off), std::ios::beg);
        fin.read(reinterpret_cast<char *>(raw_buf.data()), static_cast<std::streamsize>(src_bytes));

        if (dst_type != src->type && ggml_is_quantized(dst_type)) {
            const int64_t nrows = ggml_nrows(src);
            const int64_t n_per_row = src->ne[0];
            const int64_t nelements = ggml_nelements(src);
            f32_buf.resize(static_cast<size_t>(nelements));
            if (src->type == GGML_TYPE_F16) {
                ggml_fp16_to_fp32_row(reinterpret_cast<const ggml_fp16_t *>(raw_buf.data()), f32_buf.data(), nelements);
            } else if (src->type == GGML_TYPE_BF16) {
                ggml_bf16_to_fp32_row(reinterpret_cast<const ggml_bf16_t *>(raw_buf.data()), f32_buf.data(), nelements);
            } else {
                std::memcpy(f32_buf.data(), raw_buf.data(), src_bytes);
            }
            const size_t dst_bytes = ggml_row_size(dst_type, n_per_row) * nrows;
            quantized_buffers[i].resize(dst_bytes);
            size_t written = ggml_quantize_chunk(dst_type, f32_buf.data(), quantized_buffers[i].data(), 0, nrows, n_per_row, nullptr);
            quantized_buffers[i].resize(written);
        } else {
            quantized_buffers[i] = raw_buf;
        }

        ggml_tensor * dt = ggml_new_tensor(out_wctx, dst_type, GGML_MAX_DIMS, src->ne);
        ggml_set_name(dt, cname);
        dt->data = quantized_buffers[i].data();
        gguf_add_tensor(out_gctx, dt);
        std::printf("  [%3lld/%3lld] %-38s %6s -> %-6s (%.2f MiB)\n",
                    static_cast<long long>(i + 1), static_cast<long long>(n_tensors),
                    cname, ggml_type_name(src->type), ggml_type_name(dst_type),
                    quantized_buffers[i].size() / (1024.0 * 1024.0));
    }

    if (!gguf_write_to_file(out_gctx, out_path.c_str(), false)) {
        std::fprintf(stderr, "Failed to write %s\n", out_path.c_str());
        return 1;
    }

    std::printf("Wrote %s (%s)\n", out_path.c_str(), recipe.c_str());
    ggml_free(out_wctx);
    gguf_free(out_gctx);
    ggml_free(in_wctx);
    gguf_free(in_gctx);
    return 0;
}
