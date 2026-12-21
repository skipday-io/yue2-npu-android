#pragma once

#include "yue2/yue2_api.h"

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "gguf.h"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <string>
#include <vector>

#if defined(__ANDROID__)
#include <android/log.h>
#define YUE2_LOGI(...) __android_log_print(ANDROID_LOG_INFO, "YuE2JNI", __VA_ARGS__)
#else
#define YUE2_LOGI(...) do { std::fprintf(stderr, __VA_ARGS__); std::fprintf(stderr, "\n"); } while (0)
#endif

namespace yue2 {

// Architecture constants (verified from ComfyUI)
constexpr int64_t YUE2_VOCAB_SIZE        = 184704;
constexpr int64_t YUE2_HIDDEN_SIZE       = 2048;
constexpr int64_t YUE2_INTERMEDIATE_SIZE = 6144;
constexpr int64_t YUE2_NUM_LAYERS        = 28;
constexpr int64_t YUE2_NUM_HEADS         = 16;
constexpr int64_t YUE2_NUM_KV_HEADS      = 8;
constexpr int64_t YUE2_HEAD_DIM          = 128;
constexpr int64_t YUE2_MAX_POS           = 24576;
constexpr float   YUE2_RMS_EPS           = 1e-6f;
constexpr float   YUE2_ROPE_THETA        = 1000000.0f;
constexpr int64_t YUE2_LATENT_DIM        = 64;
constexpr int64_t YUE2_TIME_EMBED_DIM    = 256;
constexpr int64_t YUE2_FPS               = 25;
constexpr int64_t YUE2_SAMPLE_RATE       = 48000;
constexpr int64_t YUE2_UPSAMPLE_RATIO    = 1920;

constexpr int32_t YUE2_EOD         = 151643;
constexpr int32_t YUE2_ABC_START   = 151847;
constexpr int32_t YUE2_ABC_END     = 151848;
constexpr int32_t YUE2_MUSIC_START = 151851;
constexpr int32_t YUE2_MUSIC_END   = 151852;
constexpr int32_t YUE2_CODEC_OFF   = 151853;
constexpr int32_t YUE2_CODEC_SIZE  = 32768;

inline double now_sec() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double>(clock::now().time_since_epoch()).count();
}

int auto_thread_count(int requested);
double get_peak_rss_mb();

std::string get_cot_instruction(CotMode mode);

// Backend selection helper
struct BackendSelection {
    std::vector<ggml_backend_t> backends; // ordered priority (primary first, CPU last)
    std::vector<ggml_backend_buffer_type_t> bufts;
    ggml_backend_dev_t primary_dev = nullptr;
    std::string primary_name;
    std::string primary_kind; // "NPU", "GPU", "CPU"
    bool owned = true;

    void release();
};

void ensure_backends_loaded();
ggml_backend_dev_t pick_device(BackendPreference pref);
std::string device_kind(ggml_backend_dev_t dev);
BackendSelection create_backend_selection(BackendPreference pref, int n_threads);

// GGUF weight container loaded into backend buffer (zero-copy mmap or streaming fread)
struct GgufWeights {
    gguf_context * gctx = nullptr;
    ggml_context * wctx = nullptr;
    ggml_backend_buffer_t buf = nullptr;
    std::map<std::string, ggml_tensor *> tensors;

    bool load(const std::string & path, ggml_backend_dev_t dev, ggml_backend_t fallback_cpu, std::string & err,
              const std::vector<std::string> & skip_names = {});
    ggml_tensor * get(const std::string & name, bool required = true) const;
    int64_t get_i64_kv(const char * key, int64_t def) const;
    float   get_f32_kv(const char * key, float def) const;
    void free();
    ~GgufWeights() { free(); }
};

struct Qwen3LayerWeights {
    ggml_tensor * attn_norm   = nullptr;
    ggml_tensor * attn_q      = nullptr;
    ggml_tensor * attn_k      = nullptr;
    ggml_tensor * attn_v      = nullptr;
    ggml_tensor * attn_q_norm = nullptr;
    ggml_tensor * attn_k_norm = nullptr;
    ggml_tensor * attn_output = nullptr;
    ggml_tensor * ffn_norm    = nullptr;
    ggml_tensor * ffn_gate    = nullptr;
    ggml_tensor * ffn_up      = nullptr;
    ggml_tensor * ffn_down    = nullptr;
};

// Shared conditioning KV cache extracted from AR for NAR
struct ConditioningChunk {
    int64_t start = 0;    // frame start (inclusive)
    int64_t end   = 0;    // frame end (exclusive)
    int64_t ar_len = 0;   // number of AR prefix tokens in this chunk
    // Per-layer K and V stored as FP16 [head_dim, ar_len, n_kv_heads] contiguous
    std::vector<std::vector<uint16_t>> keys;   // [num_layers][head_dim * ar_len * n_kv_heads]
    std::vector<std::vector<uint16_t>> values; // [num_layers][head_dim * ar_len * n_kv_heads]
};

struct ConditioningKV {
    int64_t num_layers = YUE2_NUM_LAYERS;
    int64_t head_dim   = YUE2_HEAD_DIM;
    int64_t n_kv_heads = YUE2_NUM_KV_HEADS;
    int64_t total_frames = 0;
    std::vector<ConditioningChunk> chunks;
};

// File helpers
bool write_raw_f32(const std::string & path, const float * data, size_t count);
bool read_raw_f32(const std::string & path, std::vector<float> & out);
bool write_wav_stereo_pcm16(const std::string & path, const float * left, const float * right, size_t num_samples, int sample_rate);

// Stage entry points
bool run_ar_stage(
    const GenerateConfig & cfg,
    ConditioningKV & out_kv,
    std::string & out_abc,
    int & out_num_semantic,
    std::string & out_backend,
    GenerateResult & res,
    ProgressCallback & cb);

bool run_nar_stage(
    const GenerateConfig & cfg,
    const ConditioningKV & kv,
    std::vector<float> & out_latents, // [frames * 64], channel-major [64, frames] or frame-major documented in nar
    std::string & out_backend,
    GenerateResult & res,
    ProgressCallback & cb);

bool run_vae_stage(
    const GenerateConfig & cfg,
    const float * latents_c_t, // [64, frames] contiguous (row c, col t)
    int64_t frames,
    std::vector<float> & out_stereo_l,
    std::vector<float> & out_stereo_r,
    std::string & out_backend,
    GenerateResult & res,
    ProgressCallback & cb);

// Shared helper to build one Qwen3 transformer layer with optional prefix KV concatenation
inline ggml_tensor * build_rms_norm(ggml_context * ctx, ggml_tensor * x, ggml_tensor * w, float eps) {
    ggml_tensor * cur = ggml_rms_norm(ctx, x, eps);
    return ggml_mul(ctx, cur, w);
}

inline ggml_tensor * build_linear_bias(ggml_context * ctx, ggml_tensor * x, ggml_tensor * w, ggml_tensor * b) {
    ggml_tensor * cur = ggml_mul_mat(ctx, w, x);
    if (b) {
        cur = ggml_add(ctx, cur, b);
    }
    return cur;
}

} // namespace yue2
