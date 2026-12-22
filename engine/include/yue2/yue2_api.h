#pragma once

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace yue2 {

enum class BackendPreference {
    AUTO = 0, // NPU (Hexagon HTP) -> GPU (Vulkan/OpenCL/CUDA) -> CPU
    NPU  = 1,
    GPU  = 2,
    CPU  = 3,
};

enum class CotMode {
    OFF    = 0,
    MELODY = 1,
    FULL   = 2,
};

enum class SamplerType {
    EULER = 0,
    DPM2  = 1,
    DPM2M = 2, // 2nd-order multistep Adams-Bashforth flow solver (1 NFE/step)
};

enum class KvType {
    F16  = 0,
    Q8_0 = 1,
    AUTO = 2, // F16 when n_ctx <= 2048, Q8_0 when n_ctx > 2048
};

enum class Stage {
    IDLE = 0,
    LOADING_AR,
    GENERATING_ABC,
    GENERATING_SEMANTIC,
    EXTRACTING_CONDITIONING,
    LOADING_NAR,
    DIFFUSION,
    LOADING_VAE,
    DECODING_AUDIO,
    WRITING_WAV,
    DONE,
    CANCELLED,
    ERROR,
};

struct BackendInfo {
    std::string name;        // e.g. "HTP0", "Vulkan0", "CUDA0", "CPU"
    std::string description;
    std::string kind;        // "NPU", "GPU", "CPU"
};

struct GenerateConfig {
    std::string ar_model_path;
    std::string nar_model_path;
    std::string vae_model_path;
    std::string output_wav_path;

    std::string style;
    std::string lyrics;
    std::string abc_override; // optional pre-supplied ABC score

    CotMode cot = CotMode::OFF;
    float max_duration_sec = 30.0f;
    uint64_t seed = 42;

    // ABC sampling
    int   abc_max_tokens = 8192;
    float abc_temperature = 0.7f;
    float abc_top_p = 0.9f;
    int   abc_top_k = 30;
    float abc_rep_penalty = 1.005f;
    int   abc_penalty_window = 100;

    // Semantic sampling
    float temperature = 1.0f;
    float top_p = 0.95f;
    int   top_k = 100;
    float rep_penalty = 1.2f;
    int   penalty_window = 50;
    float cfg_scale = -1.0f; // < 0 means auto: 1.01 for OFF, 1.0 for MELODY/FULL

    // NAR diffusion
    SamplerType sampler = SamplerType::DPM2;
    int steps = 32;

    // Runtime
    BackendPreference backend = BackendPreference::AUTO;
    KvType kv_type = KvType::AUTO;
    int n_threads = 0; // 0 = auto
    bool disable_direct_kv = false; // debug/parity: force GGML prefill KV extraction

    // Optional debug dumps for parity testing (empty = disabled)
    std::string dump_dir;
    // Optional pre-supplied semantic audio codes (0..32767) for parity testing
    std::vector<int32_t> semantic_codes_override;
    // Optional stop after AR/conditioning or NAR
    bool stop_after_kv = false;
    bool skip_vae = false;
};

struct ProgressInfo {
    Stage stage = Stage::IDLE;
    int current = 0;
    int total = 0;
    float tokens_per_sec = 0.0f;
    float elapsed_sec = 0.0f;
    std::string active_backend;
    std::string message;
};

struct GenerateResult {
    bool ok = false;
    bool cancelled = false;
    std::string error;

    std::string output_wav_path;
    std::string abc_text;
    std::string active_backend_ar;
    std::string active_backend_nar;
    std::string active_backend_vae;

    int num_semantic_tokens = 0;
    float audio_duration_sec = 0.0f;
    int sample_rate = 48000;
    int channels = 2;

    double time_ar_load_s = 0.0;
    double time_abc_s = 0.0;
    double time_semantic_s = 0.0;
    double time_cond_s = 0.0;
    double time_nar_load_s = 0.0;
    double time_nar_s = 0.0;
    double time_vae_load_s = 0.0;
    double time_vae_s = 0.0;
    double time_total_s = 0.0;
    double peak_rss_mb = 0.0;
};

using ProgressCallback = std::function<bool(const ProgressInfo & info)>; // return false to cancel

std::vector<BackendInfo> detect_backends();

// Low-level parity helpers (for testing individual stages)
bool run_vae_decode_file(
    const std::string & vae_model_path,
    const std::string & latent_f32_path,
    int64_t channels,
    int64_t frames,
    const std::string & out_wav_or_f32_path,
    BackendPreference backend = BackendPreference::CPU,
    int n_threads = 0,
    bool write_raw_f32 = false);

GenerateResult generate_music(const GenerateConfig & config, ProgressCallback callback = nullptr);

} // namespace yue2
