#include "yue2/yue2_api.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>

static std::string read_text_file(const std::string & path) {
    std::ifstream f(path);
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

static std::vector<int32_t> parse_csv_ints(const std::string & s) {
    std::vector<int32_t> out;
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        if (!tok.empty()) out.push_back(std::atoi(tok.c_str()));
    }
    return out;
}

static void print_usage(const char * prog) {
    std::fprintf(stderr,
        "Usage: %s [options]\n"
        "  --ar <path>            AR GGUF path\n"
        "  --nar <path>           NAR GGUF path\n"
        "  --vae <path>           VAE GGUF path\n"
        "  --style <text>         Music style tags\n"
        "  --lyrics <text>        Lyrics text\n"
        "  --lyrics-file <path>   Read lyrics from file\n"
        "  --abc-file <path>      Optional pre-supplied ABC score\n"
        "  --cot <off|melody|full> ABC planning mode (default: off)\n"
        "  --duration <sec>       Max duration in seconds (default: 30)\n"
        "  --steps <N>            Diffusion steps (default: 32)\n"
        "  --sampler <euler|dpm2|dpm2m> ODE sampler (default: dpm2)\n"
        "  --seed <N>             RNG seed (default: 42)\n"
        "  --temp <F>             Semantic temperature (default: 1.0)\n"
        "  --top-p <F>            Semantic top-p (default: 0.95)\n"
        "  --top-k <N>            Semantic top-k (default: 100)\n"
        "  --rep-pen <F>          Semantic repetition penalty (default: 1.2)\n"
        "  --cfg <F>              CFG scale (<0 auto: 1.01 off, 1.0 cot)\n"
        "  --device <auto|npu|gpu|cpu> Backend preference (default: auto)\n"
        "  --kv <auto|f16|q8_0>   AR KV cache dtype (default: auto)\n"
        "  --threads <N>          CPU threads (default: auto)\n"
        "  --out <path>           Output WAV path (default: out.wav)\n"
        "  --list-devices         List available GGML backends\n"
        "  --dump-dir <dir>       Dump intermediate F32 tensors for parity checks\n"
        "  --codes <csv>          Override semantic audio codes (0..32767)\n"
        "  --stop-after-kv        Stop after AR conditioning extraction\n"
        "  --no-direct-kv         Force GGML prefill KV extraction (skip direct capture)\n"
        "  --skip-vae             Stop after NAR diffusion\n"
        "  --vae-only <lat.f32>   Decode raw [64, frames] F32 latent file directly\n"
        "  --vae-frames <N>       Frame count for --vae-only\n"
        "  --vae-raw-out          Write raw F32 [2, samples] instead of WAV for --vae-only\n",
        prog);
}

int main(int argc, char ** argv) {
    yue2::GenerateConfig cfg;
    cfg.output_wav_path = "out.wav";
    std::string vae_only_path;
    int64_t vae_only_frames = 0;
    bool vae_raw_out = false;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto need = [&]() -> const char * {
            if (i + 1 >= argc) { std::fprintf(stderr, "Missing value for %s\n", a.c_str()); std::exit(1); }
            return argv[++i];
        };
        if (a == "--help" || a == "-h") { print_usage(argv[0]); return 0; }
        else if (a == "--list-devices") {
            for (const auto & d : yue2::detect_backends()) {
                std::printf("[%s] %s (%s)\n", d.kind.c_str(), d.name.c_str(), d.description.c_str());
            }
            return 0;
        }
        else if (a == "--ar")          cfg.ar_model_path = need();
        else if (a == "--nar")         cfg.nar_model_path = need();
        else if (a == "--vae")         cfg.vae_model_path = need();
        else if (a == "--style")       cfg.style = need();
        else if (a == "--lyrics")      cfg.lyrics = need();
        else if (a == "--lyrics-file") cfg.lyrics = read_text_file(need());
        else if (a == "--abc-file")    cfg.abc_override = read_text_file(need());
        else if (a == "--cot") {
            std::string m = need();
            if (m == "off") cfg.cot = yue2::CotMode::OFF;
            else if (m == "melody") cfg.cot = yue2::CotMode::MELODY;
            else if (m == "full") cfg.cot = yue2::CotMode::FULL;
            else { std::fprintf(stderr, "Unknown --cot: %s\n", m.c_str()); return 1; }
        }
        else if (a == "--duration")    cfg.max_duration_sec = std::strtof(need(), nullptr);
        else if (a == "--steps")       cfg.steps = std::atoi(need());
        else if (a == "--sampler") {
            std::string s = need();
            if (s == "euler") cfg.sampler = yue2::SamplerType::EULER;
            else if (s == "dpm2") cfg.sampler = yue2::SamplerType::DPM2;
            else if (s == "dpm2m") cfg.sampler = yue2::SamplerType::DPM2M;
            else { std::fprintf(stderr, "Unknown --sampler: %s\n", s.c_str()); return 1; }
        }
        else if (a == "--seed")        cfg.seed = std::strtoull(need(), nullptr, 10);
        else if (a == "--temp")        cfg.temperature = std::strtof(need(), nullptr);
        else if (a == "--top-p")       cfg.top_p = std::strtof(need(), nullptr);
        else if (a == "--top-k")       cfg.top_k = std::atoi(need());
        else if (a == "--rep-pen")     cfg.rep_penalty = std::strtof(need(), nullptr);
        else if (a == "--cfg")         cfg.cfg_scale = std::strtof(need(), nullptr);
        else if (a == "--device") {
            std::string d = need();
            if (d == "auto") cfg.backend = yue2::BackendPreference::AUTO;
            else if (d == "npu" || d == "htp") cfg.backend = yue2::BackendPreference::NPU;
            else if (d == "gpu" || d == "vulkan" || d == "cuda") cfg.backend = yue2::BackendPreference::GPU;
            else if (d == "cpu") cfg.backend = yue2::BackendPreference::CPU;
            else { std::fprintf(stderr, "Unknown --device: %s\n", d.c_str()); return 1; }
        }
        else if (a == "--kv") {
            std::string k = need();
            if (k == "auto") cfg.kv_type = yue2::KvType::AUTO;
            else if (k == "q8_0") cfg.kv_type = yue2::KvType::Q8_0;
            else if (k == "f16") cfg.kv_type = yue2::KvType::F16;
            else { std::fprintf(stderr, "Unknown --kv: %s\n", k.c_str()); return 1; }
        }
        else if (a == "--threads")     cfg.n_threads = std::atoi(need());
        else if (a == "--out" || a == "-o") cfg.output_wav_path = need();
        else if (a == "--dump-dir")    cfg.dump_dir = need();
        else if (a == "--codes")       cfg.semantic_codes_override = parse_csv_ints(need());
        else if (a == "--stop-after-kv") cfg.stop_after_kv = true;
        else if (a == "--no-direct-kv") cfg.disable_direct_kv = true;
        else if (a == "--skip-vae")    cfg.skip_vae = true;
        else if (a == "--vae-only")    vae_only_path = need();
        else if (a == "--vae-frames")  vae_only_frames = std::atoll(need());
        else if (a == "--vae-raw-out") vae_raw_out = true;
        else { std::fprintf(stderr, "Unknown argument: %s\n", a.c_str()); return 1; }
    }

    if (!vae_only_path.empty()) {
        if (cfg.vae_model_path.empty() || vae_only_frames <= 0) {
            std::fprintf(stderr, "--vae-only requires --vae and --vae-frames\n");
            return 1;
        }
        bool ok = yue2::run_vae_decode_file(cfg.vae_model_path, vae_only_path, 64, vae_only_frames, cfg.output_wav_path, cfg.backend, cfg.n_threads, vae_raw_out);
        return ok ? 0 : 1;
    }

    int last_stage = -1;
    auto cb = [&](const yue2::ProgressInfo & pi) -> bool {
        if (static_cast<int>(pi.stage) != last_stage || pi.total > 0) {
            std::fprintf(stderr, "\r[%6.1fs] %-34s %4d/%-4d %6.1f tok/s [%s]   ",
                pi.elapsed_sec, pi.message.c_str(), pi.current, pi.total, pi.tokens_per_sec, pi.active_backend.c_str());
            if (static_cast<int>(pi.stage) != last_stage) std::fprintf(stderr, "\n");
            last_stage = static_cast<int>(pi.stage);
            std::fflush(stderr);
        }
        return true;
    };

    auto res = yue2::generate_music(cfg, cb);
    std::fprintf(stderr, "\n");
    if (!res.ok) {
        std::fprintf(stderr, "ERROR: %s\n", res.error.c_str());
        return 1;
    }
    if (!res.abc_text.empty()) {
        std::printf("--- ABC Score (%zu chars) ---\n%.400s%s\n",
                    res.abc_text.size(), res.abc_text.c_str(), res.abc_text.size() > 400 ? "..." : "");
    }
    std::printf("=== YuE2 Done ===\n");
    std::printf("Output:    %s (%.2fs @ %d Hz stereo)\n", res.output_wav_path.c_str(), res.audio_duration_sec, res.sample_rate);
    std::printf("Backends:  AR=%s  NAR=%s  VAE=%s\n", res.active_backend_ar.c_str(), res.active_backend_nar.c_str(), res.active_backend_vae.c_str());
    std::printf("Tokens:    %d semantic (%.2f tok/s)\n", res.num_semantic_tokens, res.time_semantic_s > 0 ? res.num_semantic_tokens / res.time_semantic_s : 0.0);
    std::printf("Timings:   ar_load=%.2fs abc=%.2fs sem=%.2fs cond=%.2fs nar_load=%.2fs nar=%.2fs vae_load=%.2fs vae=%.2fs total=%.2fs\n",
                res.time_ar_load_s, res.time_abc_s, res.time_semantic_s, res.time_cond_s,
                res.time_nar_load_s, res.time_nar_s, res.time_vae_load_s, res.time_vae_s, res.time_total_s);
    std::printf("Peak RSS:  %.1f MiB\n", res.peak_rss_mb);
    return 0;
}
