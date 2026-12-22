#include "yue2_common.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <memory>
#include <random>
#include <vector>

namespace yue2 {

namespace {

// Exact port of comfy.ldm.modules.diffusionmodules.util.timestep_embedding(t, 256, max_period=10000)
static void compute_timestep_embedding(float t, int dim, std::vector<float> & out) {
    const int half = dim / 2;
    out.resize(dim);
    const float log_mp = std::log(10000.0f);
    for (int i = 0; i < half; ++i) {
        float freq = std::exp(-log_mp * static_cast<float>(i) / static_cast<float>(half));
        float arg = t * freq;
        out[i]        = std::cos(arg);
        out[half + i] = std::sin(arg);
    }
}

// sgm_uniform schedule matching ComfyUI for ModelSamplingDiscreteFlow(shift=1.0, multiplier=1.0)
static std::vector<float> make_sgm_uniform_sigmas(int steps) {
    std::vector<float> sigmas;
    sigmas.reserve(steps + 1);
    const float s_max = 1.0f;
    const float s_min = 0.001f;
    for (int i = 0; i < steps; ++i) {
        float frac = static_cast<float>(i) / static_cast<float>(steps);
        sigmas.push_back(s_max + frac * (s_min - s_max));
    }
    sigmas.push_back(0.0f);
    return sigmas;
}

struct NarModel {
    GgufWeights w;
    int64_t n_layers   = YUE2_NUM_LAYERS;
    int64_t n_embd     = YUE2_HIDDEN_SIZE;
    int64_t n_heads    = YUE2_NUM_HEADS;
    int64_t n_kv_heads = YUE2_NUM_KV_HEADS;
    int64_t head_dim   = YUE2_HEAD_DIM;
    float   rms_eps    = YUE2_RMS_EPS;
    float   rope_theta = YUE2_ROPE_THETA;

    ggml_tensor * latent_pos_pe = nullptr;
    ggml_tensor * vae2llm_w = nullptr;
    ggml_tensor * vae2llm_b = nullptr;
    ggml_tensor * llm2vae_w = nullptr;
    ggml_tensor * llm2vae_b = nullptr;
    ggml_tensor * time_0_w  = nullptr;
    ggml_tensor * time_0_b  = nullptr;
    ggml_tensor * time_2_w  = nullptr;
    ggml_tensor * time_2_b  = nullptr;
    ggml_tensor * output_norm = nullptr;
    std::vector<Qwen3LayerWeights> layers;

    bool load(const std::string & path, ggml_backend_dev_t dev, ggml_backend_t cpu, std::string & err) {
        if (!w.load(path, dev, cpu, err)) return false;
        n_layers   = w.get_i64_kv("yue2_nar.block_count", YUE2_NUM_LAYERS);
        n_embd     = w.get_i64_kv("yue2_nar.embedding_length", YUE2_HIDDEN_SIZE);
        n_heads    = w.get_i64_kv("yue2_nar.attention.head_count", YUE2_NUM_HEADS);
        n_kv_heads = w.get_i64_kv("yue2_nar.attention.head_count_kv", YUE2_NUM_KV_HEADS);
        head_dim   = w.get_i64_kv("yue2_nar.attention.key_length", YUE2_HEAD_DIM);
        rms_eps    = w.get_f32_kv("yue2_nar.attention.layer_norm_rms_epsilon", YUE2_RMS_EPS);
        rope_theta = w.get_f32_kv("yue2_nar.rope.freq_base", YUE2_ROPE_THETA);

        latent_pos_pe = w.get("latent_pos_embed.pe");
        vae2llm_w     = w.get("vae2llm.weight");
        vae2llm_b     = w.get("vae2llm.bias");
        llm2vae_w     = w.get("llm2vae.weight");
        llm2vae_b     = w.get("llm2vae.bias");
        time_0_w      = w.get("time_embedder.0.weight");
        time_0_b      = w.get("time_embedder.0.bias");
        time_2_w      = w.get("time_embedder.2.weight");
        time_2_b      = w.get("time_embedder.2.bias");
        output_norm   = w.get("output_norm.weight");

        layers.resize(n_layers);
        for (int64_t i = 0; i < n_layers; ++i) {
            std::string p = "blk." + std::to_string(i) + ".";
            layers[i].attn_norm   = w.get(p + "attn_norm.weight");
            layers[i].attn_q      = w.get(p + "attn_q.weight");
            layers[i].attn_k      = w.get(p + "attn_k.weight");
            layers[i].attn_v      = w.get(p + "attn_v.weight");
            layers[i].attn_q_norm = w.get(p + "attn_q_norm.weight");
            layers[i].attn_k_norm = w.get(p + "attn_k_norm.weight");
            layers[i].attn_output = w.get(p + "attn_output.weight");
            layers[i].ffn_norm    = w.get(p + "ffn_norm.weight");
            layers[i].ffn_gate    = w.get(p + "ffn_gate.weight");
            layers[i].ffn_up      = w.get(p + "ffn_up.weight");
            layers[i].ffn_down    = w.get(p + "ffn_down.weight");
            if (!layers[i].attn_q || !layers[i].ffn_down) {
                err = "Missing NAR layer tensor at layer " + std::to_string(i);
                return false;
            }
        }
        return latent_pos_pe && vae2llm_w && llm2vae_w && time_0_w && time_2_w && output_norm;
    }
};

// Reusable per-chunk runner: builds, allocates, and uploads static inputs (pos + 28-layer AR prefix KV) ONCE,
// so each ODE step only updates inp_x and inp_t!
struct NarChunkRunner {
    int64_t start = 0;
    int64_t end = 0;
    int64_t n_frames = 0;
    int64_t len = 0;

    std::vector<uint8_t> meta;
    ggml_context * gctx = nullptr;
    ggml_cgraph * gf = nullptr;
    ggml_backend_sched_t sched = nullptr;

    ggml_tensor * inp_x = nullptr;
    ggml_tensor * inp_t = nullptr;
    ggml_tensor * inp_pos = nullptr;
    ggml_tensor * out_mid = nullptr;
    std::vector<ggml_tensor *> pk;
    std::vector<ggml_tensor *> pv;
    std::vector<float> x_pad; // reused across ODE steps (zero alloc)

    bool init(const NarModel & m, BackendSelection & sel, const ConditioningChunk & ch, std::string & err) {
        start = ch.start;
        end = ch.end;
        n_frames = ch.end - ch.start;
        const int64_t ar_len = ch.ar_len;
        len = n_frames + 2; // 1 zero pad frame left + 1 zero pad frame right

        sched = ggml_backend_sched_new(
            sel.backends.data(), sel.bufts.data(), static_cast<int>(sel.backends.size()), 8192, false, true);

        const size_t meta_size = ggml_tensor_overhead() * 4096 + ggml_graph_overhead_custom(8192, false);
        meta.resize(meta_size);
        ggml_init_params gparams{ meta_size, meta.data(), true };
        gctx = ggml_init(gparams);
        gf = ggml_new_graph_custom(gctx, 8192, false);

        inp_x = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, YUE2_LATENT_DIM, len);
        ggml_set_input(inp_x);
        inp_t = ggml_new_tensor_1d(gctx, GGML_TYPE_F32, YUE2_TIME_EMBED_DIM);
        ggml_set_input(inp_t);
        inp_pos = ggml_new_tensor_1d(gctx, GGML_TYPE_I32, len);
        ggml_set_input(inp_pos);

        pk.resize(m.n_layers);
        pv.resize(m.n_layers);
        for (int64_t il = 0; il < m.n_layers; ++il) {
            pk[il] = ggml_new_tensor_3d(gctx, GGML_TYPE_F16, m.head_dim, ar_len, m.n_kv_heads);
            pv[il] = ggml_new_tensor_3d(gctx, GGML_TYPE_F16, m.head_dim, ar_len, m.n_kv_heads);
            ggml_set_input(pk[il]);
            ggml_set_input(pv[il]);
        }

        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(m.head_dim));

        // time_embedder: Linear(256->2048) + SiLU + Linear(2048->2048)
        ggml_tensor * t_h = build_linear_bias(gctx, inp_t, m.time_0_w, m.time_0_b);
        t_h = ggml_silu(gctx, t_h);
        t_h = build_linear_bias(gctx, t_h, m.time_2_w, m.time_2_b); // [n_embd]

        // state = vae2llm(padded_x) + time_emb + latent_pos_embed.pe[:len]
        // Use ggml_cpy (native HTP_OP_CPY) instead of ggml_cast so Hexagon keeps the graph unsplit!
        ggml_tensor * pe_view = ggml_view_2d(gctx, m.latent_pos_pe, m.n_embd, len, m.latent_pos_pe->nb[1], 0);
        ggml_tensor * pe_slice = ggml_cpy(gctx, pe_view, ggml_new_tensor_2d(gctx, GGML_TYPE_F32, m.n_embd, len));
        ggml_tensor * state = build_linear_bias(gctx, inp_x, m.vae2llm_w, m.vae2llm_b); // [n_embd, len]
        state = ggml_add(gctx, state, t_h);
        state = ggml_add(gctx, state, pe_slice);

        for (int64_t il = 0; il < m.n_layers; ++il) {
            const auto & lw = m.layers[il];
            ggml_tensor * res_t = state;
            ggml_tensor * xn = build_rms_norm(gctx, state, lw.attn_norm, m.rms_eps);

            ggml_tensor * q = ggml_mul_mat(gctx, lw.attn_q, xn);
            ggml_tensor * k = ggml_mul_mat(gctx, lw.attn_k, xn);
            ggml_tensor * v = ggml_mul_mat(gctx, lw.attn_v, xn);

            q = ggml_reshape_3d(gctx, q, m.head_dim, m.n_heads, len);
            k = ggml_reshape_3d(gctx, k, m.head_dim, m.n_kv_heads, len);
            v = ggml_reshape_3d(gctx, v, m.head_dim, m.n_kv_heads, len);

            q = build_rms_norm(gctx, q, lw.attn_q_norm, m.rms_eps);
            k = build_rms_norm(gctx, k, lw.attn_k_norm, m.rms_eps);

            q = ggml_rope_ext(gctx, q, inp_pos, nullptr, static_cast<int>(m.head_dim), GGML_ROPE_TYPE_NEOX, 0, m.rope_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
            k = ggml_rope_ext(gctx, k, inp_pos, nullptr, static_cast<int>(m.head_dim), GGML_ROPE_TYPE_NEOX, 0, m.rope_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);

            ggml_tensor * q_fa = ggml_cont(gctx, ggml_permute(gctx, q, 0, 2, 1, 3)); // [D, len, H]
            // Use ggml_cpy (native HTP_OP_CPY) F32->F16 instead of ggml_cast
            ggml_tensor * k_fa = ggml_cpy(gctx, ggml_permute(gctx, k, 0, 2, 1, 3),
                                          ggml_new_tensor_3d(gctx, GGML_TYPE_F16, m.head_dim, len, m.n_kv_heads));
            ggml_tensor * v_fa = ggml_cpy(gctx, ggml_permute(gctx, v, 0, 2, 1, 3),
                                          ggml_new_tensor_3d(gctx, GGML_TYPE_F16, m.head_dim, len, m.n_kv_heads));

            // Concatenate prefix_K/V + acoustic K/V along dim=1 (sequence)
            ggml_tensor * k_all = ggml_concat(gctx, pk[il], k_fa, 1);
            ggml_tensor * v_all = ggml_concat(gctx, pv[il], v_fa, 1);

            // Bidirectional attention (mask = nullptr)
            ggml_tensor * attn = ggml_flash_attn_ext(gctx, q_fa, k_all, v_all, nullptr, attn_scale, 0.0f, 0.0f);
            attn = ggml_reshape_2d(gctx, attn, m.head_dim * m.n_heads, len);
            attn = ggml_mul_mat(gctx, lw.attn_output, attn);
            ggml_tensor * ffn_in = ggml_add(gctx, attn, res_t);

            ggml_tensor * fn = build_rms_norm(gctx, ffn_in, lw.ffn_norm, m.rms_eps);
            ggml_tensor * gate = ggml_mul_mat(gctx, lw.ffn_gate, fn);
            ggml_tensor * up   = ggml_mul_mat(gctx, lw.ffn_up, fn);
            ggml_tensor * act  = ggml_swiglu_split(gctx, gate, up);
            ggml_tensor * ffn_out = ggml_mul_mat(gctx, lw.ffn_down, act);
            state = ggml_add(gctx, ffn_out, ffn_in);
        }

        state = build_rms_norm(gctx, state, m.output_norm, m.rms_eps);
        ggml_tensor * out_full = build_linear_bias(gctx, state, m.llm2vae_w, m.llm2vae_b); // [64, len]
        // Strip boundary pad frames [1:-1]
        out_mid = ggml_cont(gctx, ggml_view_2d(gctx, out_full, YUE2_LATENT_DIM, n_frames, out_full->nb[1], out_full->nb[1]));
        ggml_set_output(out_mid);
        ggml_build_forward_expand(gf, out_mid);

        if (!ggml_backend_sched_alloc_graph(sched, gf)) {
            err = "Failed to allocate NAR compute graph.";
            return false;
        }

        const int n_splits = ggml_backend_sched_get_n_splits(sched);
        YUE2_LOGI("[yue2] NAR graph: primary=%s ar_len=%lld n_frames=%lld splits=%d",
                  sel.primary_name.c_str(), static_cast<long long>(ar_len),
                  static_cast<long long>(n_frames), n_splits);

        // Upload static inputs (positions + 28-layer AR prefix KV cache) ONCE for all ODE steps!
        std::vector<int32_t> pos(len);
        for (int64_t j = 0; j < len; ++j) pos[j] = static_cast<int32_t>(ar_len + j);
        ggml_backend_tensor_set(inp_pos, pos.data(), 0, len * sizeof(int32_t));

        for (int64_t il = 0; il < m.n_layers; ++il) {
            const size_t nbytes = ch.keys[il].size() * sizeof(uint16_t);
            ggml_backend_tensor_set(pk[il], ch.keys[il].data(), 0, nbytes);
            ggml_backend_tensor_set(pv[il], ch.values[il].data(), 0, nbytes);
        }
        x_pad.assign(static_cast<size_t>(len * YUE2_LATENT_DIM), 0.0f);
        return true;
    }

    bool run_step(const std::vector<float> & x_frame_major, const float * t_emb, size_t t_emb_count,
                  std::vector<float> & out_v_frame_major, std::string & err) {
        std::memcpy(x_pad.data() + YUE2_LATENT_DIM,
                    x_frame_major.data() + start * YUE2_LATENT_DIM,
                    static_cast<size_t>(n_frames * YUE2_LATENT_DIM) * sizeof(float));
        ggml_backend_tensor_set(inp_x, x_pad.data(), 0, x_pad.size() * sizeof(float));
        ggml_backend_tensor_set(inp_t, t_emb, 0, t_emb_count * sizeof(float));

        if (ggml_backend_sched_graph_compute(sched, gf) != GGML_STATUS_SUCCESS) {
            err = "NAR graph compute failed.";
            return false;
        }
        ggml_backend_tensor_get(out_mid,
                                out_v_frame_major.data() + start * YUE2_LATENT_DIM,
                                0,
                                n_frames * YUE2_LATENT_DIM * sizeof(float));
        return true;
    }

    void release() {
        if (sched) {
            ggml_backend_sched_free(sched);
            sched = nullptr;
        }
        if (gctx) {
            ggml_free(gctx);
            gctx = nullptr;
        }
        gf = nullptr;
        meta.clear();
    }

    ~NarChunkRunner() { release(); }
};

static bool nar_forward_cached(
    std::vector<std::unique_ptr<NarChunkRunner>> & runners,
    int64_t total_frames,
    const std::vector<float> & x_frame_major,
    float sigma,
    std::vector<float> & out_v_frame_major,
    std::vector<float> & t_emb_scratch,
    std::string & err) {

    const size_t need = static_cast<size_t>(total_frames * YUE2_LATENT_DIM);
    if (out_v_frame_major.size() != need) {
        out_v_frame_major.resize(need);
    }
    compute_timestep_embedding(sigma, static_cast<int>(YUE2_TIME_EMBED_DIM), t_emb_scratch);

    for (auto & r : runners) {
        if (!r->run_step(x_frame_major, t_emb_scratch.data(), t_emb_scratch.size(), out_v_frame_major, err)) return false;
    }
    return true;
}

} // namespace

bool run_nar_stage(
    const GenerateConfig & cfg,
    const ConditioningKV & kv,
    std::vector<float> & out_latents_c_t, // [64, frames] channel-major for VAE
    std::string & out_backend,
    GenerateResult & res,
    ProgressCallback & cb) {

    const double t0 = now_sec();
    if (cb) {
        ProgressInfo pi;
        pi.stage = Stage::LOADING_NAR;
        pi.message = "Loading NAR acoustic model...";
        if (!cb(pi)) { res.cancelled = true; return false; }
    }

    BackendSelection sel = create_backend_selection(cfg.backend, cfg.n_threads);
    if (sel.backends.empty()) {
        res.error = "No GGML backend available for NAR.";
        return false;
    }
    out_backend = sel.primary_name;
    res.active_backend_nar = out_backend;

    NarModel model;
    std::string err;
    if (!model.load(cfg.nar_model_path, sel.primary_dev, sel.backends.back(), err)) {
        res.error = err;
        sel.release();
        return false;
    }
    res.time_nar_load_s = now_sec() - t0;

    // Pre-build & pre-allocate one reusable graph per chunk (uploads AR KV cache ONCE!)
    std::vector<std::unique_ptr<NarChunkRunner>> runners;
    runners.reserve(kv.chunks.size());
    for (const auto & ch : kv.chunks) {
        auto r = std::make_unique<NarChunkRunner>();
        if (!r->init(model, sel, ch, err)) {
            res.error = err;
            runners.clear();
            model.w.free();
            sel.release();
            return false;
        }
        runners.push_back(std::move(r));
    }

    const int64_t frames = kv.total_frames;
    const int64_t total_elems = frames * YUE2_LATENT_DIM;

    // Optional single-step velocity parity check (dump_dir set and noise file exists)
    if (!cfg.dump_dir.empty()) {
        std::vector<float> test_x_c_t;
        if (read_raw_f32(cfg.dump_dir + "/nar_x_input.f32", test_x_c_t) &&
            static_cast<int64_t>(test_x_c_t.size()) == total_elems) {
            std::vector<float> x_fm(total_elems);
            for (int64_t c = 0; c < YUE2_LATENT_DIM; ++c)
                for (int64_t t = 0; t < frames; ++t)
                    x_fm[t * YUE2_LATENT_DIM + c] = test_x_c_t[c * frames + t];
            std::vector<float> v_fm(total_elems), t_emb_tmp;
            if (nar_forward_cached(runners, frames, x_fm, 0.5f, v_fm, t_emb_tmp, err)) {
                std::vector<float> v_ct(total_elems);
                for (int64_t t = 0; t < frames; ++t)
                    for (int64_t c = 0; c < YUE2_LATENT_DIM; ++c)
                        v_ct[c * frames + t] = v_fm[t * YUE2_LATENT_DIM + c];
                write_raw_f32(cfg.dump_dir + "/nar_v_out.f32", v_ct.data(), v_ct.size());
            }
        }
    }

    // Initialize x ~ N(0, I)
    std::mt19937_64 rng(cfg.seed);
    std::normal_distribution<float> ndist(0.0f, 1.0f);
    std::vector<float> x(total_elems);
    for (int64_t i = 0; i < total_elems; ++i) x[i] = ndist(rng);

    const auto sigmas = make_sgm_uniform_sigmas(std::max(1, cfg.steps));
    const int n_steps = static_cast<int>(sigmas.size()) - 1;
    std::vector<float> v(total_elems), t_emb_scratch(YUE2_TIME_EMBED_DIM);
    std::vector<float> x_mid, v_mid, v_prev;
    if (cfg.sampler == SamplerType::DPM2) {
        x_mid.resize(total_elems);
        v_mid.resize(total_elems);
    } else if (cfg.sampler == SamplerType::DPM2M) {
        v_prev.resize(total_elems);
    }
    bool has_prev = false;
    float dt_prev = 0.0f;

    const double t_diff = now_sec();
    for (int i = 0; i < n_steps; ++i) {
        const float sigma = sigmas[i];
        const float sigma_next = sigmas[i + 1];

        if (cb) {
            ProgressInfo pi;
            pi.stage = Stage::DIFFUSION;
            pi.current = i + 1;
            pi.total = n_steps;
            pi.elapsed_sec = static_cast<float>(now_sec() - t0);
            pi.active_backend = out_backend;
            pi.message = "Diffusion step " + std::to_string(i + 1) + "/" + std::to_string(n_steps);
            if (!cb(pi)) {
                runners.clear();
                model.w.free();
                sel.release();
                res.cancelled = true;
                return false;
            }
        }

        if (!nar_forward_cached(runners, frames, x, sigma, v, t_emb_scratch, err)) {
            res.error = err;
            runners.clear();
            model.w.free();
            sel.release();
            return false;
        }

        if (cfg.sampler == SamplerType::DPM2 && sigma_next > 0.0f) {
            // Second-order midpoint solver matching ComfyUI sample_dpm_2 for Flow Matching (2 NFE/step)
            const float sigma_mid = std::sqrt(sigma * sigma_next);
            const float dt_mid = sigma_mid - sigma;
            const float dt = sigma_next - sigma;
            for (int64_t j = 0; j < total_elems; ++j) {
                x_mid[j] = x[j] + dt_mid * v[j];
            }
            if (!nar_forward_cached(runners, frames, x_mid, sigma_mid, v_mid, t_emb_scratch, err)) {
                res.error = err;
                runners.clear();
                model.w.free();
                sel.release();
                return false;
            }
            for (int64_t j = 0; j < total_elems; ++j) {
                x[j] += dt * v_mid[j];
            }
        } else if (cfg.sampler == SamplerType::DPM2M) {
            // Second-order multistep Adams-Bashforth flow solver (1 NFE/step)
            const float dt = sigma_next - sigma;
            if (!has_prev || std::abs(dt_prev) < 1e-8f) {
                for (int64_t j = 0; j < total_elems; ++j) {
                    x[j] += dt * v[j];
                }
            } else {
                const float r = dt / (2.0f * dt_prev);
                const float c0 = 1.0f + r;
                const float c1 = -r;
                for (int64_t j = 0; j < total_elems; ++j) {
                    x[j] += dt * (c0 * v[j] + c1 * v_prev[j]);
                }
            }
            v_prev.swap(v);
            dt_prev = dt;
            has_prev = true;
        } else {
            // Euler step: x += (sigma_next - sigma) * v
            const float dt = sigma_next - sigma;
            for (int64_t j = 0; j < total_elems; ++j) {
                x[j] += dt * v[j];
            }
        }
    }
    res.time_nar_s = now_sec() - t_diff;

    runners.clear();
    model.w.free();
    sel.release();

    // Transpose [frames, 64] -> [64, frames] for Oobleck VAE
    out_latents_c_t.resize(total_elems);
    for (int64_t t = 0; t < frames; ++t) {
        for (int64_t c = 0; c < YUE2_LATENT_DIM; ++c) {
            out_latents_c_t[c * frames + t] = x[t * YUE2_LATENT_DIM + c];
        }
    }

    if (!cfg.dump_dir.empty()) {
        write_raw_f32(cfg.dump_dir + "/nar_latents.f32", out_latents_c_t.data(), out_latents_c_t.size());
    }
    return true;
}

} // namespace yue2
