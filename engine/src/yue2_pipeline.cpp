#include "yue2_common.h"

namespace yue2 {

GenerateResult generate_music(const GenerateConfig & cfg, ProgressCallback cb) {
    const double t_all = now_sec();
    GenerateResult res;
    res.output_wav_path = cfg.output_wav_path;
    res.sample_rate = static_cast<int>(YUE2_SAMPLE_RATE);
    res.channels = 2;

    if (cfg.ar_model_path.empty()) {
        res.error = "ar_model_path is empty";
        return res;
    }

    // Stage 1: AR (loads AR -> ABC/Semantic -> extracts KV -> unloads AR completely)
    ConditioningKV kv;
    std::string abc;
    int num_sem = 0;
    std::string be_ar;
    if (!run_ar_stage(cfg, kv, abc, num_sem, be_ar, res, cb)) {
        res.peak_rss_mb = get_peak_rss_mb();
        res.time_total_s = now_sec() - t_all;
        return res;
    }
    res.abc_text = abc;
    res.audio_duration_sec = static_cast<float>(num_sem) / static_cast<float>(YUE2_FPS);

    if (cfg.stop_after_kv) {
        res.ok = true;
        res.peak_rss_mb = get_peak_rss_mb();
        res.time_total_s = now_sec() - t_all;
        return res;
    }

    if (cfg.nar_model_path.empty()) {
        res.error = "nar_model_path is empty";
        return res;
    }

    // Stage 2: NAR Flow-Matching DiT (loads NAR -> ODE loop -> unloads NAR)
    std::vector<float> latents_c_t;
    std::string be_nar;
    if (!run_nar_stage(cfg, kv, latents_c_t, be_nar, res, cb)) {
        res.peak_rss_mb = get_peak_rss_mb();
        res.time_total_s = now_sec() - t_all;
        return res;
    }

    // Explicitly free conditioning KV cache before loading Audio VAE
    kv = ConditioningKV{};

    if (cfg.skip_vae) {
        res.ok = true;
        res.peak_rss_mb = get_peak_rss_mb();
        res.time_total_s = now_sec() - t_all;
        return res;
    }

    if (cfg.vae_model_path.empty() || cfg.output_wav_path.empty()) {
        res.error = "vae_model_path or output_wav_path is empty";
        return res;
    }

    // Stage 3: Audio Oobleck VAE Decoder (loads VAE -> overlap-add decode -> unloads VAE)
    std::vector<float> stereo_l, stereo_r;
    std::string be_vae;
    if (!run_vae_stage(cfg, latents_c_t.data(), num_sem, stereo_l, stereo_r, be_vae, res, cb)) {
        res.peak_rss_mb = get_peak_rss_mb();
        res.time_total_s = now_sec() - t_all;
        return res;
    }

    if (cb) {
        ProgressInfo pi;
        pi.stage = Stage::WRITING_WAV;
        pi.elapsed_sec = static_cast<float>(now_sec() - t_all);
        pi.message = "Writing WAV file...";
        if (!cb(pi)) {
            res.cancelled = true;
            return res;
        }
    }

    if (!write_wav_stereo_pcm16(cfg.output_wav_path, stereo_l.data(), stereo_r.data(), stereo_l.size(), static_cast<int>(YUE2_SAMPLE_RATE))) {
        res.error = "Failed to write WAV file: " + cfg.output_wav_path;
        return res;
    }

    res.ok = true;
    res.peak_rss_mb = get_peak_rss_mb();
    res.time_total_s = now_sec() - t_all;

    if (cb) {
        ProgressInfo pi;
        pi.stage = Stage::DONE;
        pi.elapsed_sec = static_cast<float>(res.time_total_s);
        pi.active_backend = be_nar.empty() ? be_ar : be_nar;
        pi.message = "Done";
        cb(pi);
    }
    return res;
}

} // namespace yue2
