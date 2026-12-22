#include "yue2_common.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#if defined(__linux__) || defined(__ANDROID__)
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace yue2 {

namespace {

static constexpr int kVaeStrides[6]   = {6, 5, 4, 4, 2, 2};
static constexpr int kVaeDilations[3] = {1, 3, 9};

// Pre-prepared VAE weights stored in device buffer as non-view 2D F16 tensors
// (GGML_BACKEND_BUFFER_USAGE_WEIGHTS) so Hexagon HTP tiles them for HMX mul_mat:
// - ct_w[b]: polyphase-reordered ConvTranspose1d weights [IC, 2*S*OC] F16
// - conv_w2d[name]: reshaped Conv1d weights [K*IC, OC] F16 (used as src0)
struct VaePreparedWeights {
    ggml_context * ctx = nullptr;
    ggml_backend_buffer_t buf = nullptr;
    ggml_tensor * ct_w[6] = {};
    int ct_oc[6] = {};
    int ct_k[6]  = {};
    std::unordered_map<std::string, ggml_tensor *> conv_w2d;

    static bool convert_raw_to_f16(const ggml_tensor * wt, const uint8_t * raw, size_t nbytes, std::vector<ggml_fp16_t> & out, std::string & err) {
        const size_t n_elems = static_cast<size_t>(ggml_nelements(wt));
        if (nbytes < ggml_nbytes(wt)) {
            err = "Truncated VAE weight data for " + std::string(wt->name);
            return false;
        }
        out.resize(n_elems);
        if (wt->type == GGML_TYPE_F16) {
            std::memcpy(out.data(), raw, n_elems * sizeof(ggml_fp16_t));
            return true;
        }
        if (wt->type == GGML_TYPE_F32) {
            ggml_fp32_to_fp16_row(reinterpret_cast<const float *>(raw), out.data(), static_cast<int64_t>(n_elems));
            return true;
        }
        err = "Unsupported VAE weight type for " + std::string(wt->name);
        return false;
    }

    static bool read_as_f16(ggml_tensor * wt, std::vector<ggml_fp16_t> & out, std::string & err) {
        std::vector<uint8_t> raw(ggml_nbytes(wt));
        ggml_backend_tensor_get(wt, raw.data(), 0, raw.size());
        return convert_raw_to_f16(wt, raw.data(), raw.size(), out, err);
    }

    bool build_from_file(const std::string & vae_path, ggml_backend_dev_t dev, ggml_backend_t fallback_cpu,
                         std::vector<std::string> & out_skip_names, std::string & err) {
        free();
        out_skip_names.clear();

        ggml_context * fctx = nullptr;
        gguf_init_params gparams{};
        gparams.no_alloc = true;
        gparams.ctx = &fctx;
        gguf_context * gctx = gguf_init_from_file(vae_path.c_str(), gparams);
        if (!gctx || !fctx) {
            err = "Failed to open VAE GGUF for prepared weights: " + vae_path;
            return false;
        }

        const size_t data_offset = gguf_get_data_offset(gctx);
        const int64_t n_tensors = gguf_get_n_tensors(gctx);
        std::unordered_map<std::string, int64_t> tidx;
        tidx.reserve(static_cast<size_t>(n_tensors));
        for (int64_t i = 0; i < n_tensors; ++i) {
            tidx[gguf_get_tensor_name(gctx, i)] = i;
        }

        auto cleanup_file = [&](int fd, void * mapped, size_t file_size) {
#if defined(__linux__) || defined(__ANDROID__)
            if (mapped && mapped != MAP_FAILED) ::munmap(mapped, file_size);
            if (fd >= 0) ::close(fd);
#endif
            ggml_free(fctx);
            gguf_free(gctx);
        };

        int fd = -1;
        void * mapped = nullptr;
        size_t file_size = 0;
        std::ifstream fin;
        std::vector<uint8_t> staging;

#if defined(__linux__) || defined(__ANDROID__)
        fd = ::open(vae_path.c_str(), O_RDONLY);
        if (fd >= 0) {
            struct stat st {};
            if (::fstat(fd, &st) == 0 && st.st_size > 0) {
                file_size = static_cast<size_t>(st.st_size);
                mapped = ::mmap(nullptr, file_size, PROT_READ, MAP_PRIVATE, fd, 0);
                if (mapped != MAP_FAILED) {
                    ::madvise(mapped, file_size, MADV_SEQUENTIAL);
                } else {
                    mapped = nullptr;
                }
            }
        }
#endif
        if (!mapped) {
            fin.open(vae_path, std::ios::binary);
            if (!fin) {
                cleanup_file(fd, mapped, file_size);
                err = "Failed to read VAE GGUF: " + vae_path;
                return false;
            }
        }

        auto read_tensor_f16 = [&](const std::string & name, const ggml_tensor * & out_wt, std::vector<ggml_fp16_t> & out_f16) -> bool {
            auto it = tidx.find(name);
            if (it == tidx.end()) {
                err = "Missing VAE weight: " + name;
                return false;
            }
            const int64_t idx = it->second;
            ggml_tensor * wt = ggml_get_tensor(fctx, name.c_str());
            if (!wt) {
                err = "Missing VAE tensor meta: " + name;
                return false;
            }
            const size_t off = data_offset + gguf_get_tensor_offset(gctx, idx);
            const size_t nbytes = ggml_nbytes(wt);
            out_wt = wt;
            if (mapped) {
                if (off + nbytes > file_size) {
                    err = "Truncated VAE tensor: " + name;
                    return false;
                }
                return convert_raw_to_f16(wt, static_cast<const uint8_t *>(mapped) + off, nbytes, out_f16, err);
            }
            staging.resize(nbytes);
            fin.seekg(static_cast<std::streamoff>(off), std::ios::beg);
            fin.read(reinterpret_cast<char *>(staging.data()), static_cast<std::streamsize>(nbytes));
            if (!fin) {
                err = "Failed reading VAE tensor bytes: " + name;
                return false;
            }
            return convert_raw_to_f16(wt, staging.data(), nbytes, out_f16, err);
        };

        const size_t meta_sz = ggml_tensor_overhead() * 96;
        ctx = ggml_init({ meta_sz, nullptr, true });

        std::vector<std::pair<ggml_tensor *, std::vector<ggml_fp16_t>>> uploads;
        uploads.reserve(48);

        for (int b = 0; b < 6; ++b) {
            std::string name = "layers." + std::to_string(b + 1) + ".layers.1.weight";
            const ggml_tensor * wt = nullptr;
            std::vector<ggml_fp16_t> w_f16;
            if (!read_tensor_f16(name, wt, w_f16)) {
                cleanup_file(fd, mapped, file_size);
                free();
                return false;
            }
            const int64_t K  = wt->ne[0];
            const int64_t OC = wt->ne[1];
            const int64_t IC = wt->ne[2];
            const int64_t S  = kVaeStrides[b];
            if (K != 2 * S) {
                cleanup_file(fd, mapped, file_size);
                err = "Unexpected ConvTranspose1d kernel size for " + name;
                free();
                return false;
            }
            ct_oc[b] = static_cast<int>(OC);
            ct_k[b]  = static_cast<int>(K);

            std::vector<ggml_fp16_t> dst(static_cast<size_t>(IC * K * OC));
            for (int64_t ic = 0; ic < IC; ++ic) {
                for (int64_t oc = 0; oc < OC; ++oc) {
                    for (int64_t r = 0; r < S; ++r) {
                        const int64_t src0 = r + oc * K + ic * (OC * K);
                        const int64_t col0 = r + oc * S;
                        dst[ic + col0 * IC] = w_f16[src0];

                        const int64_t src1 = (S + r) + oc * K + ic * (OC * K);
                        const int64_t col1 = S * OC + r + oc * S;
                        dst[ic + col1 * IC] = w_f16[src1];
                    }
                }
            }
            ct_w[b] = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, IC, K * OC);
            ggml_set_name(ct_w[b], (name + ".poly").c_str());
            uploads.emplace_back(ct_w[b], std::move(dst));
            // Skip duplicate upload in GgufWeights::load
            out_skip_names.push_back(name);
        }

        std::vector<std::string> conv_names;
        conv_names.reserve(38);
        conv_names.emplace_back("layers.0.weight");
        for (int b = 0; b < 6; ++b) {
            const std::string bp = "layers." + std::to_string(b + 1) + ".layers.";
            for (int r = 0; r < 3; ++r) {
                const std::string rp = bp + std::to_string(r + 2) + ".layers.";
                conv_names.emplace_back(rp + "1.weight");
                const std::string k1_name = rp + "3.weight";
                conv_names.emplace_back(k1_name);
                // k=1 Conv1d never calls ggml_im2col, so skip duplicate 3D tensor in GgufWeights::load
                out_skip_names.push_back(k1_name);
            }
        }
        conv_names.emplace_back("layers.8.weight");

        for (const std::string & name : conv_names) {
            const ggml_tensor * wt = nullptr;
            std::vector<ggml_fp16_t> w_f16;
            if (!read_tensor_f16(name, wt, w_f16)) {
                cleanup_file(fd, mapped, file_size);
                free();
                return false;
            }
            const int64_t K  = wt->ne[0];
            const int64_t IC = wt->ne[1];
            const int64_t OC = wt->ne[2];
            ggml_tensor * w2d = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, K * IC, OC);
            ggml_set_name(w2d, (name + ".2d").c_str());
            conv_w2d[name] = w2d;
            uploads.emplace_back(w2d, std::move(w_f16));
        }

        cleanup_file(fd, mapped, file_size);

        ggml_backend_buffer_type_t buft = dev ? ggml_backend_dev_buffer_type(dev)
                                              : ggml_backend_cpu_buffer_type();
        if (!buft && fallback_cpu) {
            buft = ggml_backend_get_default_buffer_type(fallback_cpu);
        }
        buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
        if (!buf) {
            buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, ggml_backend_cpu_buffer_type());
        }
        if (!buf) {
            err = "Failed to allocate VAE prepared weight buffer";
            free();
            return false;
        }
        ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        for (const auto & item : uploads) {
            ggml_backend_tensor_set(item.first, item.second.data(), 0, item.second.size() * sizeof(ggml_fp16_t));
        }
        return true;
    }

    bool build(const GgufWeights & src, ggml_backend_dev_t dev, ggml_backend_t fallback_cpu, std::string & err) {
        free();
        const size_t meta_sz = ggml_tensor_overhead() * 96;
        ctx = ggml_init({ meta_sz, nullptr, true });

        std::vector<std::pair<ggml_tensor *, std::vector<ggml_fp16_t>>> uploads;
        uploads.reserve(48);

        for (int b = 0; b < 6; ++b) {
            std::string name = "layers." + std::to_string(b + 1) + ".layers.1.weight";
            ggml_tensor * wt = src.get(name);
            if (!wt) {
                err = "Missing VAE ConvTranspose1d weight: " + name;
                free();
                return false;
            }
            // Source GGML layout: [K, OC, IC] (matches PyTorch [IC, OC, K])
            const int64_t K  = wt->ne[0];
            const int64_t OC = wt->ne[1];
            const int64_t IC = wt->ne[2];
            const int64_t S  = kVaeStrides[b];
            if (K != 2 * S) {
                err = "Unexpected ConvTranspose1d kernel size for " + name;
                free();
                return false;
            }
            ct_oc[b] = static_cast<int>(OC);
            ct_k[b]  = static_cast<int>(K);

            std::vector<ggml_fp16_t> w_f16;
            if (!read_as_f16(wt, w_f16, err)) {
                free();
                return false;
            }

            // Polyphase transpose [K=2*S, OC, IC] -> [IC, 2*S*OC]:
            //   first half  (k = r,     r=0..S-1): col = r + oc * S
            //   second half (k = S + r, r=0..S-1): col = S * OC + r + oc * S
            std::vector<ggml_fp16_t> dst(static_cast<size_t>(IC * K * OC));
            for (int64_t ic = 0; ic < IC; ++ic) {
                for (int64_t oc = 0; oc < OC; ++oc) {
                    for (int64_t r = 0; r < S; ++r) {
                        const int64_t src0 = r + oc * K + ic * (OC * K);
                        const int64_t col0 = r + oc * S;
                        dst[ic + col0 * IC] = w_f16[src0];

                        const int64_t src1 = (S + r) + oc * K + ic * (OC * K);
                        const int64_t col1 = S * OC + r + oc * S;
                        dst[ic + col1 * IC] = w_f16[src1];
                    }
                }
            }
            ct_w[b] = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, IC, K * OC);
            ggml_set_name(ct_w[b], (name + ".poly").c_str());
            uploads.emplace_back(ct_w[b], std::move(dst));
        }

        // Collect all Conv1d weight names and create non-view 2D [K*IC, OC] F16 tensors.
        std::vector<std::string> conv_names;
        conv_names.reserve(38);
        conv_names.emplace_back("layers.0.weight");
        for (int b = 0; b < 6; ++b) {
            const std::string bp = "layers." + std::to_string(b + 1) + ".layers.";
            for (int r = 0; r < 3; ++r) {
                const std::string rp = bp + std::to_string(r + 2) + ".layers.";
                conv_names.emplace_back(rp + "1.weight");
                conv_names.emplace_back(rp + "3.weight");
            }
        }
        conv_names.emplace_back("layers.8.weight");

        for (const std::string & name : conv_names) {
            ggml_tensor * wt = src.get(name);
            if (!wt) {
                err = "Missing VAE Conv1d weight: " + name;
                free();
                return false;
            }
            const int64_t K  = wt->ne[0];
            const int64_t IC = wt->ne[1];
            const int64_t OC = wt->ne[2];

            std::vector<ggml_fp16_t> w_f16;
            if (!read_as_f16(wt, w_f16, err)) {
                free();
                return false;
            }
            ggml_tensor * w2d = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, K * IC, OC);
            ggml_set_name(w2d, (name + ".2d").c_str());
            conv_w2d[name] = w2d;
            uploads.emplace_back(w2d, std::move(w_f16));
        }

        ggml_backend_buffer_type_t buft = dev ? ggml_backend_dev_buffer_type(dev)
                                              : ggml_backend_cpu_buffer_type();
        if (!buft && fallback_cpu) {
            buft = ggml_backend_get_default_buffer_type(fallback_cpu);
        }
        buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
        if (!buf) {
            buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, ggml_backend_cpu_buffer_type());
        }
        if (!buf) {
            err = "Failed to allocate VAE prepared weight buffer";
            free();
            return false;
        }
        ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        for (const auto & item : uploads) {
            ggml_backend_tensor_set(item.first, item.second.data(), 0, item.second.size() * sizeof(ggml_fp16_t));
        }
        return true;
    }

    ggml_tensor * get_conv_w2d(const std::string & name) const {
        auto it = conv_w2d.find(name);
        return it == conv_w2d.end() ? nullptr : it->second;
    }

    void free() {
        conv_w2d.clear();
        if (buf) { ggml_backend_buffer_free(buf); buf = nullptr; }
        if (ctx) { ggml_free(ctx); ctx = nullptr; }
        for (int b = 0; b < 6; ++b) ct_w[b] = nullptr;
    }

    ~VaePreparedWeights() { free(); }
};

// SnakeBeta with pre-folded alpha_exp and inv_beta:
//   x + inv_beta * sin(x * alpha_exp)^2
// x has shape [T, C] in GGML; alpha_exp and inv_beta have shape [C].
static ggml_tensor * build_snake_beta(ggml_context * ctx, ggml_tensor * x, ggml_tensor * alpha_exp, ggml_tensor * inv_beta) {
    ggml_tensor * a  = ggml_reshape_2d(ctx, alpha_exp, 1, alpha_exp->ne[0]);
    ggml_tensor * ib = ggml_reshape_2d(ctx, inv_beta,  1, inv_beta->ne[0]);
    ggml_tensor * s  = ggml_sin(ctx, ggml_mul(ctx, x, a));
    ggml_tensor * s2 = ggml_sqr(ctx, s);
    return ggml_add(ctx, x, ggml_mul(ctx, s2, ib));
}

// SnakeBeta in [C, T] layout (zero reshape: 1D alpha_exp / inv_beta broadcast along dim 0 via ROW_BCAST)
static ggml_tensor * build_snake_beta_ct(ggml_context * ctx, ggml_tensor * x_ct, ggml_tensor * alpha_exp, ggml_tensor * inv_beta) {
    ggml_tensor * s  = ggml_sin(ctx, ggml_mul(ctx, x_ct, alpha_exp));
    ggml_tensor * s2 = ggml_sqr(ctx, s);
    return ggml_add(ctx, x_ct, ggml_mul(ctx, s2, inv_beta));
}

// Conv1d [T, IC] -> [OC, T_out] (skips trailing transpose for chained k=1 Conv1d in [C, T] layout)
static ggml_tensor * build_conv1d_to_ct(
    ggml_context * ctx,
    ggml_tensor * x,
    ggml_tensor * w_3d,
    ggml_tensor * w_2d,
    ggml_tensor * b,
    int p,
    int d) {

    ggml_tensor * im2col = ggml_im2col(ctx, w_3d, x, 1, 0, p, 0, d, 0, false, GGML_TYPE_F16);
    ggml_tensor * im2col_2d = ggml_reshape_2d(ctx, im2col, im2col->ne[0], im2col->ne[1] * im2col->ne[2]);
    ggml_tensor * yt = ggml_mul_mat(ctx, w_2d, im2col_2d); // [OC, T_out] F32
    if (b) {
        yt = ggml_add(ctx, yt, b);
    }
    return yt;
}

// Pointwise k=1 Conv1d [IC, T] -> [T, OC] (skips input transpose!)
static ggml_tensor * build_conv1d_k1_ct_to_tc(
    ggml_context * ctx,
    ggml_tensor * x_ct,
    ggml_tensor * w_2d,
    ggml_tensor * b) {

    ggml_tensor * yt = ggml_mul_mat(ctx, w_2d, x_ct); // [OC, T] F32
    if (b) {
        yt = ggml_add(ctx, yt, b);
    }
    return ggml_cont(ctx, ggml_transpose(ctx, yt)); // [T, OC] F32
}

// Conv1d matching PyTorch Conv1d(in_c, out_c, k, stride=1, padding=p, dilation=d)
// Always places the non-view 2D weight tensor w_2d ([K*IC, OC] F16) as src0 of mul_mat
// so Hexagon HTP can tile it for HMX acceleration.
static ggml_tensor * build_conv1d_bias(
    ggml_context * ctx,
    ggml_tensor * x,
    ggml_tensor * w_3d,
    ggml_tensor * w_2d,
    ggml_tensor * b,
    int p,
    int d) {

    ggml_tensor * yt = nullptr;
    if (w_3d->ne[0] == 1 && p == 0 && d == 1) {
        ggml_tensor * xt = ggml_cont(ctx, ggml_transpose(ctx, x)); // [IC, T]
        yt = ggml_mul_mat(ctx, w_2d, xt);                          // [OC, T] F32
    } else {
        ggml_tensor * im2col = ggml_im2col(ctx, w_3d, x, 1, 0, p, 0, d, 0, false, GGML_TYPE_F16);
        ggml_tensor * im2col_2d = ggml_reshape_2d(ctx, im2col, im2col->ne[0], im2col->ne[1] * im2col->ne[2]);
        yt = ggml_mul_mat(ctx, w_2d, im2col_2d);                   // [OC, T_out] F32
    }
    ggml_tensor * y = ggml_cont(ctx, ggml_transpose(ctx, yt));     // [T_out, OC] F32
    if (b) {
        y = ggml_add(ctx, y, ggml_reshape_2d(ctx, b, 1, b->ne[0]));
    }
    return y;
}

// Exact polyphase ConvTranspose1d (K = 2*S) using only HTP/Vulkan/CPU-native ops
// (eliminates ggml_col2im_1d):
// x: [T_in, IC], w_t: [IC, 2*S*OC] F16 polyphase-ordered, b: [OC]
static ggml_tensor * build_conv_t1d_bias_fast(
    ggml_context * ctx,
    ggml_tensor * x,
    ggml_tensor * w_t,
    ggml_tensor * b,
    int oc,
    int stride) {

    const int pad    = (stride + 1) / 2;
    const int left_b = stride - pad;
    const int64_t T_in  = x->ne[0];
    const int64_t T_out = T_in * stride;

    ggml_tensor * xt   = ggml_cont(ctx, ggml_transpose(ctx, x)); // [IC, T_in]
    ggml_tensor * cols = ggml_mul_mat(ctx, w_t, xt);             // [2*S*OC, T_in] F32

    const size_t s_nb1 = static_cast<size_t>(stride) * sizeof(float);
    const size_t s_nb2 = static_cast<size_t>(2 * stride * oc) * sizeof(float);
    const size_t b_off = static_cast<size_t>(stride * oc) * sizeof(float);

    ggml_tensor * A_view = ggml_view_3d(ctx, cols, stride, oc, T_in, s_nb1, s_nb2, 0);
    ggml_tensor * B_view = ggml_view_3d(ctx, cols, stride, oc, T_in, s_nb1, s_nb2, b_off);

    ggml_tensor * A_2d = ggml_reshape_2d(ctx, ggml_cont(ctx, ggml_permute(ctx, A_view, 0, 2, 1, 3)), T_out, oc);
    ggml_tensor * B_2d = ggml_reshape_2d(ctx, ggml_cont(ctx, ggml_permute(ctx, B_view, 0, 2, 1, 3)), T_out, oc);

    ggml_tensor * A_slice   = ggml_cont(ctx, ggml_view_2d(ctx, A_2d, T_out - pad, oc, A_2d->nb[1], static_cast<size_t>(pad) * sizeof(float)));
    ggml_tensor * A_aligned = ggml_pad_ext(ctx, A_slice, 0, pad, 0, 0, 0, 0, 0, 0);

    ggml_tensor * B_slice   = ggml_cont(ctx, ggml_view_2d(ctx, B_2d, T_out - left_b, oc, B_2d->nb[1], 0));
    ggml_tensor * B_aligned = ggml_pad_ext(ctx, B_slice, left_b, 0, 0, 0, 0, 0, 0, 0);

    ggml_tensor * y = ggml_add(ctx, A_aligned, B_aligned);
    if (b) {
        y = ggml_add(ctx, y, ggml_reshape_2d(ctx, b, 1, b->ne[0]));
    }
    return y;
}

// Reusable VAE chunk runner: avoids rebuilding & reallocating Vulkan graph for equal-length chunks.
struct VaeChunkRunner {
    int64_t t_chunk = 0;
    std::vector<uint8_t> meta;
    ggml_context * gctx = nullptr;
    ggml_cgraph * gf = nullptr;
    ggml_backend_sched_t sched = nullptr;
    ggml_tensor * inp = nullptr;
    ggml_tensor * out = nullptr;

    bool init(const GgufWeights & w, const VaePreparedWeights & prep, BackendSelection & sel, int64_t T_chunk, std::string & err) {
        release();
        t_chunk = T_chunk;
        sched = ggml_backend_sched_new(
            sel.backends.data(), sel.bufts.data(), static_cast<int>(sel.backends.size()), 4096, false, true);

        const size_t meta_size = ggml_tensor_overhead() * 2048 + ggml_graph_overhead_custom(4096, false);
        meta.resize(meta_size);
        ggml_init_params gparams{ meta_size, meta.data(), true };
        gctx = ggml_init(gparams);
        gf = ggml_new_graph_custom(gctx, 4096, false);

        inp = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, T_chunk, YUE2_LATENT_DIM);
        ggml_set_input(inp);

        ggml_tensor * x = build_conv1d_bias(
            gctx, inp, w.get("layers.0.weight"), prep.get_conv_w2d("layers.0.weight"), w.get("layers.0.bias"), 3, 1);

        for (int b = 0; b < 6; ++b) {
            const std::string bp = "layers." + std::to_string(b + 1) + ".layers.";
            const int stride = kVaeStrides[b];
            x = build_snake_beta(gctx, x, w.get(bp + "0.alpha_exp"), w.get(bp + "0.inv_beta"));
            x = build_conv_t1d_bias_fast(gctx, x, prep.ct_w[b], w.get(bp + "1.bias"), prep.ct_oc[b], stride);

            for (int r = 0; r < 3; ++r) {
                const std::string rp = bp + std::to_string(r + 2) + ".layers.";
                const int dil = kVaeDilations[r];
                ggml_tensor * res = x;
                ggml_tensor * y = build_snake_beta(gctx, x, w.get(rp + "0.alpha_exp"), w.get(rp + "0.inv_beta"));
                // Keep intermediate tensor in [C, T] across k=7 conv -> SnakeBeta -> k=1 conv (eliminates 36 CONT transposes!)
                y = build_conv1d_to_ct(
                    gctx, y, w.get(rp + "1.weight"), prep.get_conv_w2d(rp + "1.weight"), w.get(rp + "1.bias"), dil * 3, dil);
                y = build_snake_beta_ct(gctx, y, w.get(rp + "2.alpha_exp"), w.get(rp + "2.inv_beta"));
                y = build_conv1d_k1_ct_to_tc(
                    gctx, y, prep.get_conv_w2d(rp + "3.weight"), w.get(rp + "3.bias"));
                x = ggml_add(gctx, res, y);
            }
        }

        x = build_snake_beta(gctx, x, w.get("layers.7.alpha_exp"), w.get("layers.7.inv_beta"));
        out = build_conv1d_bias(
            gctx, x, w.get("layers.8.weight"), prep.get_conv_w2d("layers.8.weight"), nullptr, 3, 1);
        ggml_set_output(out);
        ggml_build_forward_expand(gf, out);

        if (!ggml_backend_sched_alloc_graph(sched, gf)) {
            err = "Failed to allocate VAE compute graph.";
            release();
            return false;
        }
        YUE2_LOGI("[yue2] VAE graph: primary=%s T_chunk=%lld splits=%d",
                  sel.primary_name.c_str(), static_cast<long long>(T_chunk),
                  ggml_backend_sched_get_n_splits(sched));
        return true;
    }

    bool compute(const float * z_c_t, std::vector<float> & out_c_t, std::string & err) {
        ggml_backend_tensor_set(inp, z_c_t, 0, static_cast<size_t>(t_chunk * YUE2_LATENT_DIM) * sizeof(float));
        if (ggml_backend_sched_graph_compute(sched, gf) != GGML_STATUS_SUCCESS) {
            err = "VAE graph compute failed.";
            return false;
        }
        const int64_t n_samples = t_chunk * YUE2_UPSAMPLE_RATIO;
        out_c_t.resize(static_cast<size_t>(n_samples * 2));
        ggml_backend_tensor_get(out, out_c_t.data(), 0, out_c_t.size() * sizeof(float));
        return true;
    }

    void release() {
        if (sched) { ggml_backend_sched_free(sched); sched = nullptr; }
        if (gctx)  { ggml_free(gctx); gctx = nullptr; }
        gf = nullptr;
        inp = nullptr;
        out = nullptr;
        meta.clear();
        t_chunk = 0;
    }

    ~VaeChunkRunner() { release(); }
};

} // namespace

bool run_vae_stage(
    const GenerateConfig & cfg,
    const float * latents_c_t,
    int64_t frames,
    std::vector<float> & out_stereo_l,
    std::vector<float> & out_stereo_r,
    std::string & out_backend,
    GenerateResult & res,
    ProgressCallback & cb) {

    const double t0 = now_sec();
    if (cb) {
        ProgressInfo pi;
        pi.stage = Stage::LOADING_VAE;
        pi.message = "Loading Audio VAE decoder...";
        if (!cb(pi)) { res.cancelled = true; return false; }
    }

    BackendSelection sel = create_backend_selection(cfg.backend, cfg.n_threads);
    if (sel.backends.empty()) {
        res.error = "No GGML backend available for VAE.";
        return false;
    }
    out_backend = sel.primary_name;
    res.active_backend_vae = out_backend;

    VaePreparedWeights prep;
    std::vector<std::string> skip_names;
    std::string err;
    if (!prep.build_from_file(cfg.vae_model_path, sel.primary_dev, sel.backends.back(), skip_names, err)) {
        res.error = err;
        sel.release();
        return false;
    }

    GgufWeights w;
    if (!w.load(cfg.vae_model_path, sel.primary_dev, sel.backends.back(), err, skip_names)) {
        res.error = err;
        prep.free();
        sel.release();
        return false;
    }
    res.time_vae_load_s = now_sec() - t0;

    const double t_dec = now_sec();
    const int64_t total_samples = frames * YUE2_UPSAMPLE_RATIO;
    out_stereo_l.assign(static_cast<size_t>(total_samples), 0.0f);
    out_stereo_r.assign(static_cast<size_t>(total_samples), 0.0f);

    // Keep row size (chunk_frames * 1920 * 4 bytes) inside Hexagon VTCM scalar-broadcast limit
    // and im2col tensor under 128 MiB (Adreno maxStorageBufferRange) so BOTH HTP0 and Vulkan run splits=1.
    const int64_t chunk_frames = 64;
    const int64_t overlap_frames = 8;
    const int64_t hop_frames = chunk_frames - overlap_frames;

    std::vector<float> z_chunk;
    std::vector<float> audio_chunk;
    std::vector<float> weight_sum(static_cast<size_t>(total_samples), 0.0f);
    VaeChunkRunner runner;

    const int64_t n_chunks = (frames <= chunk_frames) ? 1 : ((frames - overlap_frames + hop_frames - 1) / hop_frames);
    int64_t chunk_idx = 0;

    for (int64_t start = 0; start < frames; ) {
        const int64_t len = std::min(chunk_frames, frames - start);
        const bool is_first = (start == 0);
        const bool is_last  = (start + len >= frames);

        z_chunk.resize(static_cast<size_t>(YUE2_LATENT_DIM * len));
        for (int64_t c = 0; c < YUE2_LATENT_DIM; ++c) {
            std::memcpy(z_chunk.data() + c * len,
                        latents_c_t + c * frames + start,
                        static_cast<size_t>(len) * sizeof(float));
        }

        if (cb) {
            ProgressInfo pi;
            pi.stage = Stage::DECODING_AUDIO;
            pi.current = static_cast<int>(chunk_idx + 1);
            pi.total = static_cast<int>(n_chunks);
            pi.elapsed_sec = static_cast<float>(now_sec() - t0);
            pi.active_backend = out_backend;
            pi.message = "Decoding audio chunk " + std::to_string(chunk_idx + 1) + "/" + std::to_string(n_chunks);
            if (!cb(pi)) {
                runner.release();
                prep.free();
                w.free();
                sel.release();
                res.cancelled = true;
                return false;
            }
        }

        if (runner.t_chunk != len) {
            if (!runner.init(w, prep, sel, len, err)) {
                res.error = err;
                prep.free();
                w.free();
                sel.release();
                return false;
            }
        }

        if (!runner.compute(z_chunk.data(), audio_chunk, err)) {
            res.error = err;
            runner.release();
            prep.free();
            w.free();
            sel.release();
            return false;
        }

        const int64_t s0 = start * YUE2_UPSAMPLE_RATIO;
        const int64_t ns = len * YUE2_UPSAMPLE_RATIO;
        const int64_t ov = overlap_frames * YUE2_UPSAMPLE_RATIO;

        for (int64_t i = 0; i < ns; ++i) {
            float wt = 1.0f;
            if (!is_first && i < ov) {
                wt = static_cast<float>(i) / static_cast<float>(ov);
            } else if (!is_last && i >= ns - ov) {
                wt = static_cast<float>(ns - 1 - i) / static_cast<float>(ov);
            }
            const int64_t idx = s0 + i;
            out_stereo_l[idx] += wt * audio_chunk[i];
            out_stereo_r[idx] += wt * audio_chunk[ns + i];
            weight_sum[idx]   += wt;
        }

        if (is_last) break;
        start += hop_frames;
        ++chunk_idx;
    }

    for (int64_t i = 0; i < total_samples; ++i) {
        if (weight_sum[i] > 1e-6f) {
            out_stereo_l[i] /= weight_sum[i];
            out_stereo_r[i] /= weight_sum[i];
        }
    }

    res.time_vae_s = now_sec() - t_dec;
    runner.release();
    prep.free();
    w.free();
    sel.release();
    return true;
}

bool run_vae_decode_file(
    const std::string & vae_model_path,
    const std::string & latent_f32_path,
    int64_t channels,
    int64_t frames,
    const std::string & out_wav_or_f32_path,
    BackendPreference backend,
    int n_threads,
    bool write_raw_f32_flag) {

    std::vector<float> lat;
    if (!read_raw_f32(latent_f32_path, lat) || static_cast<int64_t>(lat.size()) != channels * frames) {
        std::fprintf(stderr, "[yue2] Failed reading latent file %s\n", latent_f32_path.c_str());
        return false;
    }
    GenerateConfig cfg;
    cfg.vae_model_path = vae_model_path;
    cfg.backend = backend;
    cfg.n_threads = n_threads;
    GenerateResult res;
    ProgressCallback cb;
    std::vector<float> l, r;
    std::string be;
    if (!run_vae_stage(cfg, lat.data(), frames, l, r, be, res, cb)) {
        std::fprintf(stderr, "[yue2] VAE decode error: %s\n", res.error.c_str());
        return false;
    }
    if (write_raw_f32_flag) {
        std::vector<float> both(l.size() + r.size());
        std::memcpy(both.data(), l.data(), l.size() * sizeof(float));
        std::memcpy(both.data() + l.size(), r.data(), r.size() * sizeof(float));
        return write_raw_f32(out_wav_or_f32_path, both.data(), both.size());
    }
    return write_wav_stereo_pcm16(out_wav_or_f32_path, l.data(), r.data(), l.size(), static_cast<int>(YUE2_SAMPLE_RATE));
}

} // namespace yue2
