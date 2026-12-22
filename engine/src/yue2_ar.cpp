#include "yue2_common.h"

#include "llama.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace yue2 {

namespace {

static std::vector<llama_token> tokenize_raw(const llama_vocab * vocab, const std::string & text) {
    if (text.empty()) return {};
    int32_t cap = static_cast<int32_t>(text.size()) + 16;
    std::vector<llama_token> out(cap);
    int32_t n = llama_tokenize(vocab, text.c_str(), static_cast<int32_t>(text.size()), out.data(), cap, false, false);
    if (n < 0) {
        cap = -n;
        out.resize(cap);
        n = llama_tokenize(vocab, text.c_str(), static_cast<int32_t>(text.size()), out.data(), cap, false, false);
    }
    if (n < 0) return {};
    out.resize(n);
    return out;
}

static std::string detokenize_ids(const llama_vocab * vocab, const std::vector<int32_t> & ids) {
    std::string out;
    char buf[256];
    for (int32_t id : ids) {
        int n = llama_token_to_piece(vocab, id, buf, sizeof(buf), 0, false);
        if (n > 0) out.append(buf, n);
        else if (n < 0) {
            std::string big(-n, '\0');
            int n2 = llama_token_to_piece(vocab, id, big.data(), -n, 0, false);
            if (n2 > 0) out.append(big.data(), n2);
        }
    }
    return out;
}

// Reusable scratch buffers for zero-allocation L1-cache Top-K sampling
struct SamplerScratch {
    std::vector<std::pair<float, int32_t>> heap;
    std::vector<uint16_t> counts;
    std::vector<int32_t> touched;
    float pen_lut[256];

    SamplerScratch() {
        heap.reserve(256);
        counts.assign(YUE2_VOCAB_SIZE, 0);
        touched.reserve(256);
        pen_lut[0] = 1.0f;
    }
};

// Exact port of distribution() from ComfyUI comfy/text_encoders/yue2.py
// Optimized with penalty LUT, single-pass greedy argmax, and L1-cache min-heap Top-K.
static int32_t sample_yue2_token(
    const float * logits,
    int64_t vocab_size,
    const std::vector<int32_t> & recent,
    int step,
    bool is_abc,
    float temperature,
    float top_p,
    int top_k,
    float rep_penalty,
    int min_tokens,
    std::mt19937_64 & rng,
    SamplerScratch & scratch) {

    const int32_t end_id = is_abc ? YUE2_ABC_END : YUE2_MUSIC_END;
    const int32_t r0 = std::max<int32_t>(0, is_abc ? 0 : YUE2_CODEC_OFF);
    const int32_t r1 = std::min<int32_t>(static_cast<int32_t>(vocab_size), is_abc ? YUE2_EOD : (YUE2_CODEC_OFF + YUE2_CODEC_SIZE));
    const bool allow_end = (step >= min_tokens && end_id >= 0 && end_id < vocab_size);

    auto & heap = scratch.heap;
    auto & counts = scratch.counts;
    auto & touched = scratch.touched;
    heap.clear();
    touched.clear();

    const bool use_pen = (rep_penalty != 1.0f && !recent.empty());
    uint16_t max_cnt = 0;
    if (use_pen) {
        for (int32_t tok : recent) {
            if (tok >= 0 && tok < vocab_size) {
                if (counts[tok] == 0) touched.push_back(tok);
                uint16_t c = ++counts[tok];
                if (c > max_cnt) max_cnt = c;
            }
        }
        const uint16_t lut_n = std::min<uint16_t>(max_cnt, 255);
        scratch.pen_lut[0] = 1.0f;
        for (uint16_t c = 1; c <= lut_n; ++c) {
            scratch.pen_lut[c] = scratch.pen_lut[c - 1] * rep_penalty;
        }
    }

    auto apply_pen = [&](int32_t id, float s) -> float {
        const uint16_t c = counts[id];
        if (c == 0) return s;
        const float p = (c <= 255) ? scratch.pen_lut[c] : std::pow(rep_penalty, static_cast<float>(c));
        return (s < 0.0f) ? (s * p) : (s / p);
    };

    auto cleanup_counts = [&]() {
        for (int32_t tok : touched) counts[tok] = 0;
    };

    if (temperature <= 0.0f) {
        float best_s = -std::numeric_limits<float>::infinity();
        int32_t best_id = end_id;
        bool found = false;
        if (use_pen) {
            for (int32_t id = r0; id < r1; ++id) {
                float s = apply_pen(id, logits[id]);
                if (std::isfinite(s) && (!found || s > best_s)) {
                    best_s = s; best_id = id; found = true;
                }
            }
        } else {
            for (int32_t id = r0; id < r1; ++id) {
                float s = logits[id];
                if (std::isfinite(s) && (!found || s > best_s)) {
                    best_s = s; best_id = id; found = true;
                }
            }
        }
        if (allow_end) {
            float s = use_pen ? apply_pen(end_id, logits[end_id]) : logits[end_id];
            if (std::isfinite(s) && (!found || s > best_s)) {
                best_s = s; best_id = end_id; found = true;
            }
        }
        cleanup_counts();
        return found ? best_id : end_id;
    }

    const size_t k = static_cast<size_t>(std::max(1, top_k));
    float thresh = -std::numeric_limits<float>::infinity();

    auto heap_cmp = [](const std::pair<float, int32_t> & a, const std::pair<float, int32_t> & b) {
        return a.first > b.first; // min-heap on score
    };

    auto sift_down_root = [&]() {
        size_t idx = 0;
        const size_t n = heap.size();
        while (true) {
            const size_t l = 2 * idx + 1;
            const size_t r = l + 1;
            size_t smallest = idx;
            if (l < n && heap[l].first < heap[smallest].first) smallest = l;
            if (r < n && heap[r].first < heap[smallest].first) smallest = r;
            if (smallest == idx) break;
            std::swap(heap[idx], heap[smallest]);
            idx = smallest;
        }
        thresh = heap[0].first;
    };

    auto consider = [&](int32_t id, float s) {
        if (heap.size() < k) {
            if (!std::isfinite(s)) return;
            heap.emplace_back(s, id);
            if (heap.size() == k) {
                std::make_heap(heap.begin(), heap.end(), heap_cmp);
                thresh = heap[0].first;
            }
        } else if (s > thresh && std::isfinite(s)) {
            heap[0] = { s, id };
            sift_down_root();
        }
    };

    if (!use_pen) {
        for (int32_t id = r0; id < r1; ++id) {
            const float s = logits[id];
            if (heap.size() < k) {
                if (std::isfinite(s)) {
                    heap.emplace_back(s, id);
                    if (heap.size() == k) {
                        std::make_heap(heap.begin(), heap.end(), heap_cmp);
                        thresh = heap[0].first;
                    }
                }
            } else if (s > thresh && std::isfinite(s)) {
                heap[0] = { s, id };
                sift_down_root();
            }
        }
    } else {
        for (int32_t id = r0; id < r1; ++id) {
            float s = logits[id];
            if (counts[id] != 0) {
                s = apply_pen(id, s);
            }
            if (heap.size() < k) {
                if (std::isfinite(s)) {
                    heap.emplace_back(s, id);
                    if (heap.size() == k) {
                        std::make_heap(heap.begin(), heap.end(), heap_cmp);
                        thresh = heap[0].first;
                    }
                }
            } else if (s > thresh && std::isfinite(s)) {
                heap[0] = { s, id };
                sift_down_root();
            }
        }
    }

    if (allow_end) {
        float s = logits[end_id];
        if (use_pen && counts[end_id] != 0) s = apply_pen(end_id, s);
        consider(end_id, s);
    }

    cleanup_counts();

    if (heap.empty()) return end_id;

    std::sort(heap.begin(), heap.end(),
        [](const auto & a, const auto & b) { return a.first > b.first; });

    const size_t n_cand = heap.size();
    const float inv_t = 1.0f / temperature;
    const float max_s = heap[0].first * inv_t;
    double probs_buf[256];
    std::vector<double> probs_heap;
    double * probs = (n_cand <= 256) ? probs_buf : (probs_heap.resize(n_cand), probs_heap.data());
    double sum = 0.0;
    for (size_t i = 0; i < n_cand; ++i) {
        const double p = std::exp(static_cast<double>(heap[i].first * inv_t - max_s));
        probs[i] = p;
        sum += p;
    }
    const double inv_sum = 1.0 / sum;
    for (size_t i = 0; i < n_cand; ++i) probs[i] *= inv_sum;

    size_t keep = n_cand;
    if (top_p < 1.0f) {
        double cum = 0.0;
        for (size_t i = 0; i < n_cand; ++i) {
            const double p = probs[i];
            if (i >= 1 && cum > static_cast<double>(top_p)) {
                keep = i;
                break;
            }
            cum += p;
        }
    }

    double keep_sum = 0.0;
    for (size_t i = 0; i < keep; ++i) keep_sum += probs[i];
    std::uniform_real_distribution<double> udist(0.0, keep_sum);
    const double r = udist(rng);
    double acc = 0.0;
    for (size_t i = 0; i < keep; ++i) {
        acc += probs[i];
        if (r <= acc) return heap[i].second;
    }
    return heap[keep - 1].second;
}

// Orthonormal Walsh-Hadamard transform (self-inverse: H^2 = I) to un-rotate llama.cpp
// quantized KV cache vectors (n_rot_k / n_rot_v, e.g. 64 or 128).
static void fwht_inplace(float * x, int64_t n) {
    if (n <= 1 || (n & (n - 1)) != 0) return;
    for (int64_t len = 1; len < n; len <<= 1) {
        for (int64_t i = 0; i < n; i += len << 1) {
            for (int64_t j = 0; j < len; ++j) {
                const float u = x[i + j];
                const float v = x[i + j + len];
                x[i + j]       = u + v;
                x[i + j + len] = u - v;
            }
        }
    }
    const float inv_sqrt = 1.0f / std::sqrt(static_cast<float>(n));
    for (int64_t i = 0; i < n; ++i) x[i] *= inv_sqrt;
}

static bool unpack_kv_rows_to_f16(
    int32_t dtype,
    uint64_t row_bytes,
    const uint8_t * src_base,
    const std::vector<int32_t> & pos_to_cell,
    int64_t expected_ar_len,
    int64_t n_kv_heads,
    int64_t head_dim,
    uint32_t n_rot,
    std::vector<uint16_t> & dst_f16,
    std::vector<float> & tmp_f32,
    std::vector<ggml_fp16_t> & tmp_f16) {

    const int64_t n_embd_gqa = head_dim * n_kv_heads;
    const size_t kv_elems = static_cast<size_t>(head_dim * expected_ar_len * n_kv_heads);
    dst_f16.resize(kv_elems);

    const bool do_rot = (n_rot > 1 && (n_rot & (n_rot - 1)) == 0 && (n_embd_gqa % static_cast<int64_t>(n_rot) == 0));
    if (n_rot > 0 && !do_rot) {
        YUE2_LOGI("[yue2] Direct KV capture: unsupported n_rot=%u for n_embd_gqa=%lld",
                  n_rot, static_cast<long long>(n_embd_gqa));
        return false;
    }

    if (dtype == static_cast<int32_t>(GGML_TYPE_F16)) {
        if (row_bytes != static_cast<uint64_t>(n_embd_gqa) * sizeof(uint16_t)) {
            return false;
        }
        const uint16_t * src = reinterpret_cast<const uint16_t *>(src_base);
        if (do_rot) {
            tmp_f32.resize(static_cast<size_t>(n_embd_gqa));
            tmp_f16.resize(static_cast<size_t>(n_embd_gqa));
        }
        for (int64_t t = 0; t < expected_ar_len; ++t) {
            const int64_t cell = pos_to_cell[t];
            const uint16_t * row = src + cell * n_embd_gqa;
            if (do_rot) {
                ggml_fp16_to_fp32_row(row, tmp_f32.data(), n_embd_gqa);
                for (int64_t off = 0; off < n_embd_gqa; off += static_cast<int64_t>(n_rot)) {
                    fwht_inplace(tmp_f32.data() + off, static_cast<int64_t>(n_rot));
                }
                ggml_fp32_to_fp16_row(tmp_f32.data(), tmp_f16.data(), n_embd_gqa);
                row = tmp_f16.data();
            }
            for (int64_t h = 0; h < n_kv_heads; ++h) {
                std::memcpy(&dst_f16[(h * expected_ar_len + t) * head_dim],
                            row + h * head_dim,
                            static_cast<size_t>(head_dim) * sizeof(uint16_t));
            }
        }
        return true;
    }

    if (dtype == static_cast<int32_t>(GGML_TYPE_Q8_0)) {
        if (row_bytes != ggml_row_size(GGML_TYPE_Q8_0, n_embd_gqa)) {
            return false;
        }
        const auto * traits = ggml_get_type_traits(GGML_TYPE_Q8_0);
        if (!traits || !traits->to_float) {
            return false;
        }
        tmp_f32.resize(static_cast<size_t>(n_embd_gqa));
        tmp_f16.resize(static_cast<size_t>(n_embd_gqa));
        for (int64_t t = 0; t < expected_ar_len; ++t) {
            const int64_t cell = pos_to_cell[t];
            const uint8_t * row_q = src_base + static_cast<size_t>(cell) * static_cast<size_t>(row_bytes);
            traits->to_float(row_q, tmp_f32.data(), n_embd_gqa);
            if (do_rot) {
                for (int64_t off = 0; off < n_embd_gqa; off += static_cast<int64_t>(n_rot)) {
                    fwht_inplace(tmp_f32.data() + off, static_cast<int64_t>(n_rot));
                }
            }
            ggml_fp32_to_fp16_row(tmp_f32.data(), tmp_f16.data(), n_embd_gqa);
            for (int64_t h = 0; h < n_kv_heads; ++h) {
                std::memcpy(&dst_f16[(h * expected_ar_len + t) * head_dim],
                            tmp_f16.data() + h * head_dim,
                            static_cast<size_t>(head_dim) * sizeof(uint16_t));
            }
        }
        return true;
    }

    return false;
}

// Parse llama_state_seq_get_data(ctx, seq_id=0) directly into ConditioningKV (F16) to skip
// reloading the 2.17B AR model & rerunning prefill! Supports both F16 and Q8_0 KV caches.
static bool capture_conditioning_kv_from_llama(
    llama_context * ctx,
    int64_t expected_ar_len,
    int64_t frames,
    int64_t n_layers,
    int64_t head_dim,
    int64_t n_kv_heads,
    ConditioningKV & out_kv) {

    const size_t state_size = llama_state_seq_get_size(ctx, 0);
    if (state_size == 0) {
        YUE2_LOGI("[yue2] Direct KV capture skipped: state_size=0");
        return false;
    }
    std::vector<uint8_t> buf(state_size);
    const size_t written = llama_state_seq_get_data(ctx, buf.data(), buf.size(), 0);
    if (written == 0 || written > buf.size()) {
        YUE2_LOGI("[yue2] Direct KV capture skipped: written=%zu state_size=%zu", written, state_size);
        return false;
    }

    size_t pos = 0;
    auto read_bytes = [&](void * dst, size_t n) -> bool {
        if (pos + n > written) return false;
        std::memcpy(dst, buf.data() + pos, n);
        pos += n;
        return true;
    };

    // Newer llama.cpp prepends [uint32_t io_magic, int32_t seq_id] before n_stream.
    uint32_t first_u32 = 0;
    if (!read_bytes(&first_u32, sizeof(first_u32))) {
        YUE2_LOGI("[yue2] Direct KV capture skipped: truncated header");
        return false;
    }
    uint32_t n_stream_cur = 0;
    if (first_u32 != 1) {
        int32_t seq_id_hdr = 0;
        if (!read_bytes(&seq_id_hdr, sizeof(seq_id_hdr)) || !read_bytes(&n_stream_cur, sizeof(n_stream_cur))) {
            YUE2_LOGI("[yue2] Direct KV capture skipped: truncated magic header (first=0x%x)", first_u32);
            return false;
        }
    } else {
        n_stream_cur = first_u32;
    }
    if (n_stream_cur == 0) {
        YUE2_LOGI("[yue2] Direct KV capture skipped: n_stream_cur=0");
        return false;
    }

    const int64_t n_embd_gqa = head_dim * n_kv_heads;
    const size_t kv_elems = static_cast<size_t>(head_dim * expected_ar_len * n_kv_heads);

    bool found_stream = false;
    int32_t kv_k_type = -1;
    int32_t kv_v_type = -1;
    uint32_t logged_rot_k = 0;
    uint32_t logged_rot_v = 0;
    ConditioningChunk ch;
    std::vector<float> tmp_f32;
    std::vector<ggml_fp16_t> tmp_f16;

    for (uint32_t s = 0; s < n_stream_cur; ++s) {
        uint32_t cell_count = 0;
        if (!read_bytes(&cell_count, sizeof(cell_count))) {
            YUE2_LOGI("[yue2] Direct KV capture skipped: truncated cell_count at stream %u", s);
            return false;
        }
        if (cell_count == 0) continue;

        if (found_stream) {
            YUE2_LOGI("[yue2] Direct KV capture skipped: multiple non-empty streams (s=%u)", s);
            return false;
        }
        if (static_cast<int64_t>(cell_count) != expected_ar_len) {
            YUE2_LOGI("[yue2] Direct KV capture skipped: cell_count=%u != expected=%lld (stream=%u/%u)",
                      cell_count, static_cast<long long>(expected_ar_len), s, n_stream_cur);
            return false;
        }

        // Metadata: pos + n_seq_id + seq_ids (Qwen3 has no cell_ext)
        std::vector<int32_t> pos_to_cell(cell_count, -1);
        for (uint32_t i = 0; i < cell_count; ++i) {
            int32_t cpos = 0;
            uint32_t n_seq_id = 0;
            if (!read_bytes(&cpos, sizeof(cpos)) || !read_bytes(&n_seq_id, sizeof(n_seq_id))) {
                YUE2_LOGI("[yue2] Direct KV capture skipped: truncated cell meta at %u", i);
                return false;
            }
            for (uint32_t si = 0; si < n_seq_id; ++si) {
                int32_t sid = 0;
                if (!read_bytes(&sid, sizeof(sid))) {
                    YUE2_LOGI("[yue2] Direct KV capture skipped: truncated seq_id at cell %u", i);
                    return false;
                }
            }
            if (cpos < 0 || static_cast<uint32_t>(cpos) >= cell_count) {
                YUE2_LOGI("[yue2] Direct KV capture skipped: invalid cpos=%d at cell %u (count=%u)", cpos, i, cell_count);
                return false;
            }
            pos_to_cell[cpos] = static_cast<int32_t>(i);
        }
        for (uint32_t p = 0; p < cell_count; ++p) {
            if (pos_to_cell[p] < 0) {
                YUE2_LOGI("[yue2] Direct KV capture skipped: gap at pos=%u", p);
                return false;
            }
        }

        uint32_t v_trans = 0, hdr_n_layer = 0, n_rot_k = 0, n_rot_v = 0;
        if (!read_bytes(&v_trans, sizeof(v_trans)) ||
            !read_bytes(&hdr_n_layer, sizeof(hdr_n_layer)) ||
            !read_bytes(&n_rot_k, sizeof(n_rot_k)) ||
            !read_bytes(&n_rot_v, sizeof(n_rot_v))) {
            YUE2_LOGI("[yue2] Direct KV capture skipped: truncated kv header");
            return false;
        }
        if (static_cast<int64_t>(hdr_n_layer) != n_layers) {
            YUE2_LOGI("[yue2] Direct KV capture skipped: n_layer=%u != %lld", hdr_n_layer, static_cast<long long>(n_layers));
            return false;
        }
        logged_rot_k = n_rot_k;
        logged_rot_v = n_rot_v;

        ch.start = 0;
        ch.end = frames;
        ch.ar_len = expected_ar_len;
        ch.keys.resize(n_layers);
        ch.values.resize(n_layers);

        // Keys: cell-major [cell_count, n_kv_heads * head_dim] (F16 or Q8_0) -> [head_dim, ar_len, n_kv_heads] F16
        for (int64_t il = 0; il < n_layers; ++il) {
            int32_t k_type = 0;
            uint64_t k_size_row = 0;
            if (!read_bytes(&k_type, sizeof(k_type)) || !read_bytes(&k_size_row, sizeof(k_size_row))) {
                YUE2_LOGI("[yue2] Direct KV capture skipped: truncated K header at layer %lld", static_cast<long long>(il));
                return false;
            }
            const size_t nbytes = static_cast<size_t>(cell_count) * static_cast<size_t>(k_size_row);
            if (pos + nbytes > written) {
                YUE2_LOGI("[yue2] Direct KV capture skipped: truncated K data at layer %lld", static_cast<long long>(il));
                return false;
            }
            const uint8_t * src = buf.data() + pos;
            pos += nbytes;
            kv_k_type = k_type;
            if (!unpack_kv_rows_to_f16(k_type, k_size_row, src, pos_to_cell, expected_ar_len,
                                       n_kv_heads, head_dim, n_rot_k, ch.keys[il], tmp_f32, tmp_f16)) {
                YUE2_LOGI("[yue2] Direct KV capture skipped: unsupported K dtype=%d row=%llu",
                          k_type, static_cast<unsigned long long>(k_size_row));
                return false;
            }
        }

        // Values
        for (int64_t il = 0; il < n_layers; ++il) {
            if (v_trans == 0) {
                int32_t v_type = 0;
                uint64_t v_size_row = 0;
                if (!read_bytes(&v_type, sizeof(v_type)) || !read_bytes(&v_size_row, sizeof(v_size_row))) {
                    YUE2_LOGI("[yue2] Direct KV capture skipped: truncated V header at layer %lld", static_cast<long long>(il));
                    return false;
                }
                const size_t nbytes = static_cast<size_t>(cell_count) * static_cast<size_t>(v_size_row);
                if (pos + nbytes > written) {
                    YUE2_LOGI("[yue2] Direct KV capture skipped: truncated V data at layer %lld", static_cast<long long>(il));
                    return false;
                }
                const uint8_t * src = buf.data() + pos;
                pos += nbytes;
                kv_v_type = v_type;
                if (!unpack_kv_rows_to_f16(v_type, v_size_row, src, pos_to_cell, expected_ar_len,
                                           n_kv_heads, head_dim, n_rot_v, ch.values[il], tmp_f32, tmp_f16)) {
                    YUE2_LOGI("[yue2] Direct KV capture skipped: unsupported V dtype=%d row=%llu",
                              v_type, static_cast<unsigned long long>(v_size_row));
                    return false;
                }
            } else {
                int32_t v_type = 0;
                uint32_t v_size_el = 0, v_n_embd = 0;
                if (!read_bytes(&v_type, sizeof(v_type)) ||
                    !read_bytes(&v_size_el, sizeof(v_size_el)) ||
                    !read_bytes(&v_n_embd, sizeof(v_n_embd))) {
                    YUE2_LOGI("[yue2] Direct KV capture skipped: truncated V(t) header at layer %lld", static_cast<long long>(il));
                    return false;
                }
                if (v_type != static_cast<int32_t>(GGML_TYPE_F16) ||
                    v_size_el != sizeof(uint16_t) ||
                    static_cast<int64_t>(v_n_embd) != n_embd_gqa) {
                    YUE2_LOGI("[yue2] Direct KV capture skipped: unsupported V(t) dtype=%d el=%u embd=%u",
                              v_type, v_size_el, v_n_embd);
                    return false;
                }
                const size_t nbytes = static_cast<size_t>(v_n_embd) * cell_count * v_size_el;
                if (pos + nbytes > written) {
                    YUE2_LOGI("[yue2] Direct KV capture skipped: truncated V(t) data at layer %lld", static_cast<long long>(il));
                    return false;
                }
                const uint16_t * src = reinterpret_cast<const uint16_t *>(buf.data() + pos);
                pos += nbytes;
                kv_v_type = v_type;

                ch.values[il].resize(kv_elems);
                for (int64_t j = 0; j < n_embd_gqa; ++j) {
                    const int64_t h = j / head_dim;
                    const int64_t d = j % head_dim;
                    const uint16_t * row = src + j * cell_count;
                    for (int64_t t = 0; t < expected_ar_len; ++t) {
                        ch.values[il][(h * expected_ar_len + t) * head_dim + d] = row[pos_to_cell[t]];
                    }
                }
            }
        }
        found_stream = true;
    }

    if (!found_stream) {
        YUE2_LOGI("[yue2] Direct KV capture skipped: no non-empty stream");
        return false;
    }
    if (pos != written) {
        YUE2_LOGI("[yue2] Direct KV capture skipped: size mismatch parsed=%zu written=%zu", pos, written);
        return false;
    }

    out_kv = {};
    out_kv.num_layers = n_layers;
    out_kv.head_dim = head_dim;
    out_kv.n_kv_heads = n_kv_heads;
    out_kv.total_frames = frames;
    out_kv.chunks.push_back(std::move(ch));
    YUE2_LOGI("[yue2] Direct KV capture OK: ar_len=%lld frames=%lld k=%s(rot=%u) v=%s(rot=%u) (%.1f MiB, skipped 2nd AR reload!)",
              static_cast<long long>(expected_ar_len), static_cast<long long>(frames),
              ggml_type_name(static_cast<ggml_type>(kv_k_type)), logged_rot_k,
              ggml_type_name(static_cast<ggml_type>(kv_v_type)), logged_rot_v,
              static_cast<double>(written) / (1024.0 * 1024.0));
    return true;
}

static bool decode_batch_seq(llama_context * ctx, const std::vector<int32_t> & tokens, int32_t pos0, llama_seq_id seq_id, bool logits_last) {
    const int32_t total = static_cast<int32_t>(tokens.size());
    const int32_t n_batch = static_cast<int32_t>(llama_n_batch(ctx));
    const int32_t step = n_batch > 0 ? n_batch : 512;
    for (int32_t off = 0; off < total; off += step) {
        const int32_t chunk = std::min(step, total - off);
        llama_batch_ext * batch = llama_batch_ext_init(ctx);
        for (int32_t i = 0; i < chunk; ++i) {
            const int32_t ti = off + i;
            int32_t idx = llama_batch_ext_add_token(batch, seq_id, tokens[ti]);
            if (idx < 0) {
                llama_batch_ext_free(batch);
                return false;
            }
            llama_pos p = pos0 + ti;
            llama_batch_ext_set_pos(batch, idx, &p);
            if (logits_last && ti == total - 1) {
                llama_batch_ext_set_output_logits(batch, idx, true);
            }
        }
        int32_t rc = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch);
        llama_batch_ext_free(batch);
        if (rc != 0) return false;
    }
    return true;
}

// Extract exact post-QK-norm, post-RoPE K and raw V for all 28 layers directly from AR GGUF
// via a clean GGML Qwen3 causal prefill graph.
static bool extract_conditioning_kv_ggml(
    const GenerateConfig & cfg,
    const std::vector<int32_t> & prefix_music,
    const std::vector<int32_t> & semantic_tokens,
    ConditioningKV & out_kv,
    std::string & out_err,
    ProgressCallback & cb,
    double t_start) {

    const int64_t frames = static_cast<int64_t>(semantic_tokens.size());
    const int64_t prefix_len = static_cast<int64_t>(prefix_music.size());
    const int64_t max_chunk = (YUE2_MAX_POS - prefix_len - 3) / 2;
    if (frames < 1 || max_chunk < 1) {
        out_err = "Invalid semantic token count or prompt too long for YuE2 context.";
        return false;
    }

    BackendSelection sel = create_backend_selection(cfg.backend, cfg.n_threads);
    if (sel.backends.empty()) {
        out_err = "No GGML backend available for conditioning extraction.";
        return false;
    }

    GgufWeights w;
    if (!w.load(cfg.ar_model_path, sel.primary_dev, sel.backends.back(), out_err, {"output.weight"})) {
        sel.release();
        return false;
    }

    const int64_t n_layers   = w.get_i64_kv("qwen3.block_count", YUE2_NUM_LAYERS);
    const int64_t n_embd     = w.get_i64_kv("qwen3.embedding_length", YUE2_HIDDEN_SIZE);
    const int64_t n_heads    = w.get_i64_kv("qwen3.attention.head_count", YUE2_NUM_HEADS);
    const int64_t n_kv_heads = w.get_i64_kv("qwen3.attention.head_count_kv", YUE2_NUM_KV_HEADS);
    const int64_t head_dim   = w.get_i64_kv("qwen3.attention.key_length", YUE2_HEAD_DIM);
    const float   rms_eps    = w.get_f32_kv("qwen3.attention.layer_norm_rms_epsilon", YUE2_RMS_EPS);
    const float   rope_theta = w.get_f32_kv("qwen3.rope.freq_base", YUE2_ROPE_THETA);

    ggml_tensor * tok_embd = w.get("token_embd.weight");
    if (!tok_embd) { out_err = "Missing token_embd.weight"; w.free(); sel.release(); return false; }

    std::vector<Qwen3LayerWeights> layers(n_layers);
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
        if (!layers[i].attn_q || !layers[i].attn_k || !layers[i].attn_v || !layers[i].ffn_down) {
            out_err = "Missing layer tensors in AR GGUF at layer " + std::to_string(i);
            w.free(); sel.release();
            return false;
        }
    }

    ggml_backend_sched_t sched = ggml_backend_sched_new(
        sel.backends.data(), sel.bufts.data(), static_cast<int>(sel.backends.size()), 8192, false, true);

    out_kv = {};
    out_kv.num_layers = n_layers;
    out_kv.head_dim = head_dim;
    out_kv.n_kv_heads = n_kv_heads;
    out_kv.total_frames = frames;

    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    const float neg_inf = -std::numeric_limits<float>::infinity();

    for (int64_t start = 0; start < frames; start += max_chunk) {
        const int64_t end = std::min(start + max_chunk, frames);
        std::vector<int32_t> ids;
        ids.reserve(prefix_len + (end - start) + 1);
        ids.insert(ids.end(), prefix_music.begin(), prefix_music.end());
        ids.insert(ids.end(), semantic_tokens.begin() + start, semantic_tokens.begin() + end);
        ids.push_back(YUE2_MUSIC_END);
        const int64_t seq_len = static_cast<int64_t>(ids.size());

        // Build graph
        const size_t meta_size = ggml_tensor_overhead() * 4096 + ggml_graph_overhead_custom(8192, false);
        std::vector<uint8_t> meta(meta_size);
        ggml_init_params gparams{ meta_size, meta.data(), true };
        ggml_context * gctx = ggml_init(gparams);
        ggml_cgraph * gf = ggml_new_graph_custom(gctx, 8192, false);

        ggml_tensor * inp_ids = ggml_new_tensor_1d(gctx, GGML_TYPE_I32, seq_len);
        ggml_set_input(inp_ids);
        ggml_tensor * inp_pos = ggml_new_tensor_1d(gctx, GGML_TYPE_I32, seq_len);
        ggml_set_input(inp_pos);
        ggml_tensor * causal_mask = ggml_new_tensor_2d(gctx, GGML_TYPE_F16, seq_len, seq_len);
        ggml_set_input(causal_mask);

        ggml_tensor * cur = ggml_get_rows(gctx, tok_embd, inp_ids); // [n_embd, seq_len]

        std::vector<ggml_tensor *> out_k(n_layers), out_v(n_layers);
        for (int64_t il = 0; il < n_layers; ++il) {
            const auto & lw = layers[il];
            ggml_tensor * res_t = cur;
            ggml_tensor * xn = build_rms_norm(gctx, cur, lw.attn_norm, rms_eps);

            ggml_tensor * q = ggml_mul_mat(gctx, lw.attn_q, xn);
            ggml_tensor * k = ggml_mul_mat(gctx, lw.attn_k, xn);
            ggml_tensor * v = ggml_mul_mat(gctx, lw.attn_v, xn);

            q = ggml_reshape_3d(gctx, q, head_dim, n_heads, seq_len);
            k = ggml_reshape_3d(gctx, k, head_dim, n_kv_heads, seq_len);
            v = ggml_reshape_3d(gctx, v, head_dim, n_kv_heads, seq_len);

            q = build_rms_norm(gctx, q, lw.attn_q_norm, rms_eps);
            k = build_rms_norm(gctx, k, lw.attn_k_norm, rms_eps);

            q = ggml_rope_ext(gctx, q, inp_pos, nullptr, static_cast<int>(head_dim), GGML_ROPE_TYPE_NEOX, 0, rope_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
            k = ggml_rope_ext(gctx, k, inp_pos, nullptr, static_cast<int>(head_dim), GGML_ROPE_TYPE_NEOX, 0, rope_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);

            // Layout for flash_attn_ext AND NAR conditioning: [head_dim, seq_len, n_kv_heads]
            ggml_tensor * q_fa = ggml_cont(gctx, ggml_permute(gctx, q, 0, 2, 1, 3));
            // Use ggml_cpy (native HTP_OP_CPY) instead of ggml_cast so Hexagon keeps the whole graph in 1 split
            ggml_tensor * k_f16 = ggml_cpy(gctx, ggml_permute(gctx, k, 0, 2, 1, 3),
                                           ggml_new_tensor_3d(gctx, GGML_TYPE_F16, head_dim, seq_len, n_kv_heads));
            ggml_tensor * v_f16 = ggml_cpy(gctx, ggml_permute(gctx, v, 0, 2, 1, 3),
                                           ggml_new_tensor_3d(gctx, GGML_TYPE_F16, head_dim, seq_len, n_kv_heads));
            ggml_set_output(k_f16);
            ggml_set_output(v_f16);
            ggml_build_forward_expand(gf, k_f16);
            ggml_build_forward_expand(gf, v_f16);
            out_k[il] = k_f16;
            out_v[il] = v_f16;

            // Last layer doesn't need attention output or MLP for KV extraction
            if (il == n_layers - 1) {
                break;
            }

            ggml_tensor * attn = ggml_flash_attn_ext(gctx, q_fa, k_f16, v_f16, causal_mask, attn_scale, 0.0f, 0.0f);
            attn = ggml_reshape_2d(gctx, attn, head_dim * n_heads, seq_len);
            attn = ggml_mul_mat(gctx, lw.attn_output, attn);
            ggml_tensor * ffn_in = ggml_add(gctx, attn, res_t);

            ggml_tensor * fn = build_rms_norm(gctx, ffn_in, lw.ffn_norm, rms_eps);
            ggml_tensor * gate = ggml_mul_mat(gctx, lw.ffn_gate, fn);
            ggml_tensor * up   = ggml_mul_mat(gctx, lw.ffn_up, fn);
            ggml_tensor * act  = ggml_swiglu_split(gctx, gate, up);
            ggml_tensor * ffn_out = ggml_mul_mat(gctx, lw.ffn_down, act);
            cur = ggml_add(gctx, ffn_out, ffn_in);
        }

        if (!ggml_backend_sched_alloc_graph(sched, gf)) {
            out_err = "Failed to allocate conditioning extraction graph.";
            ggml_free(gctx); ggml_backend_sched_free(sched); w.free(); sel.release();
            return false;
        }
        YUE2_LOGI("[yue2] Cond KV graph: primary=%s seq_len=%lld splits=%d",
                  sel.primary_name.c_str(), static_cast<long long>(seq_len),
                  ggml_backend_sched_get_n_splits(sched));

        // Fill inputs
        std::vector<int32_t> pos(seq_len);
        for (int64_t j = 0; j < seq_len; ++j) pos[j] = static_cast<int32_t>(j);
        ggml_backend_tensor_set(inp_ids, ids.data(), 0, seq_len * sizeof(int32_t));
        ggml_backend_tensor_set(inp_pos, pos.data(), 0, seq_len * sizeof(int32_t));

        std::vector<ggml_fp16_t> mask_f16(seq_len * seq_len);
        const ggml_fp16_t f16_zero = ggml_fp32_to_fp16(0.0f);
        const ggml_fp16_t f16_ninf = ggml_fp32_to_fp16(neg_inf);
        for (int64_t q_i = 0; q_i < seq_len; ++q_i) {
            for (int64_t k_i = 0; k_i < seq_len; ++k_i) {
                mask_f16[q_i * seq_len + k_i] = (k_i <= q_i) ? f16_zero : f16_ninf;
            }
        }
        ggml_backend_tensor_set(causal_mask, mask_f16.data(), 0, mask_f16.size() * sizeof(ggml_fp16_t));

        if (ggml_backend_sched_graph_compute(sched, gf) != GGML_STATUS_SUCCESS) {
            out_err = "Conditioning extraction compute failed.";
            ggml_free(gctx); ggml_backend_sched_free(sched); w.free(); sel.release();
            return false;
        }

        ConditioningChunk ch;
        ch.start = start;
        ch.end = end;
        ch.ar_len = seq_len;
        ch.keys.resize(n_layers);
        ch.values.resize(n_layers);
        const size_t kv_elems = static_cast<size_t>(head_dim * seq_len * n_kv_heads);
        for (int64_t il = 0; il < n_layers; ++il) {
            ch.keys[il].resize(kv_elems);
            ch.values[il].resize(kv_elems);
            ggml_backend_tensor_get(out_k[il], ch.keys[il].data(), 0, kv_elems * sizeof(uint16_t));
            ggml_backend_tensor_get(out_v[il], ch.values[il].data(), 0, kv_elems * sizeof(uint16_t));
        }
        out_kv.chunks.push_back(std::move(ch));

        ggml_backend_sched_reset(sched);
        ggml_free(gctx);

        if (cb) {
            ProgressInfo pi;
            pi.stage = Stage::EXTRACTING_CONDITIONING;
            pi.current = static_cast<int>(end);
            pi.total = static_cast<int>(frames);
            pi.elapsed_sec = static_cast<float>(now_sec() - t_start);
            pi.active_backend = sel.primary_name;
            pi.message = "Extracting acoustic conditioning KV cache";
            if (!cb(pi)) {
                ggml_backend_sched_free(sched); w.free(); sel.release();
                return false;
            }
        }
    }

    ggml_backend_sched_free(sched);
    w.free();
    sel.release();
    return true;
}

} // namespace

bool run_ar_stage(
    const GenerateConfig & cfg,
    ConditioningKV & out_kv,
    std::string & out_abc,
    int & out_num_semantic,
    std::string & out_backend,
    GenerateResult & res,
    ProgressCallback & cb) {

    const double t0 = now_sec();
    ensure_backends_loaded();

    if (cb) {
        ProgressInfo pi;
        pi.stage = Stage::LOADING_AR;
        pi.message = "Loading AR model...";
        if (!cb(pi)) { res.cancelled = true; return false; }
    }

    ggml_backend_dev_t dev = pick_device(cfg.backend);
    ggml_backend_dev_t dev_list[2] = { nullptr, nullptr };
    llama_model_params mparams = llama_model_default_params();
    if (dev) {
        dev_list[0] = dev;
        mparams.devices = dev_list;
        mparams.n_gpu_layers = (device_kind(dev) != "CPU") ? 999 : 0;
        out_backend = ggml_backend_dev_name(dev) ? ggml_backend_dev_name(dev) : "CPU";
    } else {
        mparams.n_gpu_layers = 0;
        out_backend = "CPU";
    }
    res.active_backend_ar = out_backend;

    llama_model * model = llama_model_load_from_file(cfg.ar_model_path.c_str(), mparams);
    if (!model) {
        res.error = "Failed to load AR model: " + cfg.ar_model_path;
        return false;
    }

    const llama_vocab * vocab = llama_model_get_vocab(model);
    const std::string instr = get_cot_instruction(cfg.cot);
    const std::string prompt_text = instr + "\n[Tags]\n" + cfg.style + "\n[Lyrics]\n" + cfg.lyrics + "\n";

    std::vector<int32_t> prefix_abc;
    prefix_abc.push_back(YUE2_EOD);
    auto prompt_toks = tokenize_raw(vocab, prompt_text);
    prefix_abc.insert(prefix_abc.end(), prompt_toks.begin(), prompt_toks.end());
    prefix_abc.push_back(YUE2_ABC_START);

    std::vector<int32_t> abc_ids;
    if (cfg.cot != CotMode::OFF && !cfg.abc_override.empty()) {
        abc_ids = tokenize_raw(vocab, cfg.abc_override);
        out_abc = cfg.abc_override;
    }

    std::vector<int32_t> semantic_tokens;
    const bool need_gen_abc = (cfg.cot != CotMode::OFF && abc_ids.empty() && cfg.semantic_codes_override.empty());
    const bool need_gen_sem = cfg.semantic_codes_override.empty();
    bool direct_kv_captured = false;
    SamplerScratch sampler_scratch;

    res.time_ar_load_s = now_sec() - t0;

    if (need_gen_abc || need_gen_sem || !cfg.dump_dir.empty()) {
        const float cfg_scale = (cfg.cfg_scale >= 0.0f) ? cfg.cfg_scale : ((cfg.cot == CotMode::OFF) ? 1.01f : 1.0f);
        const bool use_cfg = (cfg_scale != 1.0f);
        const int eff_abc_max = (cfg.abc_max_tokens == 8192)
            ? std::clamp(static_cast<int>(std::ceil(cfg.max_duration_sec * 16.0f)) + 512, 1024, 4096)
            : cfg.abc_max_tokens;
        const int max_sem_tokens = std::max(1, static_cast<int>(std::llround(cfg.max_duration_sec * YUE2_FPS)));
        const int per_seq_needed = static_cast<int>(prefix_abc.size()) +
            (need_gen_abc ? eff_abc_max : static_cast<int>(abc_ids.size())) +
            max_sem_tokens + 64;
        const uint32_t per_seq_ctx = std::min<uint32_t>(static_cast<uint32_t>(per_seq_needed), static_cast<uint32_t>(YUE2_MAX_POS));

        llama_context_params cparams = llama_context_default_params();
        cparams.n_ctx = use_cfg ? (per_seq_ctx * 2) : per_seq_ctx;
        cparams.n_batch = 512;
        cparams.n_ubatch = 512;
        cparams.n_seq_max = use_cfg ? 2 : 1;
        const int thr = auto_thread_count(cfg.n_threads);
        cparams.n_threads = thr;
        cparams.n_threads_batch = thr;
        const bool use_q8_kv = (cfg.kv_type == KvType::Q8_0) ||
                               (cfg.kv_type == KvType::AUTO && cparams.n_ctx > 2048);
        if (use_q8_kv) {
            cparams.type_k = GGML_TYPE_Q8_0;
            cparams.type_v = GGML_TYPE_Q8_0;
        }
        YUE2_LOGI("[yue2] AR ctx: n_ctx=%u per_seq=%u abc_max=%d kv=%s cfg=%.2f",
                  cparams.n_ctx, per_seq_ctx, eff_abc_max, use_q8_kv ? "Q8_0" : "F16", cfg_scale);

        llama_context * ctx = llama_init_from_model(model, cparams);
        if (!ctx) {
            res.error = "Failed to initialize llama context for AR model.";
            llama_model_free(model);
            return false;
        }

        // Reusable batch for single-token / 2-token CFG decode loops
        llama_batch_ext * step_batch = llama_batch_ext_init(ctx);
        auto decode_one_reused = [&](int32_t tok, llama_pos p) -> bool {
            llama_batch_ext_clear(step_batch);
            int32_t idx = llama_batch_ext_add_token(step_batch, 0, tok);
            if (idx < 0) return false;
            llama_batch_ext_set_pos(step_batch, idx, &p);
            llama_batch_ext_set_output_logits(step_batch, idx, true);
            return llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, step_batch) == 0;
        };

        std::mt19937_64 rng(cfg.seed);

        // Optional dump of first-prompt logits for parity testing
        if (!cfg.dump_dir.empty()) {
            std::vector<int32_t> test_prefix = prefix_abc;
            if (cfg.cot == CotMode::OFF) {
                test_prefix.push_back(YUE2_ABC_END);
                test_prefix.push_back(YUE2_MUSIC_START);
            }
            if (decode_batch_seq(ctx, test_prefix, 0, 0, true)) {
                const float * logits = llama_get_logits_ith(ctx, static_cast<int32_t>(test_prefix.size()) - 1);
                if (logits) {
                    write_raw_f32(cfg.dump_dir + "/ar_logits.f32", logits, YUE2_VOCAB_SIZE);
                }
            }
            llama_memory_clear(llama_get_memory(ctx), true);
        }

        bool seq0_has_abc_prefix = false;

        // Phase A: Optional ABC Planning
        if (need_gen_abc) {
            const double t_abc = now_sec();
            if (!decode_batch_seq(ctx, prefix_abc, 0, 0, true)) {
                res.error = "AR prefill failed (ABC phase).";
                llama_batch_ext_free(step_batch);
                llama_free(ctx); llama_model_free(model);
                return false;
            }
            const int32_t pos_base = static_cast<int32_t>(prefix_abc.size());
            std::vector<int32_t> recent(cfg.abc_penalty_window, YUE2_EOD);
            const int min_abc = std::min(32, eff_abc_max);

            for (int step = 0; step < eff_abc_max; ++step) {
                const float * logits = llama_get_logits_ith(ctx, -1);
                int32_t tok = sample_yue2_token(
                    logits, YUE2_VOCAB_SIZE, recent, step, true,
                    cfg.abc_temperature, cfg.abc_top_p, cfg.abc_top_k, cfg.abc_rep_penalty, min_abc, rng, sampler_scratch);
                if (tok == YUE2_ABC_END) break;
                abc_ids.push_back(tok);
                recent[step % cfg.abc_penalty_window] = tok;

                if (cb && (step % 8 == 0)) {
                    double dt = now_sec() - t_abc;
                    ProgressInfo pi;
                    pi.stage = Stage::GENERATING_ABC;
                    pi.current = step + 1;
                    pi.total = eff_abc_max;
                    pi.tokens_per_sec = dt > 0 ? static_cast<float>((step + 1) / dt) : 0.0f;
                    pi.elapsed_sec = static_cast<float>(now_sec() - t0);
                    pi.active_backend = out_backend;
                    pi.message = "Planning ABC score...";
                    if (!cb(pi)) {
                        llama_batch_ext_free(step_batch);
                        llama_free(ctx); llama_model_free(model);
                        res.cancelled = true;
                        return false;
                    }
                }
                if (!decode_one_reused(tok, pos_base + step)) {
                    res.error = "AR decode failed (ABC phase).";
                    llama_batch_ext_free(step_batch);
                    llama_free(ctx); llama_model_free(model);
                    return false;
                }
            }
            out_abc = detokenize_ids(vocab, abc_ids);
            res.time_abc_s = now_sec() - t_abc;
            // Preserve seq 0 KV cache (prefix_abc + abc_ids) into Phase B to skip re-prefill!
            if (need_gen_sem) {
                seq0_has_abc_prefix = true;
            } else {
                llama_memory_clear(llama_get_memory(ctx), true);
            }
        }

        // Phase B: Semantic Music Token Generation
        if (need_gen_sem) {
            const double t_sem = now_sec();
            std::vector<int32_t> prefix_music = prefix_abc;
            if (cfg.cot != CotMode::OFF) {
                prefix_music.insert(prefix_music.end(), abc_ids.begin(), abc_ids.end());
            }
            prefix_music.push_back(YUE2_ABC_END);
            prefix_music.push_back(YUE2_MUSIC_START);

            std::vector<int32_t> neg_prefix;
            if (use_cfg) {
                neg_prefix.push_back(YUE2_EOD);
                auto itoks = tokenize_raw(vocab, instr);
                neg_prefix.insert(neg_prefix.end(), itoks.begin(), itoks.end());
                if (cfg.cot == CotMode::OFF) {
                    neg_prefix.push_back(YUE2_MUSIC_START);
                } else {
                    neg_prefix.push_back(YUE2_ABC_START);
                    neg_prefix.insert(neg_prefix.end(), abc_ids.begin(), abc_ids.end());
                    neg_prefix.push_back(YUE2_ABC_END);
                    neg_prefix.push_back(YUE2_MUSIC_START);
                }
            }

            if (seq0_has_abc_prefix) {
                const int32_t close_pos = static_cast<int32_t>(prefix_abc.size() + abc_ids.size());
                if (!decode_batch_seq(ctx, { YUE2_ABC_END, YUE2_MUSIC_START }, close_pos, 0, true)) {
                    res.error = "AR transition failed (ABC -> semantic).";
                    llama_batch_ext_free(step_batch);
                    llama_free(ctx); llama_model_free(model);
                    return false;
                }
            } else {
                if (!decode_batch_seq(ctx, prefix_music, 0, 0, true)) {
                    res.error = "AR prefill failed (semantic positive).";
                    llama_batch_ext_free(step_batch);
                    llama_free(ctx); llama_model_free(model);
                    return false;
                }
            }

            // Zero-copy logits when !use_cfg (avoids 738 KB memcpy per token!)
            const float * cur_pos_logits = llama_get_logits_ith(ctx, -1);
            std::vector<float> pos_logits;
            std::vector<float> neg_logits;
            std::vector<float> guided;
            if (use_cfg) {
                pos_logits.resize(YUE2_VOCAB_SIZE);
                std::memcpy(pos_logits.data(), cur_pos_logits, YUE2_VOCAB_SIZE * sizeof(float));
                if (!decode_batch_seq(ctx, neg_prefix, 0, 1, true)) {
                    res.error = "AR prefill failed (semantic negative).";
                    llama_batch_ext_free(step_batch);
                    llama_free(ctx); llama_model_free(model);
                    return false;
                }
                neg_logits.resize(YUE2_VOCAB_SIZE);
                std::memcpy(neg_logits.data(), llama_get_logits_ith(ctx, -1), YUE2_VOCAB_SIZE * sizeof(float));
                guided.resize(YUE2_VOCAB_SIZE);
            }

            const int32_t pos_p0 = static_cast<int32_t>(prefix_music.size());
            const int32_t neg_p0 = static_cast<int32_t>(neg_prefix.size());
            const int max_allowed = std::min(max_sem_tokens, static_cast<int>(per_seq_ctx) - std::max(pos_p0, neg_p0) - 4);
            const int min_sem = std::min(200, max_allowed);
            std::vector<int32_t> recent(cfg.penalty_window, YUE2_EOD);

            for (int step = 0; step < max_allowed; ++step) {
                const float * use_logits = cur_pos_logits;
                if (use_cfg) {
                    const int32_t c_end = YUE2_CODEC_OFF + YUE2_CODEC_SIZE;
                    for (int32_t v = YUE2_CODEC_OFF; v < c_end; ++v) {
                        guided[v] = neg_logits[v] + cfg_scale * (pos_logits[v] - neg_logits[v]);
                    }
                    guided[YUE2_MUSIC_END] = neg_logits[YUE2_MUSIC_END] +
                        cfg_scale * (pos_logits[YUE2_MUSIC_END] - neg_logits[YUE2_MUSIC_END]);
                    use_logits = guided.data();
                }

                int32_t tok = sample_yue2_token(
                    use_logits, YUE2_VOCAB_SIZE, recent, step, false,
                    cfg.temperature, cfg.top_p, cfg.top_k, cfg.rep_penalty, min_sem, rng, sampler_scratch);
                if (tok == YUE2_MUSIC_END) break;
                semantic_tokens.push_back(tok);
                recent[step % cfg.penalty_window] = tok;

                if (cb && (step % 8 == 0 || step == max_allowed - 1)) {
                    double dt = now_sec() - t_sem;
                    ProgressInfo pi;
                    pi.stage = Stage::GENERATING_SEMANTIC;
                    pi.current = step + 1;
                    pi.total = max_allowed;
                    pi.tokens_per_sec = dt > 0 ? static_cast<float>((step + 1) / dt) : 0.0f;
                    pi.elapsed_sec = static_cast<float>(now_sec() - t0);
                    pi.active_backend = out_backend;
                    pi.message = "Generating music tokens...";
                    if (!cb(pi)) {
                        llama_batch_ext_free(step_batch);
                        llama_free(ctx); llama_model_free(model);
                        res.cancelled = true;
                        return false;
                    }
                }

                if (step + 1 < max_allowed) {
                    if (use_cfg) {
                        llama_batch_ext_clear(step_batch);
                        llama_pos p0 = pos_p0 + step;
                        llama_pos p1 = neg_p0 + step;
                        int32_t i0 = llama_batch_ext_add_token(step_batch, 0, tok);
                        llama_batch_ext_set_pos(step_batch, i0, &p0);
                        llama_batch_ext_set_output_logits(step_batch, i0, true);
                        int32_t i1 = llama_batch_ext_add_token(step_batch, 1, tok);
                        llama_batch_ext_set_pos(step_batch, i1, &p1);
                        llama_batch_ext_set_output_logits(step_batch, i1, true);
                        int32_t rc = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, step_batch);
                        if (rc != 0) {
                            res.error = "AR CFG decode failed.";
                            llama_batch_ext_free(step_batch);
                            llama_free(ctx); llama_model_free(model);
                            return false;
                        }
                        std::memcpy(pos_logits.data(), llama_get_logits_ith(ctx, i0), YUE2_VOCAB_SIZE * sizeof(float));
                        std::memcpy(neg_logits.data(), llama_get_logits_ith(ctx, i1), YUE2_VOCAB_SIZE * sizeof(float));
                    } else {
                        if (!decode_one_reused(tok, pos_p0 + step)) {
                            res.error = "AR decode failed.";
                            llama_batch_ext_free(step_batch);
                            llama_free(ctx); llama_model_free(model);
                            return false;
                        }
                        cur_pos_logits = llama_get_logits_ith(ctx, -1);
                    }
                }
            }
            res.time_semantic_s = now_sec() - t_sem;

            // Fast path: capture exact 28-layer KV cache straight from llama_context (skips 2nd AR reload!)
            if (!cfg.disable_direct_kv && !semantic_tokens.empty()) {
                const int64_t frames = static_cast<int64_t>(semantic_tokens.size());
                const int64_t max_chunk = (YUE2_MAX_POS - static_cast<int64_t>(prefix_music.size()) - 3) / 2;
                if (frames <= max_chunk) {
                    const double t_cap = now_sec();
                    std::vector<int32_t> tail;
                    int32_t tail_pos = pos_p0 + static_cast<int32_t>(semantic_tokens.size()) - 1;
                    if (static_cast<int>(semantic_tokens.size()) == max_allowed) {
                        tail.push_back(semantic_tokens.back());
                        tail.push_back(YUE2_MUSIC_END);
                    } else {
                        tail.push_back(YUE2_MUSIC_END);
                        tail_pos = pos_p0 + static_cast<int32_t>(semantic_tokens.size());
                    }
                    if (decode_batch_seq(ctx, tail, tail_pos, 0, false)) {
                        const int64_t ar_len = static_cast<int64_t>(prefix_music.size()) + frames + 1;
                        if (capture_conditioning_kv_from_llama(ctx, ar_len, frames, YUE2_NUM_LAYERS, YUE2_HEAD_DIM, YUE2_NUM_KV_HEADS, out_kv)) {
                            direct_kv_captured = true;
                            res.time_cond_s = now_sec() - t_cap;
                        }
                    }
                }
            }
        }

        llama_batch_ext_free(step_batch);
        llama_free(ctx);
    }

    if (!cfg.semantic_codes_override.empty()) {
        semantic_tokens.reserve(cfg.semantic_codes_override.size());
        for (int32_t c : cfg.semantic_codes_override) {
            semantic_tokens.push_back(YUE2_CODEC_OFF + c);
        }
    }

    // Build final music prefix and free llama_model BEFORE running GGML conditioning extraction
    std::vector<int32_t> prefix_music = prefix_abc;
    if (cfg.cot != CotMode::OFF) {
        prefix_music.insert(prefix_music.end(), abc_ids.begin(), abc_ids.end());
    }
    prefix_music.push_back(YUE2_ABC_END);
    prefix_music.push_back(YUE2_MUSIC_START);

    llama_model_free(model);

    if (semantic_tokens.empty()) {
        res.error = "AR stage produced zero semantic music tokens.";
        return false;
    }
    out_num_semantic = static_cast<int>(semantic_tokens.size());
    res.num_semantic_tokens = out_num_semantic;

    // Extract exact 28-layer conditioning KV cache for NAR (fallback when direct capture skipped)
    if (!direct_kv_captured) {
        const double t_cond = now_sec();
        std::string cond_err;
        if (!extract_conditioning_kv_ggml(cfg, prefix_music, semantic_tokens, out_kv, cond_err, cb, t0)) {
            if (!cond_err.empty()) res.error = cond_err;
            else res.cancelled = true;
            return false;
        }
        res.time_cond_s = now_sec() - t_cond;
    }

    if (!cfg.dump_dir.empty() && !out_kv.chunks.empty()) {
        const auto & ch = out_kv.chunks[0];
        // Dump layer 0 K and V as F32 for parity check
        std::vector<float> k0(ch.keys[0].size()), v0(ch.values[0].size());
        for (size_t i = 0; i < k0.size(); ++i) {
            k0[i] = ggml_fp16_to_fp32(ch.keys[0][i]);
            v0[i] = ggml_fp16_to_fp32(ch.values[0][i]);
        }
        write_raw_f32(cfg.dump_dir + "/cond_k0.f32", k0.data(), k0.size());
        write_raw_f32(cfg.dump_dir + "/cond_v0.f32", v0.data(), v0.size());
        // Save metadata json-ish text
        std::ofstream meta(cfg.dump_dir + "/cond_meta.txt");
        meta << "ar_len=" << ch.ar_len << "\nframes=" << out_num_semantic << "\n";
    }

    return true;
}

} // namespace yue2
