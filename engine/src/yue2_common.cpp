#include "yue2_common.h"

#include <algorithm>
#include <cstdlib>
#include <mutex>
#include <thread>

#if defined(__linux__) || defined(__ANDROID__)
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace yue2 {

static std::once_flag g_backend_init_flag;

void ensure_backends_loaded() {
    std::call_once(g_backend_init_flag, []() {
        ggml_backend_load_all();
    });
}

int auto_thread_count(int requested) {
    if (requested > 0) return requested;
    unsigned hw = std::thread::hardware_concurrency();
    if (hw == 0) return 4;
#if defined(__ANDROID__)
    return std::max(2, std::min(6, static_cast<int>(hw) - 2));
#else
    return std::max(2, std::min(8, static_cast<int>(hw) / 2));
#endif
}

double get_peak_rss_mb() {
#if defined(__linux__) || defined(__ANDROID__)
    struct rusage ru {};
    if (getrusage(RUSAGE_SELF, &ru) == 0) {
        return static_cast<double>(ru.ru_maxrss) / 1024.0;
    }
#endif
    return 0.0;
}

std::string get_cot_instruction(CotMode mode) {
    switch (mode) {
        case CotMode::OFF:
            return "Generate music with codec tokens from the given conditions.";
        case CotMode::MELODY:
            return "Generate a melody-only ABC transcription without chord symbols, then generate music with codec tokens from the given conditions.";
        case CotMode::FULL:
            return "Generate a chord-annotated ABC transcription, then generate music with codec tokens from the given conditions.";
    }
    return "Generate music with codec tokens from the given conditions.";
}

std::string device_kind(ggml_backend_dev_t dev) {
    if (!dev) return "CPU";
    const char * name = ggml_backend_dev_name(dev);
    std::string sname = name ? name : "";
    auto type = ggml_backend_dev_type(dev);
    if (sname.find("HTP") != std::string::npos || sname.find("HEX") != std::string::npos ||
        type == GGML_BACKEND_DEVICE_TYPE_ACCEL) {
        return "NPU";
    }
    if (type == GGML_BACKEND_DEVICE_TYPE_GPU || type == GGML_BACKEND_DEVICE_TYPE_IGPU) {
        return "GPU";
    }
    return "CPU";
}

std::vector<BackendInfo> detect_backends() {
    ensure_backends_loaded();
    std::vector<BackendInfo> list;
    const size_t n = ggml_backend_dev_count();
    for (size_t i = 0; i < n; ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (!dev) continue;
        BackendInfo info;
        info.name = ggml_backend_dev_name(dev) ? ggml_backend_dev_name(dev) : "";
        info.description = ggml_backend_dev_description(dev) ? ggml_backend_dev_description(dev) : "";
        info.kind = device_kind(dev);
        list.push_back(info);
    }
    return list;
}

ggml_backend_dev_t pick_device(BackendPreference pref) {
    ensure_backends_loaded();
    const size_t n = ggml_backend_dev_count();
    ggml_backend_dev_t npu = nullptr;
    ggml_backend_dev_t gpu = nullptr;
    ggml_backend_dev_t cpu = nullptr;

    for (size_t i = 0; i < n; ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (!dev) continue;
        const std::string kind = device_kind(dev);
        if (kind == "NPU" && !npu) npu = dev;
        else if (kind == "GPU" && !gpu) gpu = dev;
        else if (kind == "CPU" && !cpu) cpu = dev;
    }

    switch (pref) {
        case BackendPreference::NPU:
            if (npu) return npu;
            if (gpu) return gpu;
            return cpu;
        case BackendPreference::GPU:
            if (gpu) return gpu;
            return cpu;
        case BackendPreference::CPU:
            return cpu;
        case BackendPreference::AUTO:
        default:
            if (npu) return npu;
            if (gpu) return gpu;
            return cpu;
    }
}

void BackendSelection::release() {
    if (!owned) return;
    for (auto * b : backends) {
        if (b) ggml_backend_free(b);
    }
    backends.clear();
    bufts.clear();
    primary_dev = nullptr;
}

BackendSelection create_backend_selection(BackendPreference pref, int n_threads) {
    ensure_backends_loaded();
    BackendSelection sel;
    ggml_backend_dev_t primary = pick_device(pref);
    ggml_backend_dev_t gpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);

    const int threads = auto_thread_count(n_threads);
    if (primary && device_kind(primary) != "CPU") {
        ggml_backend_t b = ggml_backend_dev_init(primary, nullptr);
        if (b) {
            sel.backends.push_back(b);
            sel.bufts.push_back(ggml_backend_get_default_buffer_type(b));
            sel.primary_dev = primary;
            sel.primary_name = ggml_backend_dev_name(primary) ? ggml_backend_dev_name(primary) : "";
            sel.primary_kind = device_kind(primary);
        } else {
            primary = cpu_dev;
        }
    }

    // For NPU / AUTO when primary is NPU, chain GPU (Vulkan) before CPU so any unsupported HTP op hits GPU instead of CPU.
    if (sel.primary_kind == "NPU" && gpu_dev && gpu_dev != primary) {
        ggml_backend_t b_gpu = ggml_backend_dev_init(gpu_dev, nullptr);
        if (b_gpu) {
            sel.backends.push_back(b_gpu);
            sel.bufts.push_back(ggml_backend_get_default_buffer_type(b_gpu));
        }
    }

    // Add CPU backend as fallback (or primary when CPU selected)
    if (cpu_dev) {
        ggml_backend_t b_cpu = ggml_backend_dev_init(cpu_dev, nullptr);
        if (b_cpu) {
            ggml_backend_cpu_set_n_threads(b_cpu, threads);
            sel.backends.push_back(b_cpu);
            sel.bufts.push_back(ggml_backend_get_default_buffer_type(b_cpu));
            if (!sel.primary_dev) {
                sel.primary_dev = cpu_dev;
                sel.primary_name = "CPU";
                sel.primary_kind = "CPU";
            }
        }
    }
    return sel;
}

bool GgufWeights::load(const std::string & path, ggml_backend_dev_t dev, ggml_backend_t fallback_cpu, std::string & err,
                       const std::vector<std::string> & skip_names) {
    free();
    gguf_init_params params{};
    params.no_alloc = true;
    params.ctx = &wctx;
    gctx = gguf_init_from_file(path.c_str(), params);
    if (!gctx || !wctx) {
        err = "Failed to open GGUF: " + path;
        return false;
    }

    auto should_skip = [&](const char * cname) {
        for (const auto & s : skip_names) {
            if (s == cname) return true;
        }
        return false;
    };

    // If any tensors are skipped, build a clean trimmed context so skipped tensors allocate 0 bytes.
    ggml_context * load_ctx = wctx;
    if (!skip_names.empty()) {
        const int64_t n_tensors = gguf_get_n_tensors(gctx);
        const size_t meta_sz = ggml_tensor_overhead() * static_cast<size_t>(n_tensors + 16);
        ggml_context * trimmed = ggml_init({ meta_sz, nullptr, true });
        for (int64_t i = 0; i < n_tensors; ++i) {
            const char * name = gguf_get_tensor_name(gctx, i);
            if (should_skip(name)) continue;
            ggml_tensor * src = ggml_get_tensor(wctx, name);
            ggml_tensor * dst = ggml_new_tensor(trimmed, src->type, GGML_MAX_DIMS, src->ne);
            ggml_set_name(dst, name);
        }
        ggml_free(wctx);
        wctx = trimmed;
        load_ctx = wctx;
    }

    ggml_backend_buffer_type_t buft = dev ? ggml_backend_dev_buffer_type(dev)
                                          : ggml_backend_cpu_buffer_type();
    if (!buft && fallback_cpu) {
        buft = ggml_backend_get_default_buffer_type(fallback_cpu);
    }
    buf = ggml_backend_alloc_ctx_tensors_from_buft(load_ctx, buft);
    if (!buf) {
        // Retry on CPU buffer type if device allocation failed
        buf = ggml_backend_alloc_ctx_tensors_from_buft(load_ctx, ggml_backend_cpu_buffer_type());
    }
    if (!buf) {
        err = "Failed to allocate backend buffer for GGUF: " + path;
        return false;
    }
    ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

    const size_t data_offset = gguf_get_data_offset(gctx);
    const int64_t n_tensors = gguf_get_n_tensors(gctx);

#if defined(__linux__) || defined(__ANDROID__)
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd >= 0) {
        struct stat st {};
        if (::fstat(fd, &st) == 0 && st.st_size > 0) {
            const size_t file_size = static_cast<size_t>(st.st_size);
            void * mapped = ::mmap(nullptr, file_size, PROT_READ, MAP_PRIVATE, fd, 0);
            if (mapped != MAP_FAILED) {
                const uint8_t * base = static_cast<const uint8_t *>(mapped);
                for (int64_t i = 0; i < n_tensors; ++i) {
                    const char * name = gguf_get_tensor_name(gctx, i);
                    if (should_skip(name)) continue;
                    ggml_tensor * t = ggml_get_tensor(load_ctx, name);
                    if (!t) {
                        ::munmap(mapped, file_size);
                        ::close(fd);
                        err = std::string("Missing tensor in ggml ctx: ") + name;
                        return false;
                    }
                    const size_t off = data_offset + gguf_get_tensor_offset(gctx, i);
                    const size_t nbytes = ggml_nbytes(t);
                    if (off + nbytes > file_size) {
                        ::munmap(mapped, file_size);
                        ::close(fd);
                        err = std::string("Tensor exceeds GGUF file size: ") + name;
                        return false;
                    }
                    ggml_backend_tensor_set(t, base + off, 0, nbytes);
                    tensors[name] = t;
                }
                ::munmap(mapped, file_size);
                ::close(fd);
                return true;
            }
        }
        ::close(fd);
    }
#endif

    std::ifstream fin(path, std::ios::binary);
    if (!fin) {
        err = "Failed to open GGUF for reading tensors: " + path;
        return false;
    }
    std::vector<uint8_t> staging;

    for (int64_t i = 0; i < n_tensors; ++i) {
        const char * name = gguf_get_tensor_name(gctx, i);
        if (should_skip(name)) continue;
        ggml_tensor * t = ggml_get_tensor(load_ctx, name);
        if (!t) {
            err = std::string("Missing tensor in ggml ctx: ") + name;
            return false;
        }
        const size_t off = data_offset + gguf_get_tensor_offset(gctx, i);
        const size_t nbytes = ggml_nbytes(t);
        staging.resize(nbytes);
        fin.seekg(static_cast<std::streamoff>(off), std::ios::beg);
        fin.read(reinterpret_cast<char *>(staging.data()), static_cast<std::streamsize>(nbytes));
        if (!fin) {
            err = std::string("Failed reading tensor bytes: ") + name;
            return false;
        }
        ggml_backend_tensor_set(t, staging.data(), 0, nbytes);
        tensors[name] = t;
    }
    return true;
}

ggml_tensor * GgufWeights::get(const std::string & name, bool required) const {
    auto it = tensors.find(name);
    if (it == tensors.end()) {
        if (required) {
            std::fprintf(stderr, "[yue2] Missing required tensor: %s\n", name.c_str());
        }
        return nullptr;
    }
    return it->second;
}

int64_t GgufWeights::get_i64_kv(const char * key, int64_t def) const {
    if (!gctx) return def;
    int64_t id = gguf_find_key(gctx, key);
    if (id < 0) return def;
    auto type = gguf_get_kv_type(gctx, id);
    if (type == GGUF_TYPE_UINT32) return gguf_get_val_u32(gctx, id);
    if (type == GGUF_TYPE_INT32)  return gguf_get_val_i32(gctx, id);
    if (type == GGUF_TYPE_UINT64) return static_cast<int64_t>(gguf_get_val_u64(gctx, id));
    if (type == GGUF_TYPE_INT64)  return gguf_get_val_i64(gctx, id);
    return def;
}

float GgufWeights::get_f32_kv(const char * key, float def) const {
    if (!gctx) return def;
    int64_t id = gguf_find_key(gctx, key);
    if (id < 0) return def;
    return gguf_get_val_f32(gctx, id);
}

void GgufWeights::free() {
    tensors.clear();
    if (buf) {
        ggml_backend_buffer_free(buf);
        buf = nullptr;
    }
    if (wctx) {
        ggml_free(wctx);
        wctx = nullptr;
    }
    if (gctx) {
        gguf_free(gctx);
        gctx = nullptr;
    }
}

bool write_raw_f32(const std::string & path, const float * data, size_t count) {
    std::ofstream out(path, std::ios::binary);
    if (!out) return false;
    out.write(reinterpret_cast<const char *>(data), static_cast<std::streamsize>(count * sizeof(float)));
    return static_cast<bool>(out);
}

bool read_raw_f32(const std::string & path, std::vector<float> & out) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) return false;
    auto sz = in.tellg();
    if (sz <= 0 || sz % sizeof(float) != 0) return false;
    out.resize(static_cast<size_t>(sz) / sizeof(float));
    in.seekg(0, std::ios::beg);
    in.read(reinterpret_cast<char *>(out.data()), sz);
    return static_cast<bool>(in);
}

static void write_u32_le(std::ofstream & f, uint32_t v) {
    uint8_t b[4] = { uint8_t(v & 0xff), uint8_t((v >> 8) & 0xff), uint8_t((v >> 16) & 0xff), uint8_t((v >> 24) & 0xff) };
    f.write(reinterpret_cast<const char *>(b), 4);
}
static void write_u16_le(std::ofstream & f, uint16_t v) {
    uint8_t b[2] = { uint8_t(v & 0xff), uint8_t((v >> 8) & 0xff) };
    f.write(reinterpret_cast<const char *>(b), 2);
}

bool write_wav_stereo_pcm16(const std::string & path, const float * left, const float * right, size_t num_samples, int sample_rate) {
    std::ofstream f(path, std::ios::binary);
    if (!f) return false;
    const uint16_t channels = 2;
    const uint16_t bits = 16;
    const uint32_t data_bytes = static_cast<uint32_t>(num_samples * channels * (bits / 8));
    f.write("RIFF", 4);
    write_u32_le(f, 36 + data_bytes);
    f.write("WAVE", 4);
    f.write("fmt ", 4);
    write_u32_le(f, 16);
    write_u16_le(f, 1); // PCM
    write_u16_le(f, channels);
    write_u32_le(f, static_cast<uint32_t>(sample_rate));
    write_u32_le(f, static_cast<uint32_t>(sample_rate * channels * (bits / 8)));
    write_u16_le(f, static_cast<uint16_t>(channels * (bits / 8)));
    write_u16_le(f, bits);
    f.write("data", 4);
    write_u32_le(f, data_bytes);

    std::vector<int16_t> buf(std::min<size_t>(num_samples, 8192) * 2);
    size_t pos = 0;
    while (pos < num_samples) {
        size_t chunk = std::min<size_t>(num_samples - pos, 8192);
        for (size_t i = 0; i < chunk; ++i) {
            float l = std::max(-1.0f, std::min(1.0f, left[pos + i]));
            float r = std::max(-1.0f, std::min(1.0f, right[pos + i]));
            buf[2 * i]     = static_cast<int16_t>(std::lrintf(l * 32767.0f));
            buf[2 * i + 1] = static_cast<int16_t>(std::lrintf(r * 32767.0f));
        }
        f.write(reinterpret_cast<const char *>(buf.data()), static_cast<std::streamsize>(chunk * 2 * sizeof(int16_t)));
        pos += chunk;
    }
    return static_cast<bool>(f);
}

} // namespace yue2
