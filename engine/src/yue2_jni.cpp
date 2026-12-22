#include "yue2/yue2_api.h"
#include "ggml.h"
#include "llama.h"

#include <android/log.h>
#include <jni.h>

#include <atomic>
#include <cstdlib>
#include <cstring>
#include <string>

#define LOG_TAG "YuE2JNI"
#define LOG_NATIVE_TAG "YuE2Native"
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO,  LOG_TAG, __VA_ARGS__)
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, LOG_TAG, __VA_ARGS__)

namespace {

void native_log_callback(enum ggml_log_level level, const char * text, void * /*user_data*/) {
    if (!text || !text[0]) return;
    int prio = ANDROID_LOG_DEBUG;
    if (level == GGML_LOG_LEVEL_INFO) prio = ANDROID_LOG_INFO;
    else if (level == GGML_LOG_LEVEL_WARN) prio = ANDROID_LOG_WARN;
    else if (level == GGML_LOG_LEVEL_ERROR) prio = ANDROID_LOG_ERROR;
    else if (level == GGML_LOG_LEVEL_CONT) prio = ANDROID_LOG_INFO;
    __android_log_print(prio, LOG_NATIVE_TAG, "%s", text);
}

std::atomic<bool> g_cancel_requested{false};

std::string jstring_to_std(JNIEnv * env, jstring js) {
    if (!js) return "";
    const char * chars = env->GetStringUTFChars(js, nullptr);
    if (!chars) return "";
    std::string out(chars);
    env->ReleaseStringUTFChars(js, chars);
    return out;
}

std::string get_str_field(JNIEnv * env, jobject obj, jclass cls, const char * name) {
    jfieldID fid = env->GetFieldID(cls, name, "Ljava/lang/String;");
    if (!fid) return "";
    auto js = reinterpret_cast<jstring>(env->GetObjectField(obj, fid));
    std::string val = jstring_to_std(env, js);
    if (js) env->DeleteLocalRef(js);
    return val;
}

int get_int_field(JNIEnv * env, jobject obj, jclass cls, const char * name, int def) {
    jfieldID fid = env->GetFieldID(cls, name, "I");
    return fid ? env->GetIntField(obj, fid) : def;
}

float get_float_field(JNIEnv * env, jobject obj, jclass cls, const char * name, float def) {
    jfieldID fid = env->GetFieldID(cls, name, "F");
    return fid ? env->GetFloatField(obj, fid) : def;
}

jlong get_long_field(JNIEnv * env, jobject obj, jclass cls, const char * name, jlong def) {
    jfieldID fid = env->GetFieldID(cls, name, "J");
    return fid ? env->GetLongField(obj, fid) : def;
}

} // namespace

extern "C" {

JNIEXPORT void JNICALL
Java_io_skipday_yue2_engine_Yue2Engine_nativeInitEnv(JNIEnv * env, jobject /*thiz*/, jstring nativeLibDir) {
    ggml_log_set(native_log_callback, nullptr);
    llama_log_set(native_log_callback, nullptr);
    std::string libDir = jstring_to_std(env, nativeLibDir);
    if (!libDir.empty()) {
        std::string adspPath = libDir + ";/vendor/lib/rfsa/adsp;/system/lib/rfsa/adsp;/dsp";
        setenv("ADSP_LIBRARY_PATH", adspPath.c_str(), 1);
        setenv("GGML_HEXAGON_DEVICES", "HTP0", 0);
        LOGI("ADSP_LIBRARY_PATH=%s", adspPath.c_str());
    }
}

JNIEXPORT jobjectArray JNICALL
Java_io_skipday_yue2_engine_Yue2Engine_nativeDetectBackends(JNIEnv * env, jobject /*thiz*/) {
    auto list = yue2::detect_backends();
    jclass strCls = env->FindClass("java/lang/String");
    jobjectArray arr = env->NewObjectArray(static_cast<jsize>(list.size()), strCls, nullptr);
    for (size_t i = 0; i < list.size(); ++i) {
        std::string entry = list[i].kind + "|" + list[i].name + "|" + list[i].description;
        LOGI("Detected backend: %s", entry.c_str());
        jstring s = env->NewStringUTF(entry.c_str());
        env->SetObjectArrayElement(arr, static_cast<jsize>(i), s);
        env->DeleteLocalRef(s);
    }
    env->DeleteLocalRef(strCls);
    return arr;
}

JNIEXPORT void JNICALL
Java_io_skipday_yue2_engine_Yue2Engine_nativeCancel(JNIEnv * /*env*/, jobject /*thiz*/) {
    g_cancel_requested.store(true);
    LOGI("Cancellation requested");
}

JNIEXPORT jstring JNICALL
Java_io_skipday_yue2_engine_Yue2Engine_nativeGenerateMusic(
    JNIEnv * env,
    jobject /*thiz*/,
    jobject jcfg,
    jobject jlistener) {

    g_cancel_requested.store(false);

    jclass cfgCls = env->GetObjectClass(jcfg);
    yue2::GenerateConfig cfg;
    cfg.ar_model_path   = get_str_field(env, jcfg, cfgCls, "arModelPath");
    cfg.nar_model_path  = get_str_field(env, jcfg, cfgCls, "narModelPath");
    cfg.vae_model_path  = get_str_field(env, jcfg, cfgCls, "vaeModelPath");
    cfg.output_wav_path = get_str_field(env, jcfg, cfgCls, "outputWavPath");
    cfg.style           = get_str_field(env, jcfg, cfgCls, "style");
    cfg.lyrics          = get_str_field(env, jcfg, cfgCls, "lyrics");
    cfg.abc_override    = get_str_field(env, jcfg, cfgCls, "abcOverride");
    cfg.cot             = static_cast<yue2::CotMode>(get_int_field(env, jcfg, cfgCls, "cotMode", 0));
    cfg.max_duration_sec = get_float_field(env, jcfg, cfgCls, "maxDurationSec", 30.0f);
    cfg.seed            = static_cast<uint64_t>(get_long_field(env, jcfg, cfgCls, "seed", 42));
    const int sampler_i = get_int_field(env, jcfg, cfgCls, "samplerType", 0);
    if (sampler_i == 1) cfg.sampler = yue2::SamplerType::DPM2;
    else if (sampler_i == 2) cfg.sampler = yue2::SamplerType::DPM2M;
    else cfg.sampler = yue2::SamplerType::EULER;
    cfg.steps           = get_int_field(env, jcfg, cfgCls, "steps", 16);
    cfg.temperature     = get_float_field(env, jcfg, cfgCls, "temperature", 1.0f);
    cfg.top_p           = get_float_field(env, jcfg, cfgCls, "topP", 0.95f);
    cfg.top_k           = get_int_field(env, jcfg, cfgCls, "topK", 100);
    cfg.rep_penalty     = get_float_field(env, jcfg, cfgCls, "repPenalty", 1.2f);
    cfg.cfg_scale       = get_float_field(env, jcfg, cfgCls, "cfgScale", -1.0f);
    cfg.backend         = static_cast<yue2::BackendPreference>(get_int_field(env, jcfg, cfgCls, "backendPref", 0));
    const int kv_i      = get_int_field(env, jcfg, cfgCls, "kvType", 2);
    if (kv_i == 0) cfg.kv_type = yue2::KvType::F16;
    else if (kv_i == 1) cfg.kv_type = yue2::KvType::Q8_0;
    else cfg.kv_type = yue2::KvType::AUTO;
    cfg.n_threads       = get_int_field(env, jcfg, cfgCls, "nThreads", 0);
    env->DeleteLocalRef(cfgCls);

    jmethodID onProgress = nullptr;
    if (jlistener) {
        jclass lcls = env->GetObjectClass(jlistener);
        onProgress = env->GetMethodID(lcls, "onProgress", "(IIIFLjava/lang/String;Ljava/lang/String;)V");
        env->DeleteLocalRef(lcls);
    }

    auto cb = [&](const yue2::ProgressInfo & pi) -> bool {
        if (g_cancel_requested.load()) return false;
        if (jlistener && onProgress) {
            jstring jbe = env->NewStringUTF(pi.active_backend.c_str());
            jstring jmsg = env->NewStringUTF(pi.message.c_str());
            env->CallVoidMethod(jlistener, onProgress,
                static_cast<jint>(pi.stage),
                static_cast<jint>(pi.current),
                static_cast<jint>(pi.total),
                static_cast<jfloat>(pi.tokens_per_sec),
                jbe, jmsg);
            env->DeleteLocalRef(jbe);
            env->DeleteLocalRef(jmsg);
            if (env->ExceptionCheck()) {
                env->ExceptionClear();
            }
        }
        return !g_cancel_requested.load();
    };

    LOGI("Starting generation: ar=%s nar=%s cot=%d dur=%.1fs steps=%d backend=%d",
         cfg.ar_model_path.c_str(), cfg.nar_model_path.c_str(),
         static_cast<int>(cfg.cot), cfg.max_duration_sec, cfg.steps, static_cast<int>(cfg.backend));

    yue2::GenerateResult res = yue2::generate_music(cfg, cb);

    // Return simple JSON string (avoids brittle JNI class construction for result fields)
    auto esc = [](const std::string & s) {
        std::string out;
        out.reserve(s.size() + 8);
        for (char c : s) {
            if (c == '\\') out += "\\\\";
            else if (c == '"') out += "\\\"";
            else if (c == '\n') out += "\\n";
            else if (c == '\r') out += "\\r";
            else if (c == '\t') out += "\\t";
            else if (static_cast<unsigned char>(c) < 0x20) out += ' ';
            else out += c;
        }
        return out;
    };

    char nums[512];
    std::snprintf(nums, sizeof(nums),
        "\"ok\":%s,\"cancelled\":%s,\"numSemantic\":%d,\"durationSec\":%.3f,"
        "\"sampleRate\":%d,\"channels\":%d,"
        "\"tArLoad\":%.3f,\"tAbc\":%.3f,\"tSem\":%.3f,\"tCond\":%.3f,"
        "\"tNarLoad\":%.3f,\"tNar\":%.3f,\"tVaeLoad\":%.3f,\"tVae\":%.3f,"
        "\"tTotal\":%.3f,\"peakRssMb\":%.1f",
        res.ok ? "true" : "false",
        res.cancelled ? "true" : "false",
        res.num_semantic_tokens, res.audio_duration_sec,
        res.sample_rate, res.channels,
        res.time_ar_load_s, res.time_abc_s, res.time_semantic_s, res.time_cond_s,
        res.time_nar_load_s, res.time_nar_s, res.time_vae_load_s, res.time_vae_s,
        res.time_total_s, res.peak_rss_mb);

    std::string json = std::string("{") + nums +
        ",\"error\":\"" + esc(res.error) + "\"" +
        ",\"outputPath\":\"" + esc(res.output_wav_path) + "\"" +
        ",\"abc\":\"" + esc(res.abc_text) + "\"" +
        ",\"backendAr\":\"" + esc(res.active_backend_ar) + "\"" +
        ",\"backendNar\":\"" + esc(res.active_backend_nar) + "\"" +
        ",\"backendVae\":\"" + esc(res.active_backend_vae) + "\"}";

    LOGI("Generation finished ok=%d cancelled=%d sem=%d (%.1f tok/s) arLoad=%.2fs abc=%.2fs sem=%.2fs cond=%.2fs narLoad=%.2fs nar=%.2fs vaeLoad=%.2fs vae=%.2fs total=%.2fs peak=%.1fMiB",
         res.ok ? 1 : 0, res.cancelled ? 1 : 0, res.num_semantic_tokens,
         res.time_semantic_s > 0.0 ? res.num_semantic_tokens / res.time_semantic_s : 0.0,
         res.time_ar_load_s, res.time_abc_s, res.time_semantic_s, res.time_cond_s,
         res.time_nar_load_s, res.time_nar_s, res.time_vae_load_s, res.time_vae_s,
         res.time_total_s, res.peak_rss_mb);

    return env->NewStringUTF(json.c_str());
}

} // extern "C"
