package io.skipday.yue2.engine

import android.content.Context
import android.util.Log
import org.json.JSONObject

data class BackendInfo(
    val kind: String,        // "NPU", "GPU", "CPU"
    val name: String,        // e.g. "HTP0", "Vulkan0", "CPU"
    val description: String,
)

data class GenerateConfig(
    val arModelPath: String,
    val narModelPath: String,
    val vaeModelPath: String,
    val outputWavPath: String,
    val style: String,
    val lyrics: String,
    val abcOverride: String = "",
    val cotMode: Int = 0,         // 0=OFF, 1=MELODY, 2=FULL
    val maxDurationSec: Float = 30f,
    val seed: Long = 42L,
    val samplerType: Int = 2,     // 0=EULER, 1=DPM2, 2=DPM2M
    val steps: Int = 16,
    val temperature: Float = 1.0f,
    val topP: Float = 0.95f,
    val topK: Int = 100,
    val repPenalty: Float = 1.2f,
    val cfgScale: Float = -1.0f,  // <0 auto: 1.01 off, 1.0 cot
    val backendPref: Int = 0,     // 0=AUTO, 1=NPU, 2=GPU, 3=CPU
    val kvType: Int = 2,          // 0=F16, 1=Q8_0, 2=AUTO
    val nThreads: Int = 0,
)

data class GenerateResult(
    val ok: Boolean,
    val cancelled: Boolean,
    val error: String,
    val outputPath: String,
    val abc: String,
    val backendAr: String,
    val backendNar: String,
    val backendVae: String,
    val numSemantic: Int,
    val durationSec: Float,
    val sampleRate: Int,
    val channels: Int,
    val tArLoad: Double,
    val tAbc: Double,
    val tSem: Double,
    val tCond: Double,
    val tNarLoad: Double,
    val tNar: Double,
    val tVaeLoad: Double,
    val tVae: Double,
    val tTotal: Double,
    val peakRssMb: Double,
)

enum class EngineStage(val id: Int, val label: String) {
    IDLE(0, "Idle"),
    LOADING_AR(1, "Loading AR model"),
    GENERATING_ABC(2, "Planning ABC score"),
    GENERATING_SEMANTIC(3, "Generating music tokens"),
    EXTRACTING_CONDITIONING(4, "Conditioning acoustic KV"),
    LOADING_NAR(5, "Loading NAR model"),
    DIFFUSION(6, "Synthesizing acoustics"),
    LOADING_VAE(7, "Loading Audio VAE"),
    DECODING_AUDIO(8, "Decoding 48 kHz audio"),
    WRITING_WAV(9, "Saving WAV"),
    DONE(10, "Done"),
    CANCELLED(11, "Cancelled"),
    ERROR(12, "Error");

    companion object {
        fun fromId(id: Int): EngineStage = entries.firstOrNull { it.id == id } ?: IDLE
    }
}

interface ProgressListener {
    fun onProgress(stage: Int, current: Int, total: Int, tokensPerSec: Float, activeBackend: String, message: String)
}

object Yue2Engine {
    private const val TAG = "YuE2Engine"

    @Volatile
    private var loaded = false

    @Volatile
    private var envInitialized = false

    var loadError: String? = null
        private set

    fun ensureLoaded(context: Context): Boolean {
        if (!loaded) {
            synchronized(this) {
                if (!loaded) {
                    try {
                        System.loadLibrary("c++_shared")
                        System.loadLibrary("ggml-base")
                        System.loadLibrary("ggml-cpu")
                        // Optional accelerators may fail on older devices without Vulkan/FastRPC
                        try { System.loadLibrary("ggml-vulkan") } catch (t: Throwable) { Log.w(TAG, "Vulkan unavailable: ${t.message}") }
                        try { System.loadLibrary("ggml-hexagon") } catch (t: Throwable) { Log.w(TAG, "Hexagon unavailable: ${t.message}") }
                        System.loadLibrary("ggml")
                        System.loadLibrary("llama")
                        System.loadLibrary("yue2_jni")
                        loaded = true
                        loadError = null
                    } catch (t: Throwable) {
                        loadError = t.message ?: t.javaClass.simpleName
                        Log.e(TAG, "Failed loading native engine", t)
                        return false
                    }
                }
            }
        }
        if (!envInitialized) {
            synchronized(this) {
                if (!envInitialized) {
                    try {
                        nativeInitEnv(context.applicationInfo.nativeLibraryDir)
                        envInitialized = true
                    } catch (t: Throwable) {
                        Log.e(TAG, "nativeInitEnv failed", t)
                    }
                }
            }
        }
        return loaded
    }

    fun detectBackends(context: Context): List<BackendInfo> {
        if (!ensureLoaded(context)) return emptyList()
        return try {
            nativeDetectBackends().mapNotNull { raw ->
                val parts = raw.split("|", limit = 3)
                if (parts.size == 3) BackendInfo(parts[0], parts[1], parts[2]) else null
            }
        } catch (t: Throwable) {
            Log.e(TAG, "detectBackends failed", t)
            emptyList()
        }
    }

    fun generateMusic(context: Context, config: GenerateConfig, listener: ProgressListener): GenerateResult {
        if (!ensureLoaded(context)) {
            return GenerateResult(
                ok = false, cancelled = false, error = "Native engine unavailable: $loadError",
                outputPath = "", abc = "", backendAr = "", backendNar = "", backendVae = "",
                numSemantic = 0, durationSec = 0f, sampleRate = 48000, channels = 2,
                tArLoad = 0.0, tAbc = 0.0, tSem = 0.0, tCond = 0.0,
                tNarLoad = 0.0, tNar = 0.0, tVaeLoad = 0.0, tVae = 0.0,
                tTotal = 0.0, peakRssMb = 0.0,
            )
        }
        val raw = nativeGenerateMusic(config, listener)
        val obj = JSONObject(raw)
        return GenerateResult(
            ok = obj.optBoolean("ok", false),
            cancelled = obj.optBoolean("cancelled", false),
            error = obj.optString("error", ""),
            outputPath = obj.optString("outputPath", ""),
            abc = obj.optString("abc", ""),
            backendAr = obj.optString("backendAr", ""),
            backendNar = obj.optString("backendNar", ""),
            backendVae = obj.optString("backendVae", ""),
            numSemantic = obj.optInt("numSemantic", 0),
            durationSec = obj.optDouble("durationSec", 0.0).toFloat(),
            sampleRate = obj.optInt("sampleRate", 48000),
            channels = obj.optInt("channels", 2),
            tArLoad = obj.optDouble("tArLoad", 0.0),
            tAbc = obj.optDouble("tAbc", 0.0),
            tSem = obj.optDouble("tSem", 0.0),
            tCond = obj.optDouble("tCond", 0.0),
            tNarLoad = obj.optDouble("tNarLoad", 0.0),
            tNar = obj.optDouble("tNar", 0.0),
            tVaeLoad = obj.optDouble("tVaeLoad", 0.0),
            tVae = obj.optDouble("tVae", 0.0),
            tTotal = obj.optDouble("tTotal", 0.0),
            peakRssMb = obj.optDouble("peakRssMb", 0.0),
        )
    }

    fun cancel() {
        if (loaded) {
            nativeCancel()
        }
    }

    private external fun nativeInitEnv(nativeLibDir: String)
    private external fun nativeDetectBackends(): Array<String>
    private external fun nativeGenerateMusic(config: GenerateConfig, listener: ProgressListener): String
    private external fun nativeCancel()
}
