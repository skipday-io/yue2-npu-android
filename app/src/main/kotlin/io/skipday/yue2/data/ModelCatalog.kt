package io.skipday.yue2.data

import android.content.Context
import android.os.Build
import android.os.Environment
import java.io.File

data class QuantTier(
    val id: String,
    val label: String,
    val badge: String,
    val description: String,
    val arFile: String,
    val narFile: String,
    val approxTotalGb: String,
    val recommendedRamGb: Int,
)

object ModelCatalog {
    const val HF_REPO = "skipday/YuE2-3B-GGUF"
    const val HF_REPO_URL = "https://huggingface.co/$HF_REPO"
    const val HF_BASE_URL = "https://huggingface.co/$HF_REPO/resolve/main"
    const val VAE_FILE = "yue2-vae-f16.gguf"

    val tiers: List<QuantTier> = listOf(
        QuantTier(
            id = "q4_0",
            label = "Q4_0",
            badge = "Fastest NPU",
            description = "Smallest & fastest on Hexagon NPU and ARM64 CPU. Good for 6–8 GB RAM phones.",
            arFile = "yue2-ar-q4_0.gguf",
            narFile = "yue2-nar-q4_0.gguf",
            approxTotalGb = "2.2 GB",
            recommendedRamGb = 6,
        ),
        QuantTier(
            id = "q4_k_m",
            label = "Q4_K_M",
            badge = "Balanced",
            description = "Mixed 4/6-bit K-quant for sharper vocals & instrumentation at 4-bit size.",
            arFile = "yue2-ar-q4_k_m.gguf",
            narFile = "yue2-nar-q4_k_m.gguf",
            approxTotalGb = "2.4 GB",
            recommendedRamGb = 8,
        ),
        QuantTier(
            id = "q5_k_m",
            label = "Q5_K_M",
            badge = "Recommended",
            description = "High musical fidelity with low quantization noise. Great default on 8–12 GB phones.",
            arFile = "yue2-ar-q5_k_m.gguf",
            narFile = "yue2-nar-q5_k_m.gguf",
            approxTotalGb = "2.8 GB",
            recommendedRamGb = 8,
        ),
        QuantTier(
            id = "q6_k",
            label = "Q6_K",
            badge = "High Quality",
            description = "Near-F16 acoustic clarity for flagship devices.",
            arFile = "yue2-ar-q6_k.gguf",
            narFile = "yue2-nar-q6_k.gguf",
            approxTotalGb = "3.3 GB",
            recommendedRamGb = 12,
        ),
        QuantTier(
            id = "q8_0",
            label = "Q8_0",
            badge = "Reference",
            description = "Near-lossless 8-bit quantization for 12–16 GB RAM devices.",
            arFile = "yue2-ar-q8_0.gguf",
            narFile = "yue2-nar-q8_0.gguf",
            approxTotalGb = "4.0 GB",
            recommendedRamGb = 12,
        ),
    )

    fun tierById(id: String): QuantTier? = tiers.firstOrNull { it.id == id }

    fun urlFor(fileName: String): String = "$HF_BASE_URL/$fileName"

    fun publicDownloadModelsDir(): File =
        File(Environment.getExternalStoragePublicDirectory(Environment.DIRECTORY_DOWNLOADS), "skipday_yue2")

    fun hasAllFilesAccess(): Boolean =
        Build.VERSION.SDK_INT < Build.VERSION_CODES.R || Environment.isExternalStorageManager()

    fun appModelsDir(context: Context): File {
        val base = context.getExternalFilesDir(null) ?: context.filesDir
        return File(base, "models").apply { mkdirs() }
    }

    fun downloadTargetDir(context: Context): File {
        if (hasAllFilesAccess()) {
            val pub = publicDownloadModelsDir()
            pub.mkdirs()
            if (pub.isDirectory && pub.canWrite()) return pub
        }
        return appModelsDir(context)
    }

    fun scanCandidateDirs(context: Context): List<File> = listOfNotNull(
        publicDownloadModelsDir(),
        appModelsDir(context),
        File(Environment.getExternalStoragePublicDirectory(Environment.DIRECTORY_DOWNLOADS), "yue2"),
        File(context.filesDir, "models"),
    )

    fun findModelFile(context: Context, fileName: String): File? {
        for (dir in scanCandidateDirs(context)) {
            val f = File(dir, fileName)
            if (f.exists() && f.isFile && f.length() > 1024L * 1024L) return f
        }
        return null
    }

    fun isTierInstalled(context: Context, tier: QuantTier): Boolean =
        findModelFile(context, tier.arFile) != null &&
            findModelFile(context, tier.narFile) != null &&
            findModelFile(context, VAE_FILE) != null

    /**
     * Returns total bytes already present (completed files + `.part` files) for an uninstalled tier,
     * or 0L if no partial download exists for this tier's AR/NAR files.
     */
    fun partialDownloadBytes(context: Context, tier: QuantTier): Long {
        if (isTierInstalled(context, tier)) return 0L
        val tierFiles = listOf(tier.arFile, tier.narFile, VAE_FILE)
        var hasTierSpecificProgress = false
        var totalBytes = 0L
        for (name in tierFiles) {
            val completed = findModelFile(context, name)
            if (completed != null) {
                totalBytes += completed.length()
                if (name != VAE_FILE) hasTierSpecificProgress = true
                continue
            }
            for (dir in scanCandidateDirs(context)) {
                val part = File(dir, "$name.part")
                if (part.exists() && part.length() > 0L) {
                    totalBytes += part.length()
                    if (name != VAE_FILE) hasTierSpecificProgress = true
                    break
                }
            }
        }
        return if (hasTierSpecificProgress) totalBytes else 0L
    }
}
