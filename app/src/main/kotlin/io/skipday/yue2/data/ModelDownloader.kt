package io.skipday.yue2.data

import android.content.Context
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import okhttp3.OkHttpClient
import okhttp3.Request
import java.io.File
import java.io.RandomAccessFile
import java.util.concurrent.TimeUnit

data class DownloadProgress(
    val fileName: String,
    val bytesDone: Long,
    val bytesTotal: Long,
    val fileIndex: Int,
    val fileCount: Int,
)

class ModelDownloader(private val context: Context) {
    private val client = OkHttpClient.Builder()
        .connectTimeout(30, TimeUnit.SECONDS)
        .readTimeout(60, TimeUnit.SECONDS)
        .followRedirects(true)
        .build()

    @Volatile
    private var cancelled = false

    fun cancel() {
        cancelled = true
    }

    suspend fun downloadTier(
        tier: QuantTier,
        onProgress: (DownloadProgress) -> Unit,
    ): Result<Unit> = withContext(Dispatchers.IO) {
        cancelled = false
        val files = listOf(tier.arFile, tier.narFile, ModelCatalog.VAE_FILE)
        val dir = ModelCatalog.downloadTargetDir(context)
        try {
            files.forEachIndexed { idx, name ->
                if (cancelled) return@withContext Result.failure(Exception("Cancelled"))
                val existingFile = ModelCatalog.findModelFile(context, name)
                if (existingFile != null) {
                    onProgress(DownloadProgress(name, existingFile.length(), existingFile.length(), idx + 1, files.size))
                    return@forEachIndexed
                }
                val target = File(dir, name)
                val part = File(dir, "$name.part")
                val existing = if (part.exists()) part.length() else 0L
                val reqBuilder = Request.Builder().url(ModelCatalog.urlFor(name))
                if (existing > 0L) {
                    reqBuilder.header("Range", "bytes=$existing-")
                }
                client.newCall(reqBuilder.build()).execute().use { resp ->
                    if (!resp.isSuccessful && resp.code != 206) {
                        throw Exception("HTTP ${resp.code} downloading $name")
                    }
                    val body = resp.body ?: throw Exception("Empty body for $name")
                    val isResume = resp.code == 206 && existing > 0L
                    val total = if (isResume) existing + body.contentLength() else body.contentLength()
                    RandomAccessFile(part, "rw").use { raf ->
                        if (isResume) raf.seek(existing) else raf.setLength(0L)
                        var done = if (isResume) existing else 0L
                        val buf = ByteArray(128 * 1024)
                        val input = body.byteStream()
                        var lastEmit = 0L
                        while (true) {
                            if (cancelled) throw Exception("Cancelled")
                            val read = input.read(buf)
                            if (read <= 0) break
                            raf.write(buf, 0, read)
                            done += read
                            val now = System.currentTimeMillis()
                            if (now - lastEmit > 150L || (total > 0 && done >= total)) {
                                lastEmit = now
                                onProgress(DownloadProgress(name, done, total, idx + 1, files.size))
                            }
                        }
                    }
                }
                if (!part.renameTo(target)) {
                    part.copyTo(target, overwrite = true)
                    part.delete()
                }
            }
            Result.success(Unit)
        } catch (t: Throwable) {
            Result.failure(t)
        }
    }

    fun deleteTierFiles(tier: QuantTier) {
        for (dir in ModelCatalog.scanCandidateDirs(context)) {
            File(dir, tier.arFile).delete()
            File(dir, tier.narFile).delete()
            File(dir, "${tier.arFile}.part").delete()
            File(dir, "${tier.narFile}.part").delete()
        }
    }
}
