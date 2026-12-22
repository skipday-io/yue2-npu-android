package io.skipday.yue2.data

import android.content.Context
import android.net.ConnectivityManager
import android.net.Network
import android.net.NetworkCapabilities
import android.os.StatFs
import android.util.Log
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.delay
import kotlinx.coroutines.withContext
import kotlinx.coroutines.withTimeoutOrNull
import okhttp3.Call
import okhttp3.OkHttpClient
import okhttp3.Request
import org.json.JSONObject
import java.io.File
import java.io.IOException
import java.io.RandomAccessFile
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicReference

enum class DownloadStatus {
    IDLE,
    DOWNLOADING,
    WAITING_NETWORK,
    PAUSED,
    COMPLETED,
    ERROR,
}

data class DownloadProgress(
    val tierId: String = "",
    val tierLabel: String = "",
    val status: DownloadStatus = DownloadStatus.IDLE,
    val fileName: String = "",
    val bytesDone: Long = 0L,
    val bytesTotal: Long = 0L,
    val fileIndex: Int = 0,
    val fileCount: Int = 0,
    val speedBytesPerSec: Long = 0L,
    val etaSeconds: Long = -1L,
    val attempt: Int = 0,
    val statusDetail: String = "",
    val error: String? = null,
) {
    val fraction: Float
        get() = if (bytesTotal > 0L) (bytesDone.toFloat() / bytesTotal.toFloat()).coerceIn(0f, 1f) else 0f
}

class DownloadPausedException : Exception("Paused")
class DownloadCancelledException : Exception("Cancelled")

private data class PartMeta(
    val expectedTotal: Long,
    val etag: String?,
    val lastModified: String?,
)

class ModelDownloader(private val context: Context) {
    private val client = OkHttpClient.Builder()
        .connectTimeout(25, TimeUnit.SECONDS)
        .readTimeout(45, TimeUnit.SECONDS)
        .writeTimeout(30, TimeUnit.SECONDS)
        .followRedirects(true)
        .followSslRedirects(true)
        .retryOnConnectionFailure(true)
        .build()

    private val pausedFlag = AtomicBoolean(false)
    private val cancelledFlag = AtomicBoolean(false)
    private val activeCall = AtomicReference<Call?>(null)

    fun pause() {
        pausedFlag.set(true)
        activeCall.getAndSet(null)?.cancel()
    }

    fun cancel() {
        cancelledFlag.set(true)
        activeCall.getAndSet(null)?.cancel()
    }

    private fun checkControlFlags() {
        if (cancelledFlag.get()) throw DownloadCancelledException()
        if (pausedFlag.get()) throw DownloadPausedException()
    }

    suspend fun downloadTier(
        tier: QuantTier,
        onProgress: (DownloadProgress) -> Unit,
    ): Result<Unit> = withContext(Dispatchers.IO) {
        pausedFlag.set(false)
        cancelledFlag.set(false)

        val files = listOf(tier.arFile, tier.narFile, ModelCatalog.VAE_FILE)
        val dir = ModelCatalog.downloadTargetDir(context).apply { mkdirs() }

        try {
            files.forEachIndexed { idx, name ->
                checkControlFlags()
                val existingComplete = ModelCatalog.findModelFile(context, name)
                if (existingComplete != null && hasValidGgufHeader(existingComplete)) {
                    val len = existingComplete.length()
                    onProgress(
                        DownloadProgress(
                            tierId = tier.id,
                            tierLabel = tier.label,
                            status = DownloadStatus.DOWNLOADING,
                            fileName = name,
                            bytesDone = len,
                            bytesTotal = len,
                            fileIndex = idx + 1,
                            fileCount = files.size,
                            statusDetail = "Verified existing file",
                        )
                    )
                    return@forEachIndexed
                }

                downloadSingleFileWithRetry(
                    tier = tier,
                    dir = dir,
                    fileName = name,
                    fileIndex = idx + 1,
                    fileCount = files.size,
                    onProgress = onProgress,
                )
            }
            Result.success(Unit)
        } catch (e: DownloadPausedException) {
            Result.failure(e)
        } catch (e: DownloadCancelledException) {
            Result.failure(e)
        } catch (e: CancellationException) {
            throw e
        } catch (t: Throwable) {
            Log.e(TAG, "downloadTier(${tier.id}) failed", t)
            Result.failure(t)
        }
    }

    private suspend fun downloadSingleFileWithRetry(
        tier: QuantTier,
        dir: File,
        fileName: String,
        fileIndex: Int,
        fileCount: Int,
        onProgress: (DownloadProgress) -> Unit,
    ) {
        val target = File(dir, fileName)
        val part = File(dir, "$fileName.part")
        val metaFile = File(dir, "$fileName.part.meta")
        val url = ModelCatalog.urlFor(fileName)

        var attempt = 0
        val maxRetries = 15

        while (true) {
            checkControlFlags()

            if (!isNetworkAvailable()) {
                val existingBytes = if (part.exists()) part.length() else 0L
                val meta = readMeta(metaFile)
                onProgress(
                    DownloadProgress(
                        tierId = tier.id,
                        tierLabel = tier.label,
                        status = DownloadStatus.WAITING_NETWORK,
                        fileName = fileName,
                        bytesDone = existingBytes,
                        bytesTotal = meta?.expectedTotal ?: 0L,
                        fileIndex = fileIndex,
                        fileCount = fileCount,
                        attempt = attempt,
                        statusDetail = "Waiting for network...",
                    )
                )
                waitForNetworkOrControl()
                checkControlFlags()
            }

            try {
                attemptDownloadOnce(
                    tier = tier,
                    url = url,
                    target = target,
                    part = part,
                    metaFile = metaFile,
                    fileName = fileName,
                    fileIndex = fileIndex,
                    fileCount = fileCount,
                    attempt = attempt,
                    onProgress = onProgress,
                )
                return
            } catch (e: DownloadPausedException) {
                throw e
            } catch (e: DownloadCancelledException) {
                throw e
            } catch (e: CancellationException) {
                throw e
            } catch (e: FatalDownloadException) {
                throw e
            } catch (e: IOException) {
                checkControlFlags()
                attempt++
                if (attempt > maxRetries) {
                    throw IOException("Failed after $maxRetries retries: ${e.message}", e)
                }
                val backoffMs = (2000L * (1L shl (attempt - 1).coerceAtMost(4))).coerceAtMost(30_000L)
                val existingBytes = if (part.exists()) part.length() else 0L
                val meta = readMeta(metaFile)
                val offline = !isNetworkAvailable()
                onProgress(
                    DownloadProgress(
                        tierId = tier.id,
                        tierLabel = tier.label,
                        status = DownloadStatus.WAITING_NETWORK,
                        fileName = fileName,
                        bytesDone = existingBytes,
                        bytesTotal = meta?.expectedTotal ?: 0L,
                        fileIndex = fileIndex,
                        fileCount = fileCount,
                        attempt = attempt,
                        statusDetail = if (offline) {
                            "Network lost · waiting to resume..."
                        } else {
                            "Reconnecting (retry $attempt/$maxRetries)..."
                        },
                    )
                )
                if (offline) {
                    waitForNetworkOrControl()
                } else {
                    sleepInterruptible(backoffMs)
                }
            }
        }
    }

    private fun attemptDownloadOnce(
        tier: QuantTier,
        url: String,
        target: File,
        part: File,
        metaFile: File,
        fileName: String,
        fileIndex: Int,
        fileCount: Int,
        attempt: Int,
        onProgress: (DownloadProgress) -> Unit,
    ) {
        checkControlFlags()

        var existing = if (part.exists() && part.isFile) part.length() else 0L
        val savedMeta = readMeta(metaFile)

        // If partial file already matches expected total & valid GGUF header, finalize directly!
        if (existing > 0L && savedMeta != null && savedMeta.expectedTotal > 0L && existing == savedMeta.expectedTotal) {
            if (hasValidGgufHeader(part)) {
                finalizePartFile(part, target, metaFile)
                onProgress(
                    DownloadProgress(
                        tierId = tier.id,
                        tierLabel = tier.label,
                        status = DownloadStatus.DOWNLOADING,
                        fileName = fileName,
                        bytesDone = existing,
                        bytesTotal = existing,
                        fileIndex = fileIndex,
                        fileCount = fileCount,
                        statusDetail = "Verified resumed file",
                    )
                )
                return
            } else {
                part.delete()
                metaFile.delete()
                existing = 0L
            }
        }

        // If partial file somehow exceeds expected size, reset cleanly
        if (existing > 0L && savedMeta != null && savedMeta.expectedTotal > 0L && existing > savedMeta.expectedTotal) {
            part.delete()
            metaFile.delete()
            existing = 0L
        }

        val reqBuilder = Request.Builder()
            .url(url)
            .header("User-Agent", "Alunan-Android/1.0")
            .header("Accept-Encoding", "identity")

        if (existing > 0L) {
            reqBuilder.header("Range", "bytes=$existing-")
            savedMeta?.etag?.takeIf { it.isNotBlank() }?.let {
                reqBuilder.header("If-Range", it)
            }
        }

        val call = client.newCall(reqBuilder.build())
        activeCall.set(call)

        try {
            call.execute().use { resp ->
                checkControlFlags()

                val code = resp.code
                if (code == 416) {
                    val rangeTotal = parseContentRangeTotal(resp.header("Content-Range"))
                    if (rangeTotal != null && existing == rangeTotal && hasValidGgufHeader(part)) {
                        finalizePartFile(part, target, metaFile)
                        return
                    }
                    // Corrupted offset — restart file cleanly
                    part.delete()
                    metaFile.delete()
                    throw IOException("HTTP 416 range mismatch, resetting partial file")
                }

                if (code == 429 || code in 500..599) {
                    throw IOException("Transient HTTP $code for $fileName")
                }

                if (code != 200 && code != 206) {
                    throw FatalDownloadException("HTTP $code downloading $fileName")
                }

                val body = resp.body ?: throw IOException("Empty response body for $fileName")
                val contentLength = body.contentLength()
                val etag = resp.header("ETag")
                val lastMod = resp.header("Last-Modified")

                val isResume: Boolean
                val totalBytes: Long
                val startOffset: Long

                if (code == 206 && existing > 0L) {
                    val cr = parseContentRange(resp.header("Content-Range"))
                    if (cr != null && cr.first == existing) {
                        isResume = true
                        startOffset = existing
                        totalBytes = cr.second
                    } else if (cr == null && contentLength > 0L) {
                        isResume = true
                        startOffset = existing
                        totalBytes = existing + contentLength
                    } else {
                        // Unexpected range start -> restart cleanly
                        part.delete()
                        metaFile.delete()
                        throw IOException("Server returned mismatched Content-Range")
                    }
                } else {
                    // 200 OK: full download from 0
                    isResume = false
                    startOffset = 0L
                    totalBytes = if (contentLength > 0L) contentLength else (savedMeta?.expectedTotal ?: -1L)
                }

                // Pre-check disk space before writing
                if (totalBytes > 0L) {
                    val remainingNeeded = (totalBytes - startOffset).coerceAtLeast(0L) + (32L * 1024L * 1024L)
                    val available = availableBytes(part.parentFile ?: context.filesDir)
                    if (available in 1 until remainingNeeded) {
                        val needMb = remainingNeeded / (1024 * 1024)
                        val availMb = available / (1024 * 1024)
                        throw FatalDownloadException(
                            "Insufficient storage for $fileName (need ~${needMb} MB, ${availMb} MB free)"
                        )
                    }
                }

                writeMeta(metaFile, PartMeta(totalBytes, etag, lastMod))

                RandomAccessFile(part, "rw").use { raf ->
                    if (isResume) {
                        raf.seek(startOffset)
                    } else {
                        raf.setLength(0L)
                        raf.seek(0L)
                    }

                    var done = startOffset
                    val buf = ByteArray(128 * 1024)
                    val input = body.byteStream()

                    var lastEmitMs = 0L
                    var speedWindowStartMs = System.currentTimeMillis()
                    var speedWindowBytes = 0L
                    var currentSpeed = 0L

                    onProgress(
                        DownloadProgress(
                            tierId = tier.id,
                            tierLabel = tier.label,
                            status = DownloadStatus.DOWNLOADING,
                            fileName = fileName,
                            bytesDone = done,
                            bytesTotal = totalBytes.coerceAtLeast(0L),
                            fileIndex = fileIndex,
                            fileCount = fileCount,
                            speedBytesPerSec = 0L,
                            etaSeconds = -1L,
                            attempt = attempt,
                            statusDetail = if (isResume) "Resuming from ${startOffset / (1024 * 1024)} MB..." else "Downloading...",
                        )
                    )

                    while (true) {
                        checkControlFlags()
                        val read = input.read(buf)
                        if (read <= 0) break
                        raf.write(buf, 0, read)
                        done += read
                        speedWindowBytes += read

                        val now = System.currentTimeMillis()
                        val elapsed = now - speedWindowStartMs
                        if (elapsed >= 800L) {
                            val instantSpeed = (speedWindowBytes * 1000L) / elapsed
                            currentSpeed = if (currentSpeed == 0L) instantSpeed else (currentSpeed * 7 + instantSpeed * 3) / 10
                            speedWindowStartMs = now
                            speedWindowBytes = 0L
                        }

                        if (now - lastEmitMs >= 200L || (totalBytes > 0L && done >= totalBytes)) {
                            lastEmitMs = now
                            val eta = if (totalBytes > 0L && currentSpeed > 0L) {
                                ((totalBytes - done).coerceAtLeast(0L) / currentSpeed)
                            } else {
                                -1L
                            }
                            onProgress(
                                DownloadProgress(
                                    tierId = tier.id,
                                    tierLabel = tier.label,
                                    status = DownloadStatus.DOWNLOADING,
                                    fileName = fileName,
                                    bytesDone = done,
                                    bytesTotal = totalBytes.coerceAtLeast(0L),
                                    fileIndex = fileIndex,
                                    fileCount = fileCount,
                                    speedBytesPerSec = currentSpeed,
                                    etaSeconds = eta,
                                    attempt = attempt,
                                    statusDetail = if (isResume) "Resumed" else "Downloading",
                                )
                            )
                        }
                    }

                    // Flush buffered file descriptor to disk before closing
                    raf.fd.sync()

                    // Verify exact byte count if server provided Content-Length
                    if (totalBytes > 0L && done != totalBytes) {
                        throw IOException("Truncated stream ($done / $totalBytes bytes)")
                    }
                }

                // Verify GGUF magic header ("GGUF") before committing
                if (!hasValidGgufHeader(part)) {
                    part.delete()
                    metaFile.delete()
                    throw FatalDownloadException("Downloaded file $fileName failed GGUF header verification")
                }

                finalizePartFile(part, target, metaFile)
            }
        } finally {
            activeCall.compareAndSet(call, null)
        }
    }

    private fun finalizePartFile(part: File, target: File, metaFile: File) {
        if (target.exists()) target.delete()
        if (!part.renameTo(target)) {
            part.copyTo(target, overwrite = true)
            part.delete()
        }
        metaFile.delete()
    }

    private fun hasValidGgufHeader(file: File): Boolean {
        if (!file.exists() || file.length() < 16L) return false
        return try {
            RandomAccessFile(file, "r").use { raf ->
                val magic = ByteArray(4)
                if (raf.read(magic) != 4) return false
                magic[0] == 'G'.code.toByte() &&
                    magic[1] == 'G'.code.toByte() &&
                    magic[2] == 'U'.code.toByte() &&
                    magic[3] == 'F'.code.toByte()
            }
        } catch (_: Throwable) {
            false
        }
    }

    private fun parseContentRange(header: String?): Pair<Long, Long>? {
        if (header.isNullOrBlank()) return null
        // Format: "bytes 12345-99999/100000"
        val match = Regex("bytes\\s+(\\d+)-(\\d+)/(\\d+)", RegexOption.IGNORE_CASE).find(header) ?: return null
        val start = match.groupValues[1].toLongOrNull() ?: return null
        val total = match.groupValues[3].toLongOrNull() ?: return null
        return start to total
    }

    private fun parseContentRangeTotal(header: String?): Long? {
        if (header.isNullOrBlank()) return null
        // Format: "bytes */100000"
        val match = Regex("bytes\\s+\\*/(\\d+)", RegexOption.IGNORE_CASE).find(header) ?: return null
        return match.groupValues[1].toLongOrNull()
    }

    private fun availableBytes(dir: File): Long = try {
        val stat = StatFs(dir.absolutePath)
        stat.availableBytes
    } catch (_: Throwable) {
        -1L
    }

    private fun isNetworkAvailable(): Boolean {
        return try {
            val cm = context.getSystemService(ConnectivityManager::class.java) ?: return true
            val network = cm.activeNetwork ?: return false
            val caps = cm.getNetworkCapabilities(network) ?: return false
            caps.hasCapability(NetworkCapabilities.NET_CAPABILITY_INTERNET) &&
                caps.hasCapability(NetworkCapabilities.NET_CAPABILITY_VALIDATED)
        } catch (_: Throwable) {
            true
        }
    }

    private suspend fun waitForNetworkOrControl() {
        val cm = context.getSystemService(ConnectivityManager::class.java)
        if (cm == null) {
            sleepInterruptible(3000L)
            return
        }
        val restored = CompletableDeferred<Unit>()
        val callback = object : ConnectivityManager.NetworkCallback() {
            override fun onAvailable(network: Network) {
                restored.complete(Unit)
            }

            override fun onCapabilitiesChanged(network: Network, caps: NetworkCapabilities) {
                if (caps.hasCapability(NetworkCapabilities.NET_CAPABILITY_INTERNET) &&
                    caps.hasCapability(NetworkCapabilities.NET_CAPABILITY_VALIDATED)
                ) {
                    restored.complete(Unit)
                }
            }
        }
        try {
            cm.registerDefaultNetworkCallback(callback)
            // Poll control flags every 500ms while waiting for network restoration
            while (!restored.isCompleted) {
                checkControlFlags()
                if (isNetworkAvailable()) break
                withTimeoutOrNull(500L) { restored.await() }
            }
            // Brief settle delay after network reconnects before opening socket
            if (!pausedFlag.get() && !cancelledFlag.get()) {
                delay(750L)
            }
        } catch (_: SecurityException) {
            sleepInterruptible(3000L)
        } finally {
            try {
                cm.unregisterNetworkCallback(callback)
            } catch (_: Throwable) {
            }
        }
    }

    private suspend fun sleepInterruptible(durationMs: Long) {
        var remaining = durationMs
        while (remaining > 0L) {
            checkControlFlags()
            val step = remaining.coerceAtMost(250L)
            delay(step)
            remaining -= step
        }
    }

    private fun readMeta(file: File): PartMeta? {
        if (!file.exists()) return null
        return try {
            val o = JSONObject(file.readText())
            PartMeta(
                expectedTotal = o.optLong("expectedTotal", -1L),
                etag = o.optString("etag", "").takeIf { it.isNotBlank() },
                lastModified = o.optString("lastModified", "").takeIf { it.isNotBlank() },
            )
        } catch (_: Throwable) {
            null
        }
    }

    private fun writeMeta(file: File, meta: PartMeta) {
        try {
            val o = JSONObject()
                .put("expectedTotal", meta.expectedTotal)
                .put("etag", meta.etag ?: "")
                .put("lastModified", meta.lastModified ?: "")
            file.writeText(o.toString())
        } catch (_: Throwable) {
        }
    }

    fun deleteTierFiles(tier: QuantTier) {
        for (dir in ModelCatalog.scanCandidateDirs(context)) {
            File(dir, tier.arFile).delete()
            File(dir, tier.narFile).delete()
            File(dir, "${tier.arFile}.part").delete()
            File(dir, "${tier.narFile}.part").delete()
            File(dir, "${tier.arFile}.part.meta").delete()
            File(dir, "${tier.narFile}.part.meta").delete()
        }
    }

    fun clearPartialFiles(tier: QuantTier) {
        for (dir in ModelCatalog.scanCandidateDirs(context)) {
            File(dir, "${tier.arFile}.part").delete()
            File(dir, "${tier.narFile}.part").delete()
            File(dir, "${tier.arFile}.part.meta").delete()
            File(dir, "${tier.narFile}.part.meta").delete()
            File(dir, "${ModelCatalog.VAE_FILE}.part").delete()
            File(dir, "${ModelCatalog.VAE_FILE}.part.meta").delete()
        }
    }

    private class FatalDownloadException(msg: String) : Exception(msg)

    companion object {
        private const val TAG = "ModelDownloader"
    }
}
