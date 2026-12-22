package io.skipday.yue2.service

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Context
import android.content.Intent
import android.content.pm.ServiceInfo
import android.net.wifi.WifiManager
import android.os.Build
import android.os.IBinder
import android.os.PowerManager
import androidx.core.app.NotificationCompat
import io.skipday.yue2.MainActivity
import io.skipday.yue2.data.DownloadCancelledException
import io.skipday.yue2.data.DownloadPausedException
import io.skipday.yue2.data.DownloadProgress
import io.skipday.yue2.data.DownloadStatus
import io.skipday.yue2.data.ModelCatalog
import io.skipday.yue2.data.ModelDownloader
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.launch

class DownloadService : Service() {
    private val serviceScope = CoroutineScope(SupervisorJob() + Dispatchers.IO)
    private lateinit var downloader: ModelDownloader
    private var downloadJob: Job? = null
    private var wakeLock: PowerManager.WakeLock? = null
    private var wifiLock: WifiManager.WifiLock? = null
    private var lastNotifUpdateMs: Long = 0L

    override fun onCreate() {
        super.onCreate()
        downloader = ModelDownloader(applicationContext)
        ensureChannels()
    }

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        when (intent?.action) {
            ACTION_START -> {
                val tierId = intent.getStringExtra(EXTRA_TIER_ID) ?: return START_NOT_STICKY
                startTierDownload(tierId)
            }
            ACTION_PAUSE -> {
                pauseCurrentDownload()
            }
            ACTION_RESUME -> {
                val tierId = intent.getStringExtra(EXTRA_TIER_ID) ?: _state.value.tierId
                if (tierId.isNotBlank()) {
                    startTierDownload(tierId)
                }
            }
            ACTION_CANCEL -> {
                val clearPartial = intent.getBooleanExtra(EXTRA_CLEAR_PARTIAL, false)
                cancelCurrentDownload(clearPartial)
            }
        }
        return START_NOT_STICKY
    }

    private fun startTierDownload(tierId: String) {
        val tier = ModelCatalog.tierById(tierId) ?: return
        if (downloadJob?.isActive == true && _state.value.tierId == tierId) return

        downloadJob?.cancel()
        acquireLocks()

        val initial = DownloadProgress(
            tierId = tier.id,
            tierLabel = tier.label,
            status = DownloadStatus.DOWNLOADING,
            fileName = tier.arFile,
            fileIndex = 1,
            fileCount = 3,
            statusDetail = "Connecting to Hugging Face...",
        )
        _state.value = initial
        startForegroundCompat(buildProgressNotification(initial))

        downloadJob = serviceScope.launch {
            val result = downloader.downloadTier(tier) { progress ->
                _state.value = progress
                val now = System.currentTimeMillis()
                val forceUpdate = progress.status == DownloadStatus.WAITING_NETWORK ||
                    (progress.bytesTotal > 0L && progress.bytesDone >= progress.bytesTotal)
                if (forceUpdate || now - lastNotifUpdateMs >= 450L) {
                    lastNotifUpdateMs = now
                    notifyProgress(progress)
                }
            }

            releaseLocks()

            result.onSuccess {
                val doneState = _state.value.copy(
                    status = DownloadStatus.COMPLETED,
                    speedBytesPerSec = 0L,
                    etaSeconds = 0L,
                    statusDetail = "Download complete",
                    error = null,
                )
                _state.value = doneState
                stopForeground(STOP_FOREGROUND_REMOVE)
                postCompletionNotification(
                    title = "Alunan · YuE2 ${tier.label} Ready",
                    text = "All model weights verified and ready for synthesis.",
                    isError = false,
                    tierId = tier.id,
                )
                stopSelf()
            }.onFailure { err ->
                when (err) {
                    is DownloadPausedException -> {
                        val pausedState = _state.value.copy(
                            status = DownloadStatus.PAUSED,
                            speedBytesPerSec = 0L,
                            etaSeconds = -1L,
                            statusDetail = "Paused · Tap Resume to continue",
                            error = null,
                        )
                        _state.value = pausedState
                        stopForeground(STOP_FOREGROUND_REMOVE)
                        postPausedNotification(pausedState)
                        stopSelf()
                    }
                    is DownloadCancelledException -> {
                        _state.value = DownloadProgress()
                        cancelAllNotifications()
                        stopForeground(STOP_FOREGROUND_REMOVE)
                        stopSelf()
                    }
                    else -> {
                        val msg = err.message ?: "Download failed"
                        val errState = _state.value.copy(
                            status = DownloadStatus.ERROR,
                            speedBytesPerSec = 0L,
                            etaSeconds = -1L,
                            statusDetail = "Interrupted",
                            error = msg,
                        )
                        _state.value = errState
                        stopForeground(STOP_FOREGROUND_REMOVE)
                        postCompletionNotification(
                            title = "Alunan · YuE2 ${tier.label} Download Failed",
                            text = msg,
                            isError = true,
                            tierId = tier.id,
                        )
                        stopSelf()
                    }
                }
            }
        }
    }

    private fun pauseCurrentDownload() {
        if (downloadJob?.isActive == true) {
            downloader.pause()
        } else {
            stopForeground(STOP_FOREGROUND_REMOVE)
            stopSelf()
        }
    }

    private fun cancelCurrentDownload(clearPartial: Boolean) {
        val currentTierId = _state.value.tierId
        downloader.cancel()
        downloadJob?.cancel()
        if (clearPartial && currentTierId.isNotBlank()) {
            ModelCatalog.tierById(currentTierId)?.let { downloader.clearPartialFiles(it) }
        }
        _state.value = DownloadProgress()
        releaseLocks()
        cancelAllNotifications()
        stopForeground(STOP_FOREGROUND_REMOVE)
        stopSelf()
    }

    private fun startForegroundCompat(notification: Notification) {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            startForeground(NOTIF_ID_PROGRESS, notification, ServiceInfo.FOREGROUND_SERVICE_TYPE_DATA_SYNC)
        } else {
            startForeground(NOTIF_ID_PROGRESS, notification)
        }
    }

    private fun notifyProgress(progress: DownloadProgress) {
        val nm = getSystemService(NotificationManager::class.java)
        nm.notify(NOTIF_ID_PROGRESS, buildProgressNotification(progress))
    }

    private fun buildProgressNotification(p: DownloadProgress): Notification {
        val openIntent = PendingIntent.getActivity(
            this, 10, Intent(this, MainActivity::class.java),
            PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT,
        )
        val pauseIntent = PendingIntent.getService(
            this, 11, Intent(this, DownloadService::class.java).setAction(ACTION_PAUSE),
            PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT,
        )
        val cancelIntent = PendingIntent.getService(
            this, 12,
            Intent(this, DownloadService::class.java)
                .setAction(ACTION_CANCEL)
                .putExtra(EXTRA_CLEAR_PARTIAL, false),
            PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT,
        )

        val indeterminate = p.status == DownloadStatus.WAITING_NETWORK || p.bytesTotal <= 0L
        val pct = (p.fraction * 100f).toInt().coerceIn(0, 100)

        val title = when (p.status) {
            DownloadStatus.WAITING_NETWORK -> "YuE2 ${p.tierLabel} · Waiting for Network"
            else -> "Downloading YuE2 ${p.tierLabel} (${p.fileIndex}/${p.fileCount})"
        }

        val detail = when (p.status) {
            DownloadStatus.WAITING_NETWORK -> p.statusDetail.ifBlank { "Network dropped · auto-resuming when online" }
            else -> {
                val mbDone = p.bytesDone / (1024 * 1024)
                val mbTotal = p.bytesTotal / (1024 * 1024)
                val speedStr = if (p.speedBytesPerSec > 0L) {
                    " · %.1f MB/s".format(p.speedBytesPerSec / (1024f * 1024f))
                } else ""
                val etaStr = if (p.etaSeconds > 0L) " · ${formatEta(p.etaSeconds)}" else ""
                if (mbTotal > 0L) {
                    "${p.fileName} ($mbDone/$mbTotal MB · $pct%$speedStr$etaStr)"
                } else {
                    "${p.fileName} ($mbDone MB$speedStr)"
                }
            }
        }

        return NotificationCompat.Builder(this, CHANNEL_PROGRESS)
            .setSmallIcon(android.R.drawable.stat_sys_download)
            .setContentTitle(title)
            .setContentText(detail)
            .setStyle(NotificationCompat.BigTextStyle().bigText(detail))
            .setProgress(if (indeterminate) 0 else 100, pct, indeterminate)
            .setOngoing(true)
            .setOnlyAlertOnce(true)
            .setContentIntent(openIntent)
            .addAction(android.R.drawable.ic_media_pause, "Pause", pauseIntent)
            .addAction(android.R.drawable.ic_menu_close_clear_cancel, "Cancel", cancelIntent)
            .build()
    }

    private fun postPausedNotification(p: DownloadProgress) {
        val openIntent = PendingIntent.getActivity(
            this, 13, Intent(this, MainActivity::class.java),
            PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT,
        )
        val resumeIntent = PendingIntent.getForegroundService(
            this, 14,
            Intent(this, DownloadService::class.java)
                .setAction(ACTION_RESUME)
                .putExtra(EXTRA_TIER_ID, p.tierId),
            PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT,
        )
        val mbDone = p.bytesDone / (1024 * 1024)
        val mbTotal = p.bytesTotal / (1024 * 1024)
        val text = if (mbTotal > 0L) {
            "Paused at $mbDone / $mbTotal MB (${p.fileName}). Safe to resume anytime."
        } else {
            "Paused (${p.fileName}). Tap Resume to continue."
        }
        val notif = NotificationCompat.Builder(this, CHANNEL_STATUS)
            .setSmallIcon(android.R.drawable.stat_sys_download_done)
            .setContentTitle("Alunan · ${p.tierLabel} Paused")
            .setContentText(text)
            .setAutoCancel(true)
            .setContentIntent(openIntent)
            .addAction(android.R.drawable.ic_media_play, "Resume", resumeIntent)
            .build()
        getSystemService(NotificationManager::class.java).notify(NOTIF_ID_STATUS, notif)
    }

    private fun postCompletionNotification(title: String, text: String, isError: Boolean, tierId: String) {
        val openIntent = PendingIntent.getActivity(
            this, 15, Intent(this, MainActivity::class.java),
            PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT,
        )
        val builder = NotificationCompat.Builder(this, CHANNEL_STATUS)
            .setSmallIcon(if (isError) android.R.drawable.stat_notify_error else android.R.drawable.stat_sys_download_done)
            .setContentTitle(title)
            .setContentText(text)
            .setStyle(NotificationCompat.BigTextStyle().bigText(text))
            .setAutoCancel(true)
            .setContentIntent(openIntent)

        if (isError) {
            val retryIntent = PendingIntent.getForegroundService(
                this, 16,
                Intent(this, DownloadService::class.java)
                    .setAction(ACTION_RESUME)
                    .putExtra(EXTRA_TIER_ID, tierId),
                PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT,
            )
            builder.addAction(android.R.drawable.ic_popup_sync, "Resume", retryIntent)
        }
        getSystemService(NotificationManager::class.java).notify(NOTIF_ID_STATUS, builder.build())
    }

    private fun cancelAllNotifications() {
        val nm = getSystemService(NotificationManager::class.java)
        nm.cancel(NOTIF_ID_PROGRESS)
        nm.cancel(NOTIF_ID_STATUS)
    }

    private fun ensureChannels() {
        val nm = getSystemService(NotificationManager::class.java)
        if (nm.getNotificationChannel(CHANNEL_PROGRESS) == null) {
            nm.createNotificationChannel(
                NotificationChannel(CHANNEL_PROGRESS, "Model Downloads", NotificationManager.IMPORTANCE_LOW).apply {
                    description = "Shows progress while downloading model weights for Alunan"
                    setShowBadge(false)
                }
            )
        }
        if (nm.getNotificationChannel(CHANNEL_STATUS) == null) {
            nm.createNotificationChannel(
                NotificationChannel(CHANNEL_STATUS, "Download Alerts", NotificationManager.IMPORTANCE_DEFAULT).apply {
                    description = "Alerts when model downloads complete, pause, or fail"
                }
            )
        }
    }

    private fun acquireLocks() {
        if (wakeLock == null) {
            val pm = getSystemService(PowerManager::class.java)
            wakeLock = pm.newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "yue2:download").apply {
                setReferenceCounted(false)
                acquire(60 * 60 * 1000L)
            }
        }
        if (wifiLock == null) {
            try {
                val wm = applicationContext.getSystemService(WifiManager::class.java)
                val mode = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                    WifiManager.WIFI_MODE_FULL_LOW_LATENCY
                } else {
                    @Suppress("DEPRECATION")
                    WifiManager.WIFI_MODE_FULL_HIGH_PERF
                }
                wifiLock = wm?.createWifiLock(mode, "yue2:download_wifi")?.apply {
                    setReferenceCounted(false)
                    acquire()
                }
            } catch (_: Throwable) {
            }
        }
    }

    private fun releaseLocks() {
        wakeLock?.let { if (it.isHeld) it.release() }
        wakeLock = null
        wifiLock?.let { if (it.isHeld) it.release() }
        wifiLock = null
    }

    override fun onDestroy() {
        releaseLocks()
        serviceScope.cancel()
        super.onDestroy()
    }

    companion object {
        const val CHANNEL_PROGRESS = "yue2_download_progress"
        const val CHANNEL_STATUS = "yue2_download_status"
        const val NOTIF_ID_PROGRESS = 2002
        const val NOTIF_ID_STATUS = 2003

        const val ACTION_START = "io.skipday.yue2.DL_START"
        const val ACTION_PAUSE = "io.skipday.yue2.DL_PAUSE"
        const val ACTION_RESUME = "io.skipday.yue2.DL_RESUME"
        const val ACTION_CANCEL = "io.skipday.yue2.DL_CANCEL"
        const val EXTRA_TIER_ID = "tier_id"
        const val EXTRA_CLEAR_PARTIAL = "clear_partial"

        private val _state = MutableStateFlow(DownloadProgress())
        val state: StateFlow<DownloadProgress> = _state

        fun start(context: Context, tierId: String) {
            val i = Intent(context, DownloadService::class.java)
                .setAction(ACTION_START)
                .putExtra(EXTRA_TIER_ID, tierId)
            context.startForegroundService(i)
        }

        fun pause(context: Context) {
            val i = Intent(context, DownloadService::class.java).setAction(ACTION_PAUSE)
            context.startService(i)
        }

        fun resume(context: Context, tierId: String) {
            val i = Intent(context, DownloadService::class.java)
                .setAction(ACTION_RESUME)
                .putExtra(EXTRA_TIER_ID, tierId)
            context.startForegroundService(i)
        }

        fun cancel(context: Context, clearPartial: Boolean = false) {
            val i = Intent(context, DownloadService::class.java)
                .setAction(ACTION_CANCEL)
                .putExtra(EXTRA_CLEAR_PARTIAL, clearPartial)
            context.startService(i)
        }

        fun clearError() {
            if (_state.value.status == DownloadStatus.ERROR || _state.value.status == DownloadStatus.COMPLETED) {
                _state.value = DownloadProgress()
            }
        }

        fun formatEta(seconds: Long): String {
            if (seconds < 0L) return ""
            val m = seconds / 60
            val s = seconds % 60
            return if (m >= 60) {
                "%dh %02dm".format(m / 60, m % 60)
            } else if (m > 0) {
                "%dm %02ds".format(m, s)
            } else {
                "${s}s"
            }
        }
    }
}
