package io.skipday.yue2.service

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Context
import android.content.Intent
import android.content.pm.ServiceInfo
import android.os.Build
import android.os.IBinder
import android.os.PowerManager
import androidx.core.app.NotificationCompat
import io.skipday.yue2.MainActivity
import io.skipday.yue2.engine.Yue2Engine

class GenerationService : Service() {
    private var wakeLock: PowerManager.WakeLock? = null

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        when (intent?.action) {
            ACTION_START -> {
                ensureChannel()
                acquireWakeLock()
                val notif = buildNotification("Preparing Alunan engine...", 0, 0, true)
                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                    startForeground(NOTIF_ID, notif, ServiceInfo.FOREGROUND_SERVICE_TYPE_DATA_SYNC)
                } else {
                    startForeground(NOTIF_ID, notif)
                }
            }
            ACTION_UPDATE -> {
                val msg = intent.getStringExtra(EXTRA_MESSAGE) ?: "Generating music..."
                val cur = intent.getIntExtra(EXTRA_CURRENT, 0)
                val tot = intent.getIntExtra(EXTRA_TOTAL, 0)
                val nm = getSystemService(NotificationManager::class.java)
                nm.notify(NOTIF_ID, buildNotification(msg, cur, tot, tot <= 0))
            }
            ACTION_CANCEL -> {
                Yue2Engine.cancel()
            }
            ACTION_STOP -> {
                releaseWakeLock()
                stopForeground(STOP_FOREGROUND_REMOVE)
                stopSelf()
            }
        }
        return START_NOT_STICKY
    }

    override fun onDestroy() {
        releaseWakeLock()
        super.onDestroy()
    }

    private fun acquireWakeLock() {
        if (wakeLock == null) {
            val pm = getSystemService(PowerManager::class.java)
            wakeLock = pm.newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "yue2:generation").apply {
                setReferenceCounted(false)
                acquire(45 * 60 * 1000L)
            }
        }
    }

    private fun releaseWakeLock() {
        wakeLock?.let { if (it.isHeld) it.release() }
        wakeLock = null
    }

    private fun ensureChannel() {
        val nm = getSystemService(NotificationManager::class.java)
        if (nm.getNotificationChannel(CHANNEL_ID) == null) {
            nm.createNotificationChannel(
                NotificationChannel(CHANNEL_ID, "Music Generation", NotificationManager.IMPORTANCE_LOW)
            )
        }
    }

    private fun buildNotification(text: String, current: Int, total: Int, indeterminate: Boolean): Notification {
        val openIntent = PendingIntent.getActivity(
            this, 0, Intent(this, MainActivity::class.java),
            PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT
        )
        val cancelIntent = PendingIntent.getService(
            this, 1, Intent(this, GenerationService::class.java).setAction(ACTION_CANCEL),
            PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT
        )
        return NotificationCompat.Builder(this, CHANNEL_ID)
            .setSmallIcon(android.R.drawable.ic_media_play)
            .setContentTitle("Alunan Music Generation")
            .setContentText(text)
            .setProgress(if (indeterminate) 0 else total, current, indeterminate)
            .setOngoing(true)
            .setOnlyAlertOnce(true)
            .setContentIntent(openIntent)
            .addAction(android.R.drawable.ic_menu_close_clear_cancel, "Cancel", cancelIntent)
            .build()
    }

    companion object {
        const val CHANNEL_ID = "yue2_gen"
        const val NOTIF_ID = 2001
        const val ACTION_START = "io.skipday.yue2.START"
        const val ACTION_UPDATE = "io.skipday.yue2.UPDATE"
        const val ACTION_CANCEL = "io.skipday.yue2.CANCEL"
        const val ACTION_STOP = "io.skipday.yue2.STOP"
        const val EXTRA_MESSAGE = "message"
        const val EXTRA_CURRENT = "current"
        const val EXTRA_TOTAL = "total"

        fun start(context: Context) {
            val i = Intent(context, GenerationService::class.java).setAction(ACTION_START)
            context.startForegroundService(i)
        }

        fun update(context: Context, message: String, current: Int, total: Int) {
            val i = Intent(context, GenerationService::class.java)
                .setAction(ACTION_UPDATE)
                .putExtra(EXTRA_MESSAGE, message)
                .putExtra(EXTRA_CURRENT, current)
                .putExtra(EXTRA_TOTAL, total)
            context.startService(i)
        }

        fun stop(context: Context) {
            val i = Intent(context, GenerationService::class.java).setAction(ACTION_STOP)
            context.startService(i)
        }
    }
}
