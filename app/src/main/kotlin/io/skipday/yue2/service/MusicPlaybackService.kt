package io.skipday.yue2.service

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.BroadcastReceiver
import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.content.pm.ServiceInfo
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Paint
import android.media.AudioAttributes
import android.media.AudioFocusRequest
import android.media.AudioManager
import android.media.MediaMetadata
import android.media.MediaPlayer
import android.media.session.MediaSession
import android.media.session.PlaybackState
import android.os.Build
import android.os.IBinder
import io.skipday.yue2.MainActivity
import io.skipday.yue2.data.SavedTrack
import io.skipday.yue2.data.TrackRepository
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import java.io.File
import kotlin.random.Random

enum class RepeatMode {
    OFF,
    ALL,
    ONE,
}

data class MusicPlayerState(
    val currentTrack: SavedTrack? = null,
    val queue: List<SavedTrack> = emptyList(),
    val currentIndex: Int = -1,
    val isPlaying: Boolean = false,
    val positionMs: Int = 0,
    val durationMs: Int = 0,
    val repeatMode: RepeatMode = RepeatMode.OFF,
    val shuffleEnabled: Boolean = false,
) {
    val trackId: String? get() = currentTrack?.id
    val hasActiveTrack: Boolean get() = currentTrack != null
    val progress: Float
        get() = if (durationMs > 0) (positionMs.toFloat() / durationMs.toFloat()).coerceIn(0f, 1f) else 0f
}

class MusicPlaybackService : Service() {
    private val serviceScope = CoroutineScope(SupervisorJob() + Dispatchers.Main.immediate)
    private var mediaPlayer: MediaPlayer? = null
    private lateinit var mediaSession: MediaSession
    private lateinit var audioManager: AudioManager
    private var focusRequest: AudioFocusRequest? = null
    private var pollJob: Job? = null
    private var resumeOnFocusGain = false
    private var noisyReceiverRegistered = false
    private var cachedArtwork: Bitmap? = null

    private val audioFocusListener = AudioManager.OnAudioFocusChangeListener { change ->
        when (change) {
            AudioManager.AUDIOFOCUS_LOSS -> {
                resumeOnFocusGain = false
                pauseInternal()
            }
            AudioManager.AUDIOFOCUS_LOSS_TRANSIENT -> {
                resumeOnFocusGain = _state.value.isPlaying
                pauseInternal()
            }
            AudioManager.AUDIOFOCUS_LOSS_TRANSIENT_CAN_DUCK -> {
                mediaPlayer?.setVolume(0.25f, 0.25f)
            }
            AudioManager.AUDIOFOCUS_GAIN -> {
                mediaPlayer?.setVolume(1.0f, 1.0f)
                if (resumeOnFocusGain) {
                    resumeOnFocusGain = false
                    resumeInternal()
                }
            }
        }
    }

    private val becomingNoisyReceiver = object : BroadcastReceiver() {
        override fun onReceive(context: Context?, intent: Intent?) {
            if (intent?.action == AudioManager.ACTION_AUDIO_BECOMING_NOISY) {
                pauseInternal()
            }
        }
    }

    override fun onCreate() {
        super.onCreate()
        audioManager = getSystemService(AudioManager::class.java)
        ensureChannel()
        cachedArtwork = buildBraunArtworkBitmap()

        mediaSession = MediaSession(this, "YuE2MusicSession").apply {
            setCallback(object : MediaSession.Callback() {
                override fun onPlay() = resumeInternal()
                override fun onPause() = pauseInternal()
                override fun onSeekTo(pos: Long) = seekInternal(pos.toInt())
                override fun onSkipToNext() = skipNextInternal()
                override fun onSkipToPrevious() = skipPreviousInternal()
                override fun onStop() = stopAndDismiss()
            })
            isActive = true
        }
    }

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        when (intent?.action) {
            ACTION_PLAY_TRACK -> {
                val trackId = intent.getStringExtra(EXTRA_TRACK_ID) ?: return START_NOT_STICKY
                val tracks = TrackRepository(applicationContext).listTracks()
                val idx = tracks.indexOfFirst { it.id == trackId }
                if (idx >= 0) {
                    if (_state.value.currentTrack?.id == trackId && mediaPlayer != null) {
                        _state.value = _state.value.copy(queue = tracks, currentIndex = idx)
                        togglePlayPauseInternal()
                    } else {
                        playFromQueue(tracks, idx)
                    }
                }
            }
            ACTION_TOGGLE -> togglePlayPauseInternal()
            ACTION_PLAY -> resumeInternal()
            ACTION_PAUSE -> pauseInternal()
            ACTION_NEXT -> skipNextInternal()
            ACTION_PREV -> skipPreviousInternal()
            ACTION_SEEK -> {
                val ms = intent.getIntExtra(EXTRA_POSITION_MS, 0)
                seekInternal(ms)
            }
            ACTION_CYCLE_REPEAT -> {
                val next = when (_state.value.repeatMode) {
                    RepeatMode.OFF -> RepeatMode.ALL
                    RepeatMode.ALL -> RepeatMode.ONE
                    RepeatMode.ONE -> RepeatMode.OFF
                }
                _state.value = _state.value.copy(repeatMode = next)
            }
            ACTION_TOGGLE_SHUFFLE -> {
                _state.value = _state.value.copy(shuffleEnabled = !_state.value.shuffleEnabled)
            }
            ACTION_REFRESH_QUEUE -> {
                val tracks = TrackRepository(applicationContext).listTracks()
                val cur = _state.value.currentTrack
                if (cur != null) {
                    val newIdx = tracks.indexOfFirst { it.id == cur.id }
                    if (newIdx < 0) {
                        stopAndDismiss()
                    } else {
                        _state.value = _state.value.copy(queue = tracks, currentIndex = newIdx)
                    }
                }
            }
            ACTION_STOP -> stopAndDismiss()
        }
        return START_NOT_STICKY
    }

    private fun playFromQueue(queue: List<SavedTrack>, index: Int) {
        if (index !in queue.indices) return
        val track = queue[index]
        if (!File(track.wavPath).exists()) return

        releasePlayerOnly()
        requestAudioFocus()
        registerNoisyReceiver()

        try {
            val mp = MediaPlayer().apply {
                setAudioAttributes(
                    AudioAttributes.Builder()
                        .setUsage(AudioAttributes.USAGE_MEDIA)
                        .setContentType(AudioAttributes.CONTENT_TYPE_MUSIC)
                        .build()
                )
                setDataSource(track.wavPath)
                setOnCompletionListener { handleTrackCompleted() }
                prepare()
                start()
            }
            mediaPlayer = mp
            _state.value = _state.value.copy(
                currentTrack = track,
                queue = queue,
                currentIndex = index,
                isPlaying = true,
                positionMs = 0,
                durationMs = mp.duration.coerceAtLeast(1),
            )
            updateMediaSessionMetadata(track, mp.duration)
            updateMediaSessionPlaybackState()
            startForegroundWithNotification()
            startPolling()
        } catch (_: Throwable) {
            stopAndDismiss()
        }
    }

    private fun togglePlayPauseInternal() {
        if (_state.value.isPlaying) {
            pauseInternal()
        } else {
            resumeInternal()
        }
    }

    private fun resumeInternal() {
        val mp = mediaPlayer
        val cur = _state.value.currentTrack ?: return
        if (mp != null) {
            requestAudioFocus()
            registerNoisyReceiver()
            mp.start()
            _state.value = _state.value.copy(isPlaying = true, positionMs = mp.currentPosition)
            updateMediaSessionPlaybackState()
            startForegroundWithNotification()
            startPolling()
        } else {
            val idx = _state.value.currentIndex.coerceAtLeast(0)
            if (idx in _state.value.queue.indices) {
                playFromQueue(_state.value.queue, idx)
            } else {
                playFromQueue(listOf(cur), 0)
            }
        }
    }

    private fun pauseInternal() {
        val mp = mediaPlayer ?: return
        if (mp.isPlaying) {
            mp.pause()
        }
        pollJob?.cancel()
        unregisterNoisyReceiver()
        _state.value = _state.value.copy(isPlaying = false, positionMs = mp.currentPosition)
        updateMediaSessionPlaybackState()
        updateNotificationOnly()
    }

    private fun seekInternal(ms: Int) {
        val mp = mediaPlayer ?: return
        val clamped = ms.coerceIn(0, mp.duration.coerceAtLeast(0))
        mp.seekTo(clamped)
        _state.value = _state.value.copy(positionMs = clamped)
        updateMediaSessionPlaybackState()
    }

    private fun skipNextInternal() {
        val st = _state.value
        if (st.queue.isEmpty()) return
        val nextIdx = if (st.shuffleEnabled && st.queue.size > 1) {
            var candidate = Random.nextInt(st.queue.size)
            if (candidate == st.currentIndex) candidate = (candidate + 1) % st.queue.size
            candidate
        } else {
            (st.currentIndex + 1) % st.queue.size
        }
        playFromQueue(st.queue, nextIdx)
    }

    private fun skipPreviousInternal() {
        val st = _state.value
        if (st.queue.isEmpty()) return
        // If > 3 seconds into track, restart current track first
        if (st.positionMs > 3000) {
            seekInternal(0)
            return
        }
        val prevIdx = if (st.currentIndex > 0) st.currentIndex - 1 else st.queue.lastIndex
        playFromQueue(st.queue, prevIdx)
    }

    private fun handleTrackCompleted() {
        val st = _state.value
        when (st.repeatMode) {
            RepeatMode.ONE -> {
                seekInternal(0)
                resumeInternal()
            }
            RepeatMode.ALL -> {
                skipNextInternal()
            }
            RepeatMode.OFF -> {
                if (st.queue.size > 1 && (st.shuffleEnabled || st.currentIndex < st.queue.lastIndex)) {
                    skipNextInternal()
                } else {
                    pollJob?.cancel()
                    unregisterNoisyReceiver()
                    _state.value = st.copy(isPlaying = false, positionMs = 0)
                    mediaPlayer?.seekTo(0)
                    updateMediaSessionPlaybackState()
                    updateNotificationOnly()
                }
            }
        }
    }

    private fun stopAndDismiss() {
        pollJob?.cancel()
        releasePlayerOnly()
        abandonAudioFocus()
        unregisterNoisyReceiver()
        _state.value = MusicPlayerState(
            repeatMode = _state.value.repeatMode,
            shuffleEnabled = _state.value.shuffleEnabled,
        )
        mediaSession.setPlaybackState(
            PlaybackState.Builder()
                .setState(PlaybackState.STATE_STOPPED, 0L, 0f)
                .build()
        )
        stopForeground(STOP_FOREGROUND_REMOVE)
        stopSelf()
    }

    private fun startPolling() {
        pollJob?.cancel()
        pollJob = serviceScope.launch {
            while (isActive) {
                val mp = mediaPlayer
                if (mp != null && mp.isPlaying) {
                    val pos = mp.currentPosition
                    val dur = mp.duration.coerceAtLeast(1)
                    _state.value = _state.value.copy(positionMs = pos, durationMs = dur)
                }
                delay(150L)
            }
        }
    }

    private fun updateMediaSessionMetadata(track: SavedTrack, durationMs: Int) {
        val artist = track.style.split(",").take(2).joinToString(" · ").trim().ifBlank { "Alunan Studio" }
        val meta = MediaMetadata.Builder()
            .putString(MediaMetadata.METADATA_KEY_TITLE, track.title)
            .putString(MediaMetadata.METADATA_KEY_ARTIST, artist)
            .putString(MediaMetadata.METADATA_KEY_ALBUM, "Alunan Tape Library · ${track.tierId.uppercase()}")
            .putLong(MediaMetadata.METADATA_KEY_DURATION, durationMs.toLong())
            .apply {
                cachedArtwork?.let { putBitmap(MediaMetadata.METADATA_KEY_ALBUM_ART, it) }
            }
            .build()
        mediaSession.setMetadata(meta)
    }

    private fun updateMediaSessionPlaybackState() {
        val st = _state.value
        val pbState = if (st.isPlaying) PlaybackState.STATE_PLAYING else PlaybackState.STATE_PAUSED
        val actions = PlaybackState.ACTION_PLAY or
            PlaybackState.ACTION_PAUSE or
            PlaybackState.ACTION_PLAY_PAUSE or
            PlaybackState.ACTION_SEEK_TO or
            PlaybackState.ACTION_SKIP_TO_PREVIOUS or
            PlaybackState.ACTION_SKIP_TO_NEXT or
            PlaybackState.ACTION_STOP

        mediaSession.setPlaybackState(
            PlaybackState.Builder()
                .setActions(actions)
                .setState(pbState, st.positionMs.toLong(), if (st.isPlaying) 1.0f else 0f)
                .build()
        )
    }

    private fun startForegroundWithNotification() {
        val notif = buildMediaNotification() ?: return
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            startForeground(NOTIF_ID, notif, ServiceInfo.FOREGROUND_SERVICE_TYPE_MEDIA_PLAYBACK)
        } else {
            startForeground(NOTIF_ID, notif)
        }
    }

    private fun updateNotificationOnly() {
        val notif = buildMediaNotification() ?: return
        getSystemService(NotificationManager::class.java).notify(NOTIF_ID, notif)
    }

    private fun buildMediaNotification(): Notification? {
        val st = _state.value
        val track = st.currentTrack ?: return null

        val openIntent = PendingIntent.getActivity(
            this, 20, Intent(this, MainActivity::class.java),
            PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT,
        )
        val prevIntent = PendingIntent.getService(
            this, 21, Intent(this, MusicPlaybackService::class.java).setAction(ACTION_PREV),
            PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT,
        )
        val toggleIntent = PendingIntent.getService(
            this, 22, Intent(this, MusicPlaybackService::class.java).setAction(ACTION_TOGGLE),
            PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT,
        )
        val nextIntent = PendingIntent.getService(
            this, 23, Intent(this, MusicPlaybackService::class.java).setAction(ACTION_NEXT),
            PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT,
        )
        val stopIntent = PendingIntent.getService(
            this, 24, Intent(this, MusicPlaybackService::class.java).setAction(ACTION_STOP),
            PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT,
        )

        val subtitle = track.style.split(",").take(2).joinToString(" · ").trim().ifBlank { "Alunan · 48 kHz Stereo" }

        val playPauseIcon = if (st.isPlaying) android.R.drawable.ic_media_pause else android.R.drawable.ic_media_play
        val playPauseLabel = if (st.isPlaying) "Pause" else "Play"

        return Notification.Builder(this, CHANNEL_ID)
            .setSmallIcon(android.R.drawable.ic_media_play)
            .setLargeIcon(cachedArtwork)
            .setContentTitle(track.title)
            .setContentText(subtitle)
            .setContentIntent(openIntent)
            .setDeleteIntent(stopIntent)
            .setOngoing(st.isPlaying)
            .setOnlyAlertOnce(true)
            .setVisibility(Notification.VISIBILITY_PUBLIC)
            .addAction(Notification.Action.Builder(android.R.drawable.ic_media_previous, "Previous", prevIntent).build())
            .addAction(Notification.Action.Builder(playPauseIcon, playPauseLabel, toggleIntent).build())
            .addAction(Notification.Action.Builder(android.R.drawable.ic_media_next, "Next", nextIntent).build())
            .addAction(Notification.Action.Builder(android.R.drawable.ic_menu_close_clear_cancel, "Stop", stopIntent).build())
            .setStyle(
                Notification.MediaStyle()
                    .setMediaSession(mediaSession.sessionToken)
                    .setShowActionsInCompactView(0, 1, 2)
            )
            .build()
    }

    private fun buildBraunArtworkBitmap(): Bitmap {
        val size = 256
        val bmp = Bitmap.createBitmap(size, size, Bitmap.Config.ARGB_8888)
        val c = Canvas(bmp)
        val paint = Paint(Paint.ANTI_ALIAS_FLAG)
        // Matte charcoal faceplate
        paint.color = 0xFF161614.toInt()
        c.drawRect(0f, 0f, size.toFloat(), size.toFloat(), paint)
        // Concentric Braun tape reel rings
        paint.style = Paint.Style.STROKE
        paint.strokeWidth = 6f
        paint.color = 0xFF3E3D37.toInt()
        c.drawCircle(size / 2f, size / 2f, 92f, paint)
        c.drawCircle(size / 2f, size / 2f, 62f, paint)
        // Braun Signal Orange spindle core
        paint.style = Paint.Style.FILL
        paint.color = 0xFFE84515.toInt()
        c.drawCircle(size / 2f, size / 2f, 24f, paint)
        paint.color = 0xFF161614.toInt()
        c.drawCircle(size / 2f, size / 2f, 8f, paint)
        // Signal bar accent at top
        paint.color = 0xFFE84515.toInt()
        c.drawRect(0f, 0f, size.toFloat(), 10f, paint)
        return bmp
    }

    private fun requestAudioFocus() {
        val req = AudioFocusRequest.Builder(AudioManager.AUDIOFOCUS_GAIN)
            .setAudioAttributes(
                AudioAttributes.Builder()
                    .setUsage(AudioAttributes.USAGE_MEDIA)
                    .setContentType(AudioAttributes.CONTENT_TYPE_MUSIC)
                    .build()
            )
            .setOnAudioFocusChangeListener(audioFocusListener)
            .build()
        focusRequest = req
        audioManager.requestAudioFocus(req)
    }

    private fun abandonAudioFocus() {
        focusRequest?.let { audioManager.abandonAudioFocusRequest(it) }
        focusRequest = null
    }

    private fun registerNoisyReceiver() {
        if (!noisyReceiverRegistered) {
            registerReceiver(becomingNoisyReceiver, IntentFilter(AudioManager.ACTION_AUDIO_BECOMING_NOISY))
            noisyReceiverRegistered = true
        }
    }

    private fun unregisterNoisyReceiver() {
        if (noisyReceiverRegistered) {
            try {
                unregisterReceiver(becomingNoisyReceiver)
            } catch (_: Throwable) {
            }
            noisyReceiverRegistered = false
        }
    }

    private fun releasePlayerOnly() {
        mediaPlayer?.run {
            try { stop() } catch (_: Throwable) {}
            try { release() } catch (_: Throwable) {}
        }
        mediaPlayer = null
    }

    private fun ensureChannel() {
        val nm = getSystemService(NotificationManager::class.java)
        if (nm.getNotificationChannel(CHANNEL_ID) == null) {
            nm.createNotificationChannel(
                NotificationChannel(CHANNEL_ID, "Music Playback", NotificationManager.IMPORTANCE_LOW).apply {
                    description = "Controls and progress bar for playing Alunan tracks"
                    setShowBadge(false)
                }
            )
        }
    }

    override fun onDestroy() {
        pollJob?.cancel()
        releasePlayerOnly()
        abandonAudioFocus()
        unregisterNoisyReceiver()
        mediaSession.isActive = false
        mediaSession.release()
        serviceScope.cancel()
        super.onDestroy()
    }

    companion object {
        const val CHANNEL_ID = "yue2_playback"
        const val NOTIF_ID = 2004

        const val ACTION_PLAY_TRACK = "io.skipday.yue2.PLAY_TRACK"
        const val ACTION_TOGGLE = "io.skipday.yue2.PLAY_TOGGLE"
        const val ACTION_PLAY = "io.skipday.yue2.PLAY"
        const val ACTION_PAUSE = "io.skipday.yue2.PAUSE"
        const val ACTION_NEXT = "io.skipday.yue2.NEXT"
        const val ACTION_PREV = "io.skipday.yue2.PREV"
        const val ACTION_SEEK = "io.skipday.yue2.SEEK"
        const val ACTION_CYCLE_REPEAT = "io.skipday.yue2.REPEAT"
        const val ACTION_TOGGLE_SHUFFLE = "io.skipday.yue2.SHUFFLE"
        const val ACTION_REFRESH_QUEUE = "io.skipday.yue2.REFRESH_QUEUE"
        const val ACTION_STOP = "io.skipday.yue2.PLAY_STOP"

        const val EXTRA_TRACK_ID = "track_id"
        const val EXTRA_POSITION_MS = "position_ms"

        private val _state = MutableStateFlow(MusicPlayerState())
        val state: StateFlow<MusicPlayerState> = _state

        fun playTrack(context: Context, trackId: String) {
            val i = Intent(context, MusicPlaybackService::class.java)
                .setAction(ACTION_PLAY_TRACK)
                .putExtra(EXTRA_TRACK_ID, trackId)
            context.startForegroundService(i)
        }

        fun togglePlayPause(context: Context) {
            context.startService(Intent(context, MusicPlaybackService::class.java).setAction(ACTION_TOGGLE))
        }

        fun seekTo(context: Context, positionMs: Int) {
            val i = Intent(context, MusicPlaybackService::class.java)
                .setAction(ACTION_SEEK)
                .putExtra(EXTRA_POSITION_MS, positionMs)
            context.startService(i)
        }

        fun skipNext(context: Context) {
            context.startService(Intent(context, MusicPlaybackService::class.java).setAction(ACTION_NEXT))
        }

        fun skipPrevious(context: Context) {
            context.startService(Intent(context, MusicPlaybackService::class.java).setAction(ACTION_PREV))
        }

        fun cycleRepeat(context: Context) {
            context.startService(Intent(context, MusicPlaybackService::class.java).setAction(ACTION_CYCLE_REPEAT))
        }

        fun toggleShuffle(context: Context) {
            context.startService(Intent(context, MusicPlaybackService::class.java).setAction(ACTION_TOGGLE_SHUFFLE))
        }

        fun refreshQueue(context: Context) {
            if (_state.value.hasActiveTrack) {
                context.startService(Intent(context, MusicPlaybackService::class.java).setAction(ACTION_REFRESH_QUEUE))
            }
        }

        fun stop(context: Context) {
            context.startService(Intent(context, MusicPlaybackService::class.java).setAction(ACTION_STOP))
        }
    }
}
