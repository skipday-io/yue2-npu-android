package io.skipday.yue2.audio

import android.media.AudioAttributes
import android.media.MediaPlayer
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow

data class PlayerState(
    val trackId: String? = null,
    val isPlaying: Boolean = false,
    val positionMs: Int = 0,
    val durationMs: Int = 0,
)

class TrackPlayer {
    private var mediaPlayer: MediaPlayer? = null
    private val _state = MutableStateFlow(PlayerState())
    val state: StateFlow<PlayerState> = _state

    fun togglePlay(trackId: String, wavPath: String) {
        val current = _state.value
        if (current.trackId == trackId && mediaPlayer != null) {
            val mp = mediaPlayer!!
            if (mp.isPlaying) {
                mp.pause()
                _state.value = current.copy(isPlaying = false, positionMs = mp.currentPosition)
            } else {
                mp.start()
                _state.value = current.copy(isPlaying = true)
            }
            return
        }
        stop()
        try {
            val mp = MediaPlayer().apply {
                setAudioAttributes(
                    AudioAttributes.Builder()
                        .setUsage(AudioAttributes.USAGE_MEDIA)
                        .setContentType(AudioAttributes.CONTENT_TYPE_MUSIC)
                        .build()
                )
                setDataSource(wavPath)
                setOnCompletionListener {
                    _state.value = _state.value.copy(isPlaying = false, positionMs = 0)
                }
                prepare()
                start()
            }
            mediaPlayer = mp
            _state.value = PlayerState(
                trackId = trackId,
                isPlaying = true,
                positionMs = 0,
                durationMs = mp.duration,
            )
        } catch (_: Throwable) {
            stop()
        }
    }

    fun seekTo(ms: Int) {
        mediaPlayer?.let { mp ->
            mp.seekTo(ms.coerceIn(0, mp.duration))
            _state.value = _state.value.copy(positionMs = mp.currentPosition)
        }
    }

    fun pollPosition() {
        val mp = mediaPlayer ?: return
        if (mp.isPlaying) {
            _state.value = _state.value.copy(positionMs = mp.currentPosition, durationMs = mp.duration)
        }
    }

    fun stop() {
        mediaPlayer?.run {
            try { stop() } catch (_: Throwable) {}
            release()
        }
        mediaPlayer = null
        _state.value = PlayerState()
    }
}
