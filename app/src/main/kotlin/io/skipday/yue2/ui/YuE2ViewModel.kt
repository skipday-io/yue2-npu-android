package io.skipday.yue2.ui

import android.app.Application
import android.content.Intent
import android.content.IntentFilter
import android.os.BatteryManager
import androidx.core.content.FileProvider
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import io.skipday.yue2.audio.AudioFormatConverter
import io.skipday.yue2.audio.WavMetadataEmbedder
import io.skipday.yue2.data.AppPreferences
import io.skipday.yue2.data.DownloadProgress
import io.skipday.yue2.data.DownloadStatus
import io.skipday.yue2.data.ModelCatalog
import io.skipday.yue2.data.ModelDownloader
import io.skipday.yue2.data.OutputFormat
import io.skipday.yue2.data.QuantTier
import io.skipday.yue2.data.SavedTrack
import io.skipday.yue2.data.StudioDraftState
import io.skipday.yue2.data.TrackRepository
import io.skipday.yue2.engine.BackendInfo
import io.skipday.yue2.engine.EngineStage
import io.skipday.yue2.engine.GenerateConfig
import io.skipday.yue2.engine.GenerateResult
import io.skipday.yue2.engine.ProgressListener
import io.skipday.yue2.engine.Yue2Engine
import io.skipday.yue2.service.DownloadService
import io.skipday.yue2.service.GenerationService
import io.skipday.yue2.service.MusicPlaybackService
import io.skipday.yue2.service.MusicPlayerState
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.launch
import java.io.File
import java.util.UUID
import kotlin.random.Random

data class GenerationUiState(
    val isRunning: Boolean = false,
    val stage: EngineStage = EngineStage.IDLE,
    val current: Int = 0,
    val total: Int = 0,
    val tokensPerSec: Float = 0f,
    val instantTokPerSec: Float = 0f,
    val elapsedSec: Float = 0f,
    val etaSec: Float = -1f,
    val batteryTempC: Float = 0f,
    val activeBackend: String = "",
    val message: String = "",
    val lastResult: GenerateResult? = null,
    val error: String? = null,
)

class YuE2ViewModel(application: Application) : AndroidViewModel(application) {
    private val app = application
    val prefs = AppPreferences(app)
    val trackRepo = TrackRepository(app)
    private val downloaderHelper = ModelDownloader(app)

    val downloadState: StateFlow<DownloadProgress> = DownloadService.state
    val playerState: StateFlow<MusicPlayerState> = MusicPlaybackService.state

    private val _backends = MutableStateFlow<List<BackendInfo>>(emptyList())
    val backends: StateFlow<List<BackendInfo>> = _backends

    private val _engineError = MutableStateFlow<String?>(null)
    val engineError: StateFlow<String?> = _engineError

    private val _selectedTierId = MutableStateFlow(prefs.selectedTierId)
    val selectedTierId: StateFlow<String> = _selectedTierId

    private val _backendPref = MutableStateFlow(prefs.backendPref)
    val backendPref: StateFlow<Int> = _backendPref

    private val _kvType = MutableStateFlow(prefs.kvType)
    val kvType: StateFlow<Int> = _kvType

    private val _nThreads = MutableStateFlow(prefs.nThreads)
    val nThreads: StateFlow<Int> = _nThreads

    private val _themeMode = MutableStateFlow(prefs.themeMode)
    val themeMode: StateFlow<Int> = _themeMode

    private val _outputFormat = MutableStateFlow(prefs.outputFormat)
    val outputFormat: StateFlow<Int> = _outputFormat

    private val _studioDraft = MutableStateFlow(prefs.loadStudioDraft())
    val studioDraft: StateFlow<StudioDraftState> = _studioDraft

    private val _installedTiers = MutableStateFlow<Set<String>>(emptySet())
    val installedTiers: StateFlow<Set<String>> = _installedTiers

    private val _partialTierBytes = MutableStateFlow<Map<String, Long>>(emptyMap())
    val partialTierBytes: StateFlow<Map<String, Long>> = _partialTierBytes

    private val _tracks = MutableStateFlow<List<SavedTrack>>(emptyList())
    val tracks: StateFlow<List<SavedTrack>> = _tracks

    private val _genState = MutableStateFlow(GenerationUiState())
    val genState: StateFlow<GenerationUiState> = _genState

    private var genJob: Job? = null

    init {
        refreshModels()
        refreshTracks()
        viewModelScope.launch(Dispatchers.IO) {
            val detected = Yue2Engine.detectBackends(app)
            _backends.value = detected
            _engineError.value = Yue2Engine.loadError
        }
        viewModelScope.launch {
            var lastStatus = DownloadStatus.IDLE
            DownloadService.state.collect { st ->
                if (st.status != lastStatus) {
                    val prev = lastStatus
                    lastStatus = st.status
                    if (st.status == DownloadStatus.COMPLETED) {
                        refreshModels()
                        val tier = ModelCatalog.tierById(st.tierId)
                        if (tier != null && ModelCatalog.isTierInstalled(app, tier)) {
                            selectTier(tier.id)
                        }
                    } else if (st.status == DownloadStatus.PAUSED || st.status == DownloadStatus.ERROR || (prev != DownloadStatus.IDLE && st.status == DownloadStatus.IDLE)) {
                        refreshModels()
                    }
                }
            }
        }
    }

    fun updateStudioDraft(transform: (StudioDraftState) -> StudioDraftState) {
        val next = transform(_studioDraft.value)
        if (next != _studioDraft.value) {
            _studioDraft.value = next
            prefs.saveStudioDraft(next)
        }
    }

    fun refreshModels() {
        _installedTiers.value = ModelCatalog.tiers
            .filter { ModelCatalog.isTierInstalled(app, it) }
            .map { it.id }
            .toSet()
        _partialTierBytes.value = ModelCatalog.tiers
            .associate { it.id to ModelCatalog.partialDownloadBytes(app, it) }
            .filterValues { it > 0L }
    }

    fun refreshTracks() {
        _tracks.value = trackRepo.listTracks()
        MusicPlaybackService.refreshQueue(app)
    }

    fun selectTier(tierId: String) {
        prefs.selectedTierId = tierId
        _selectedTierId.value = tierId
    }

    fun setBackendPref(pref: Int) {
        prefs.backendPref = pref
        _backendPref.value = pref
    }

    fun setKvType(kv: Int) {
        prefs.kvType = kv
        _kvType.value = kv
    }

    fun setThreads(t: Int) {
        prefs.nThreads = t
        _nThreads.value = t
    }

    fun setThemeMode(mode: Int) {
        prefs.themeMode = mode
        _themeMode.value = mode
    }

    fun setOutputFormat(format: Int) {
        prefs.outputFormat = format
        _outputFormat.value = format
    }

    // --- Service-backed Resumable Model Downloads ---
    fun downloadTier(tier: QuantTier) {
        val st = downloadState.value
        if (st.status == DownloadStatus.DOWNLOADING || st.status == DownloadStatus.WAITING_NETWORK) return
        DownloadService.start(app, tier.id)
    }

    fun pauseDownload() {
        DownloadService.pause(app)
    }

    fun resumeDownload(tierId: String) {
        DownloadService.resume(app, tierId)
    }

    fun cancelDownload(clearPartial: Boolean = false) {
        DownloadService.cancel(app, clearPartial)
        refreshModels()
    }

    fun clearPartialDownload(tier: QuantTier) {
        downloaderHelper.clearPartialFiles(tier)
        if (downloadState.value.tierId == tier.id && downloadState.value.status != DownloadStatus.DOWNLOADING) {
            DownloadService.clearError()
        }
        refreshModels()
    }

    fun deleteTier(tier: QuantTier) {
        downloaderHelper.deleteTierFiles(tier)
        refreshModels()
    }

    // --- Service-backed Music Playback Controls ---
    fun playTrack(track: SavedTrack) {
        MusicPlaybackService.playTrack(app, track.id)
    }

    fun togglePlayPause() {
        MusicPlaybackService.togglePlayPause(app)
    }

    fun seekTo(ms: Int) {
        MusicPlaybackService.seekTo(app, ms)
    }

    fun skipNext() {
        MusicPlaybackService.skipNext(app)
    }

    fun skipPrevious() {
        MusicPlaybackService.skipPrevious(app)
    }

    fun cycleRepeat() {
        MusicPlaybackService.cycleRepeat(app)
    }

    fun toggleShuffle() {
        MusicPlaybackService.toggleShuffle(app)
    }

    fun stopPlayback() {
        MusicPlaybackService.stop(app)
    }

    // --- Music Generation ---
    fun startGeneration() {
        if (_genState.value.isRunning) return
        val draft = _studioDraft.value
        val tier = ModelCatalog.tiers.firstOrNull { it.id == _selectedTierId.value } ?: ModelCatalog.tiers.first()
        val arFile = ModelCatalog.findModelFile(app, tier.arFile)
        val narFile = ModelCatalog.findModelFile(app, tier.narFile)
        val vaeFile = ModelCatalog.findModelFile(app, ModelCatalog.VAE_FILE)
        if (arFile == null || narFile == null || vaeFile == null) {
            _genState.value = GenerationUiState(error = "Model tier ${tier.label} is not installed yet. Download or sideload it in the Models tab.")
            return
        }

        val seed = draft.seed.toLongOrNull() ?: Random.nextLong(1L, 999999999L)
        val trackId = UUID.randomUUID().toString()
        val ts = System.currentTimeMillis()
        val outWavFile = File(trackRepo.tracksDir(), "yue2_$ts.wav")
        val targetFormat = _outputFormat.value

        _genState.value = GenerationUiState(
            isRunning = true,
            stage = EngineStage.LOADING_AR,
            message = "Starting generation...",
        )
        GenerationService.start(app)

        val cfg = GenerateConfig(
            arModelPath = arFile.absolutePath,
            narModelPath = narFile.absolutePath,
            vaeModelPath = vaeFile.absolutePath,
            outputWavPath = outWavFile.absolutePath,
            style = draft.style.trim(),
            lyrics = draft.lyrics.trim(),
            abcOverride = draft.abcOverride.trim(),
            cotMode = draft.cotMode,
            maxDurationSec = draft.durationSec,
            seed = seed,
            samplerType = draft.samplerType,
            steps = draft.steps,
            cfgScale = if (draft.legacyCfg) 1.01f else 1.0f,
            backendPref = _backendPref.value,
            kvType = _kvType.value,
            nThreads = _nThreads.value,
        )

        genJob = viewModelScope.launch(Dispatchers.IO) {
            val genStartMs = System.currentTimeMillis()
            var lastNotifMs = 0L
            var lastTempMs = 0L
            var lastBatteryTempC = readBatteryTempC()
            var lastStage = EngineStage.IDLE
            val stageSamples = ArrayDeque<Pair<Long, Int>>()

            val res = Yue2Engine.generateMusic(app, cfg, object : ProgressListener {
                override fun onProgress(stage: Int, current: Int, total: Int, tokensPerSec: Float, activeBackend: String, message: String) {
                    val now = System.currentTimeMillis()
                    val es = EngineStage.fromId(stage)
                    if (es != lastStage) {
                        lastStage = es
                        stageSamples.clear()
                    }
                    if (total > 0 && current > 0) {
                        stageSamples.addLast(now to current)
                        while (stageSamples.size > 2 && now - stageSamples.first().first > 4000L) {
                            stageSamples.removeFirst()
                        }
                    }

                    val isTokenStage = es == EngineStage.GENERATING_ABC || es == EngineStage.GENERATING_SEMANTIC
                    var rollingRate = 0f
                    if (stageSamples.size >= 2) {
                        val first = stageSamples.first()
                        val last = stageSamples.last()
                        val dtSec = (last.first - first.first) / 1000f
                        val dc = last.second - first.second
                        if (dtSec > 0.2f && dc > 0) {
                            rollingRate = dc / dtSec
                        }
                    }
                    val instantRate = if (isTokenStage) {
                        if (rollingRate > 0f) rollingRate else tokensPerSec
                    } else 0f

                    val etaRate = if (rollingRate > 0f) rollingRate else (if (isTokenStage) tokensPerSec else 0f)
                    val etaSec = if (total > 0 && current in 1 until total && etaRate > 0.05f) {
                        ((total - current) / etaRate).coerceIn(0f, 3600f)
                    } else -1f

                    if (now - lastTempMs > 2000L) {
                        lastTempMs = now
                        lastBatteryTempC = readBatteryTempC()
                    }

                    val elapsedSec = ((now - genStartMs) / 1000f).coerceAtLeast(0f)
                    _genState.value = _genState.value.copy(
                        stage = es,
                        current = current,
                        total = total,
                        tokensPerSec = tokensPerSec,
                        instantTokPerSec = instantRate,
                        elapsedSec = elapsedSec,
                        etaSec = etaSec,
                        batteryTempC = lastBatteryTempC,
                        activeBackend = activeBackend,
                        message = message,
                    )
                    if (now - lastNotifMs > 750L) {
                        lastNotifMs = now
                        val parts = mutableListOf<String>()
                        parts += if (activeBackend.isNotEmpty()) "$message [$activeBackend]" else message
                        if (instantRate > 0f) parts += "%.1f tok/s".format(instantRate)
                        if (etaSec >= 0f) {
                            val e = etaSec.toInt()
                            parts += "ETA %d:%02d".format(e / 60, e % 60)
                        }
                        GenerationService.update(app, parts.joinToString(" · "), current, total)
                    }
                }
            })

            if (res.ok) {
                val resolvedTitle = draft.songTitle.trim().ifEmpty {
                    draft.style.split(",").firstOrNull()?.trim()?.take(36)?.ifEmpty { "Alunan Track" } ?: "Alunan Track"
                }
                val artistTag = draft.style.split(",").take(3).joinToString(", ").trim().ifEmpty { "YuE2-3B" }
                val cleanLyrics = draft.lyrics.trim()
                val generatedWav = File(res.outputPath)

                // Always embed ID3v2.3 (TIT2, TPE1, TALB, USLT lyrics) + RIFF LIST/INFO into WAV (<5ms)
                WavMetadataEmbedder.embedMetadata(
                    wavFile = generatedWav,
                    title = resolvedTitle,
                    artist = artistTag,
                    lyrics = cleanLyrics,
                    album = "Alunan Studio (${tier.label})",
                )

                var finalAudioPath = generatedWav.absolutePath
                if (targetFormat == OutputFormat.M4A) {
                    _genState.value = _genState.value.copy(message = "Encoding M4A (AAC)...")
                    GenerationService.update(app, "Encoding M4A (AAC)...", 0, 0)
                    val outM4a = File(trackRepo.tracksDir(), "yue2_$ts.m4a")
                    val converted = AudioFormatConverter.convertWavToM4a(
                        wavFile = generatedWav,
                        m4aFile = outM4a,
                        title = resolvedTitle,
                        artist = artistTag,
                        lyrics = cleanLyrics,
                        album = "Alunan Studio (${tier.label})",
                    )
                    if (converted) {
                        generatedWav.delete()
                        finalAudioPath = outM4a.absolutePath
                    }
                }

                GenerationService.stop(app)

                val track = SavedTrack(
                    id = trackId,
                    title = resolvedTitle,
                    style = draft.style.trim(),
                    lyrics = cleanLyrics,
                    abc = res.abc,
                    wavPath = finalAudioPath,
                    durationSec = res.durationSec,
                    createdAtMs = System.currentTimeMillis(),
                    backendSummary = "AR:${res.backendAr} NAR:${res.backendNar} VAE:${res.backendVae}",
                    generationTimeSec = res.tTotal,
                    tierId = tier.label,
                )
                trackRepo.saveTrack(track)
                refreshTracks()
                _genState.value = GenerationUiState(
                    isRunning = false,
                    stage = EngineStage.DONE,
                    lastResult = res,
                    message = "Generated %.1fs track in %.1fs".format(res.durationSec, res.tTotal),
                    activeBackend = res.backendNar.ifEmpty { res.backendAr },
                )
            } else if (res.cancelled) {
                GenerationService.stop(app)
                outWavFile.delete()
                _genState.value = GenerationUiState(
                    isRunning = false,
                    stage = EngineStage.CANCELLED,
                    message = "Generation cancelled",
                )
            } else {
                GenerationService.stop(app)
                outWavFile.delete()
                _genState.value = GenerationUiState(
                    isRunning = false,
                    stage = EngineStage.ERROR,
                    error = res.error.ifEmpty { "Unknown generation error" },
                )
            }
        }
    }

    private fun readBatteryTempC(): Float {
        return try {
            val intent = app.registerReceiver(null, IntentFilter(Intent.ACTION_BATTERY_CHANGED))
            val tenths = intent?.getIntExtra(BatteryManager.EXTRA_TEMPERATURE, -1) ?: -1
            if (tenths > 0) tenths / 10f else 0f
        } catch (_: Throwable) {
            0f
        }
    }

    fun cancelGeneration() {
        Yue2Engine.cancel()
        _genState.value = _genState.value.copy(message = "Cancelling...")
    }

    fun deleteTrack(track: SavedTrack) {
        if (playerState.value.trackId == track.id) {
            MusicPlaybackService.stop(app)
        }
        trackRepo.deleteTrack(track)
        refreshTracks()
    }

    fun shareTrack(track: SavedTrack) {
        val file = File(track.wavPath)
        if (!file.exists()) return
        val mime = if (file.name.endsWith(".m4a", ignoreCase = true)) "audio/mp4" else "audio/wav"
        val uri = FileProvider.getUriForFile(app, "${app.packageName}.fileprovider", file)
        val intent = Intent(Intent.ACTION_SEND).apply {
            type = mime
            putExtra(Intent.EXTRA_STREAM, uri)
            putExtra(Intent.EXTRA_TITLE, track.title)
            addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION or Intent.FLAG_ACTIVITY_NEW_TASK)
        }
        val chooser = Intent.createChooser(intent, "Share ${track.title}").apply {
            addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
        }
        app.startActivity(chooser)
    }
}
