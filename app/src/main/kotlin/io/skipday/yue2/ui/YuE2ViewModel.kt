package io.skipday.yue2.ui

import android.app.Application
import android.content.Intent
import androidx.core.content.FileProvider
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import io.skipday.yue2.data.AppPreferences
import io.skipday.yue2.data.DownloadProgress
import io.skipday.yue2.data.DownloadStatus
import io.skipday.yue2.data.ModelCatalog
import io.skipday.yue2.data.ModelDownloader
import io.skipday.yue2.data.QuantTier
import io.skipday.yue2.data.SavedTrack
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
    fun startGeneration(
        style: String,
        lyrics: String,
        cotMode: Int,
        durationSec: Float,
        samplerType: Int,
        steps: Int,
        seedInput: String,
        abcOverride: String,
        legacyCfg: Boolean = false,
    ) {
        if (_genState.value.isRunning) return
        val tier = ModelCatalog.tiers.firstOrNull { it.id == _selectedTierId.value } ?: ModelCatalog.tiers.first()
        val arFile = ModelCatalog.findModelFile(app, tier.arFile)
        val narFile = ModelCatalog.findModelFile(app, tier.narFile)
        val vaeFile = ModelCatalog.findModelFile(app, ModelCatalog.VAE_FILE)
        if (arFile == null || narFile == null || vaeFile == null) {
            _genState.value = GenerationUiState(error = "Model tier ${tier.label} is not installed yet. Download or sideload it in the Models tab.")
            return
        }

        val seed = seedInput.toLongOrNull() ?: Random.nextLong(1L, 999999999L)
        val trackId = UUID.randomUUID().toString()
        val outFile = File(trackRepo.tracksDir(), "yue2_${System.currentTimeMillis()}.wav")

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
            outputWavPath = outFile.absolutePath,
            style = style.trim(),
            lyrics = lyrics.trim(),
            abcOverride = abcOverride.trim(),
            cotMode = cotMode,
            maxDurationSec = durationSec,
            seed = seed,
            samplerType = samplerType,
            steps = steps,
            cfgScale = if (legacyCfg) 1.01f else 1.0f,
            backendPref = _backendPref.value,
            kvType = _kvType.value,
            nThreads = _nThreads.value,
        )

        genJob = viewModelScope.launch(Dispatchers.IO) {
            var lastNotifMs = 0L
            val res = Yue2Engine.generateMusic(app, cfg, object : ProgressListener {
                override fun onProgress(stage: Int, current: Int, total: Int, tokensPerSec: Float, activeBackend: String, message: String) {
                    val es = EngineStage.fromId(stage)
                    _genState.value = _genState.value.copy(
                        stage = es,
                        current = current,
                        total = total,
                        tokensPerSec = tokensPerSec,
                        activeBackend = activeBackend,
                        message = message,
                    )
                    val now = System.currentTimeMillis()
                    if (now - lastNotifMs > 750L) {
                        lastNotifMs = now
                        GenerationService.update(app, "$message ${if (activeBackend.isNotEmpty()) "[$activeBackend]" else ""}", current, total)
                    }
                }
            })
            GenerationService.stop(app)

            if (res.ok) {
                val title = style.split(",").firstOrNull()?.trim()?.take(36)?.ifEmpty { "YuE2 Track" } ?: "YuE2 Track"
                val track = SavedTrack(
                    id = trackId,
                    title = title,
                    style = style.trim(),
                    lyrics = lyrics.trim(),
                    abc = res.abc,
                    wavPath = res.outputPath,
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
                outFile.delete()
                _genState.value = GenerationUiState(
                    isRunning = false,
                    stage = EngineStage.CANCELLED,
                    message = "Generation cancelled",
                )
            } else {
                outFile.delete()
                _genState.value = GenerationUiState(
                    isRunning = false,
                    stage = EngineStage.ERROR,
                    error = res.error.ifEmpty { "Unknown generation error" },
                )
            }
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
        val uri = FileProvider.getUriForFile(app, "${app.packageName}.fileprovider", file)
        val intent = Intent(Intent.ACTION_SEND).apply {
            type = "audio/wav"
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
