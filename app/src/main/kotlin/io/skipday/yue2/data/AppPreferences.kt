package io.skipday.yue2.data

import android.content.Context

object OutputFormat {
    const val WAV = 0
    const val M4A = 1
}

data class StudioDraftState(
    val songTitle: String = "",
    val style: String = PromptTemplateBuilder.DEFAULT_STYLE,
    val lyrics: String = PromptTemplateBuilder.DEFAULT_LYRICS,
    val cotMode: Int = 0,
    val durationSec: Float = 30f,
    val samplerType: Int = 2, // 0=EULER, 1=DPM2, 2=DPM2M
    val steps: Int = 16,
    val seed: String = "",
    val abcOverride: String = "",
    val legacyCfg: Boolean = false,
    val showAdvanced: Boolean = false,
    val showArchitect: Boolean = false,
    val songTheme: String = "",
    val vocalIdx: Int = 0,
    val langIdx: Int = 0,
    val moodIdx: Int = 0,
)

class AppPreferences(context: Context) {
    private val prefs = context.getSharedPreferences("yue2_prefs", Context.MODE_PRIVATE)

    var selectedTierId: String
        get() = prefs.getString("tier_id", "q4_k_m") ?: "q4_k_m"
        set(v) = prefs.edit().putString("tier_id", v).apply()

    var backendPref: Int
        get() = prefs.getInt("backend_pref", 0) // 0=AUTO, 1=NPU, 2=GPU, 3=CPU
        set(v) = prefs.edit().putInt("backend_pref", v).apply()

    var kvType: Int
        get() = prefs.getInt("kv_type", 2) // 0=F16, 1=Q8_0, 2=AUTO
        set(v) = prefs.edit().putInt("kv_type", v).apply()

    var nThreads: Int
        get() = prefs.getInt("n_threads", 0) // 0=auto
        set(v) = prefs.edit().putInt("n_threads", v).apply()

    var themeMode: Int
        get() = prefs.getInt("theme_mode", 0) // 0=SYSTEM, 1=LIGHT, 2=DARK
        set(v) = prefs.edit().putInt("theme_mode", v).apply()

    var outputFormat: Int
        get() = prefs.getInt("output_format", OutputFormat.WAV) // 0=WAV, 1=M4A
        set(v) = prefs.edit().putInt("output_format", v).apply()

    fun loadStudioDraft(): StudioDraftState = StudioDraftState(
        songTitle = prefs.getString("studio_song_title", "") ?: "",
        style = prefs.getString("studio_style", PromptTemplateBuilder.DEFAULT_STYLE) ?: PromptTemplateBuilder.DEFAULT_STYLE,
        lyrics = prefs.getString("studio_lyrics", PromptTemplateBuilder.DEFAULT_LYRICS) ?: PromptTemplateBuilder.DEFAULT_LYRICS,
        cotMode = prefs.getInt("studio_cot_mode", 0).coerceIn(0, 2),
        durationSec = prefs.getFloat("studio_duration_sec", 30f).coerceIn(10f, 240f),
        samplerType = prefs.getInt("studio_sampler_type", 2).coerceIn(0, 2),
        steps = prefs.getInt("studio_steps", 16).coerceIn(8, 64),
        seed = prefs.getString("studio_seed", "") ?: "",
        abcOverride = prefs.getString("studio_abc_override", "") ?: "",
        legacyCfg = prefs.getBoolean("studio_legacy_cfg", false),
        showAdvanced = prefs.getBoolean("studio_show_advanced", false),
        showArchitect = prefs.getBoolean("studio_show_architect", false),
        songTheme = prefs.getString("studio_song_theme", "") ?: "",
        vocalIdx = prefs.getInt("studio_vocal_idx", 0).coerceIn(0, PromptTemplateBuilder.VOCAL_OPTIONS.lastIndex),
        langIdx = prefs.getInt("studio_lang_idx", 0).coerceIn(0, PromptTemplateBuilder.LANG_OPTIONS.lastIndex),
        moodIdx = prefs.getInt("studio_mood_idx", 0).coerceIn(0, PromptTemplateBuilder.MOOD_OPTIONS.lastIndex),
    )

    fun saveStudioDraft(draft: StudioDraftState) {
        prefs.edit()
            .putString("studio_song_title", draft.songTitle)
            .putString("studio_style", draft.style)
            .putString("studio_lyrics", draft.lyrics)
            .putInt("studio_cot_mode", draft.cotMode)
            .putFloat("studio_duration_sec", draft.durationSec)
            .putInt("studio_sampler_type", draft.samplerType)
            .putInt("studio_steps", draft.steps)
            .putString("studio_seed", draft.seed)
            .putString("studio_abc_override", draft.abcOverride)
            .putBoolean("studio_legacy_cfg", draft.legacyCfg)
            .putBoolean("studio_show_advanced", draft.showAdvanced)
            .putBoolean("studio_show_architect", draft.showArchitect)
            .putString("studio_song_theme", draft.songTheme)
            .putInt("studio_vocal_idx", draft.vocalIdx)
            .putInt("studio_lang_idx", draft.langIdx)
            .putInt("studio_mood_idx", draft.moodIdx)
            .apply()
    }
}
