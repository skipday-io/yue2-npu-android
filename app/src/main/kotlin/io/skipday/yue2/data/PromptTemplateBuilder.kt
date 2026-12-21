package io.skipday.yue2.data

data class PromptBrief(
    val theme: String,
    val mood: String = "Auto",
    val vocalMode: String = "Auto",
    val language: String = "EN",
    val durationSec: Int = 30,
    val cotMode: Int = 0, // 0=Off, 1=Melody, 2=Full
)

data class ParsedLlmSong(
    val title: String?,
    val style: String,
    val lyrics: String,
)

object PromptTemplateBuilder {
    const val DEFAULT_STYLE =
        "upbeat indie pop, warm acoustic guitar, soft drums, bright female vocal, 115 bpm"

    const val DEFAULT_LYRICS = """[Intro]
[Soft acoustic guitar strumming, warm tape hiss]

[Verse 1: bright female vocal]
Morning light climbs up the kitchen wall
Steam is rising from the coffee cup
Every quiet street begins to call
Leave the heavy shadows locked right up

[Pre-Chorus]
Take a breath and let the window wide
Feel the golden rhythm turn the tide

[Chorus]
We got time to watch the clouds roll by
Blue and silver in the open sky
No more chasing what we left behind
Just this morning and a quiet mind

[Outro]
Clouds roll by in the open sky
Just this morning, you and I"""

    val STYLE_PRESETS: List<Pair<String, String>> = listOf(
        "INDIE POP" to DEFAULT_STYLE,
        "LO-FI" to "lo-fi hip hop, dusty vinyl crackle, mellow rhodes chords, soft boom bap drums, 82 bpm",
        "SYNTHWAVE" to "retro 80s synthwave, pulsing analog bassline, lush reverb pads, driving drums, 118 bpm",
        "ACOUSTIC" to "intimate acoustic folk, fingerpicked steel guitar, gentle male vocal, warm analog tape, 92 bpm",
        "ROCK" to "alternative rock, crunchy electric guitars, punchy live drums, emotional soaring vocal, 128 bpm",
    )

    val SECTION_TAGS: List<String> = listOf(
        "[Intro]",
        "[Verse 1]",
        "[Pre-Chorus]",
        "[Chorus]",
        "[Verse 2]",
        "[Bridge]",
        "[Outro]",
    )

    val VOCAL_OPTIONS: List<String> = listOf("AUTO", "FEMALE", "MALE", "DUET", "INST")
    val LANG_OPTIONS: List<String> = listOf("EN", "ID", "JP", "ZH", "ANY")
    val MOOD_OPTIONS: List<String> = listOf("AUTO", "WARM", "DARK", "EPIC", "CHILL")

    fun durationGuidance(durationSec: Int): String = when {
        durationSec <= 35 -> "SHORT ARC (~8-12 sung lines)"
        durationSec <= 75 -> "MID ARC (~14-18 sung lines)"
        durationSec <= 150 -> "FULL SONG (~24-32 sung lines)"
        else -> "EXTENDED SONG (~36-48 sung lines)"
    }

    fun buildLlmPrompt(brief: PromptBrief): String {
        val cleanTheme = brief.theme.trim().ifEmpty {
            "A nostalgic late-night drive through rain-lit city streets"
        }
        val structureSpec = when {
            brief.durationSec <= 35 -> """
- Target duration: ${brief.durationSec} seconds (short complete arc).
- Use 8 to 12 short singable lines total (6-10 syllables per line).
- Recommended sections: [Intro] (optional 1 instrumental cue), [Verse 1] (4 lines), [Pre-Chorus] (2 lines), [Chorus] (4 lines), [Outro] (2 lines)."""
            brief.durationSec <= 75 -> """
- Target duration: ${brief.durationSec} seconds (compact song arc).
- Use 14 to 18 short singable lines total (6-10 syllables per line).
- Recommended sections: [Intro], [Verse 1] (4 lines), [Chorus] (4 lines), [Verse 2] (4 lines), [Chorus] (4 lines), [Outro] (2 lines)."""
            brief.durationSec <= 150 -> """
- Target duration: ${brief.durationSec} seconds (full song structure).
- Use 24 to 32 short singable lines total (6-10 syllables per line).
- Recommended sections: [Intro], [Verse 1], [Pre-Chorus], [Chorus], [Verse 2], [Pre-Chorus], [Chorus], [Bridge], [Chorus], [Outro]."""
            else -> """
- Target duration: ${brief.durationSec} seconds (extended full-length song, up to 4 minutes).
- Use 36 to 48 short singable lines total (6-10 syllables per line) with dynamic instrumental breaks.
- Recommended sections: [Intro], [Verse 1], [Pre-Chorus], [Chorus], [Verse 2], [Pre-Chorus], [Chorus], [Instrumental Solo / Break], [Bridge], [Final Chorus], [Outro]."""
        }.trimIndent()

        val vocalSpec = when (brief.vocalMode.uppercase()) {
            "INST" -> "Instrumental only — DO NOT write sung words. Put short arrangement cues in brackets like [Warm analog synth pad enters] under [Intro], [Theme], [Bridge], [Outro]."
            "FEMALE" -> "Female lead vocal (specify tone & delivery in STYLE, e.g., warm breathy female vocal, bright clear female vocal)."
            "MALE" -> "Male lead vocal (specify tone & delivery in STYLE, e.g., raspy soulful male vocal, soft baritone male vocal)."
            "DUET" -> "Male and female duet (mark vocal entries cleanly like [Verse 1: male vocal], [Verse 2: female vocal], [Chorus: duet])."
            else -> "Choose the most fitting vocal style and specify it explicitly inside STYLE."
        }

        val langSpec = when (brief.language.uppercase()) {
            "ID" -> "Indonesian (Bahasa Indonesia) — natural, idiomatic, singable phrasing."
            "JP" -> "Japanese — natural rhythm and singable mora count."
            "ZH" -> "Mandarin Chinese — natural tonal flow and concise phrases."
            "ANY" -> "Choose the best-fitting language for the theme."
            else -> "English — vivid, concrete, singable imagery; avoid clichés."
        }

        val moodSpec = if (brief.mood.equals("AUTO", ignoreCase = true)) {
            "Infer the strongest emotional arc from the theme."
        } else {
            "Primary mood/energy: ${brief.mood.lowercase()}."
        }

        val cotNote = when (brief.cotMode) {
            1 -> "NOTE: Melody ABC planning is enabled — keep line meter consistent so melody phrasing stays tight."
            2 -> "NOTE: Full ABC planning (melody + chords) is enabled — keep verse/chorus rhythm regular and symmetrical."
            else -> "NOTE: Direct audio mode (no ABC planning) — clear section headers and natural rhythm are critical."
        }

        return """
You are an expert songwriter, music producer, and prompt engineer for YuE2-3B (a text-to-music AI model generating 48 kHz stereo songs from [Tags] and [Lyrics]).

Create a complete, original, ready-to-render song specification based on the brief below.

BRIEF:
- Theme / Concept: $cleanTheme
- $moodSpec
- Vocal Direction: $vocalSpec
- Lyrics Language: $langSpec
$cotNote

STRUCTURE & DURATION:
$structureSpec

YUE2-3B FORMATTING RULES:
1. STYLE must be ONE single line of concise, comma-separated tags (12-22 words total) covering:
   genre + subgenre, 2-4 core instruments, vocal character (or "instrumental"), mood/atmosphere, production texture, and exact tempo (e.g., "112 bpm").
   Never write full sentences in STYLE.
2. LYRICS must use clean section headers in square brackets ([Intro], [Verse 1], [Pre-Chorus], [Chorus], [Verse 2], [Bridge], [Outro]).
3. Never repeat filler lines endlessly; give every section forward musical motion and end cleanly on [Outro].
4. Do NOT include chord symbols, timestamps, markdown bolding, or commentary inside the output block.

Return ONLY the exact block below (no extra text before or after):

<<<YUE2_SONG>>>
TITLE: <2-5 word song title>
STYLE: <single comma-separated style tag line>
LYRICS:
<complete formatted lyrics with [Section] headers>
<<<END_YUE2_SONG>>>
""".trimIndent()
    }

    fun parseLlmResponse(rawInput: String): ParsedLlmSong? {
        if (rawInput.isBlank()) return null

        val unwrapped = rawInput
            .replace("\r\n", "\n")
            .replace(Regex("```[a-zA-Z]*\\n?"), "")
            .replace("```", "")
            .trim()

        val blockRegex = Regex(
            "<<<YUE2_SONG>>>(.*?)<<<END_YUE2_SONG>>>",
            setOf(RegexOption.DOT_MATCHES_ALL, RegexOption.IGNORE_CASE),
        )
        val block = blockRegex.find(unwrapped)?.groupValues?.get(1)?.trim() ?: unwrapped

        val title = Regex("(?im)^\\s*TITLE\\s*:\\s*(.+)$").find(block)?.groupValues?.get(1)?.trim()

        val styleMatch = Regex(
            "(?im)^\\s*(?:STYLE|TAGS)\\s*:\\s*(.+)$",
        ).find(block)
        val styleFromTags = if (styleMatch == null) {
            Regex("(?is)\\[Tags]\\s*\\n(.+?)(?=\\n\\s*\\[Lyrics]|$)").find(block)?.groupValues?.get(1)
        } else {
            null
        }
        val style = (styleMatch?.groupValues?.get(1) ?: styleFromTags ?: "")
            .lines()
            .joinToString(", ") { it.trim() }
            .trim(' ', ',')

        val lyricsHeader = Regex("(?im)^\\s*(?:LYRICS\\s*:|\\[Lyrics])\\s*$").find(block)
        val lyrics = if (lyricsHeader != null) {
            block.substring(lyricsHeader.range.last + 1).trim()
        } else {
            val inlineLyrics = Regex("(?is)^.*?LYRICS\\s*:\\s*(.+)$").find(block)?.groupValues?.get(1)?.trim()
            inlineLyrics ?: ""
        }

        val cleanedLyrics = lyrics
            .replace(Regex("(?i)<<<END_YUE2_SONG>>>"), "")
            .trim()

        if (style.isEmpty() && cleanedLyrics.isEmpty()) return null
        return ParsedLlmSong(
            title = title?.takeIf { it.isNotEmpty() },
            style = style,
            lyrics = cleanedLyrics,
        )
    }
}
