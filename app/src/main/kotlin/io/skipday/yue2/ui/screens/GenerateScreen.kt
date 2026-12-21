package io.skipday.yue2.ui.screens

import android.content.ClipData
import android.content.ClipboardManager
import android.content.Context
import androidx.compose.animation.AnimatedVisibility
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.rounded.*
import androidx.compose.material3.Text
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.RectangleShape
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.input.KeyboardType
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import io.skipday.yue2.data.ModelCatalog
import io.skipday.yue2.data.PromptBrief
import io.skipday.yue2.data.PromptTemplateBuilder
import io.skipday.yue2.engine.EngineStage
import io.skipday.yue2.ui.YuE2ViewModel
import io.skipday.yue2.ui.theme.*
import kotlin.math.roundToInt

private fun formatDurationLabel(sec: Int): String {
    return if (sec < 60) {
        "${sec}S"
    } else {
        "%d:%02d (%dS)".format(sec / 60, sec % 60, sec)
    }
}

@Composable
fun GenerateScreen(vm: YuE2ViewModel, onOpenModels: () -> Unit) {
    val c = BraunTheme.colors
    val context = LocalContext.current
    val clipboard = remember { context.getSystemService(Context.CLIPBOARD_SERVICE) as ClipboardManager }

    val genState by vm.genState.collectAsState()
    val installed by vm.installedTiers.collectAsState()
    val selectedTierId by vm.selectedTierId.collectAsState()
    val selectedTier = ModelCatalog.tiers.firstOrNull { it.id == selectedTierId }
    val tierReady = selectedTierId in installed

    var style by remember { mutableStateOf(PromptTemplateBuilder.DEFAULT_STYLE) }
    var lyrics by remember { mutableStateOf(PromptTemplateBuilder.DEFAULT_LYRICS) }
    var cotMode by remember { mutableIntStateOf(0) } // 0=Off, 1=Melody, 2=Full
    var durationSec by remember { mutableFloatStateOf(30f) }
    var samplerType by remember { mutableIntStateOf(0) } // 0=Euler, 1=DPM-2
    var steps by remember { mutableIntStateOf(16) }
    var seed by remember { mutableStateOf("") }
    var abcOverride by remember { mutableStateOf("") }
    var legacyCfg by remember { mutableStateOf(false) }
    var showAdvanced by remember { mutableStateOf(false) }

    // LLM Prompt Architect state
    var showArchitect by remember { mutableStateOf(false) }
    var showPromptPreview by remember { mutableStateOf(false) }
    var songTheme by remember { mutableStateOf("") }
    var vocalIdx by remember { mutableIntStateOf(0) }
    var langIdx by remember { mutableIntStateOf(0) }
    var moodIdx by remember { mutableIntStateOf(0) }
    var architectNotice by remember { mutableStateOf<Pair<Boolean, String>?>(null) }

    val generatedPrompt = remember(songTheme, vocalIdx, langIdx, moodIdx, durationSec, cotMode) {
        PromptTemplateBuilder.buildLlmPrompt(
            PromptBrief(
                theme = songTheme,
                mood = PromptTemplateBuilder.MOOD_OPTIONS[moodIdx],
                vocalMode = PromptTemplateBuilder.VOCAL_OPTIONS[vocalIdx],
                language = PromptTemplateBuilder.LANG_OPTIONS[langIdx],
                durationSec = durationSec.roundToInt(),
                cotMode = cotMode,
            )
        )
    }

    Column(
        modifier = Modifier
            .fillMaxSize()
            .background(c.canvas),
    ) {
        BraunScreenHeader(
            code = "YUE2-3B // DECK 01",
            title = "STUDIO",
            subtitle = "48 KHZ STEREO · ON-DEVICE NPU SYNTH",
            trailing = {
                Row(
                    modifier = Modifier
                        .clickable { onOpenModels() }
                        .background(c.recessed, RectangleShape)
                        .border(1.dp, if (tierReady) c.borderStrong else c.orange, RectangleShape)
                        .padding(horizontal = 8.dp, vertical = 6.dp),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(6.dp),
                ) {
                    BraunLed(color = if (tierReady) c.green else c.orange, size = 6.dp)
                    Text(
                        text = if (tierReady) (selectedTier?.label ?: "READY") else "NO MODEL",
                        fontFamily = FontFamily.Monospace,
                        fontSize = 10.sp,
                        fontWeight = FontWeight.Bold,
                        color = c.ink,
                        maxLines = 1,
                    )
                }
            },
        )

        Column(
            modifier = Modifier
                .fillMaxSize()
                .verticalScroll(rememberScrollState())
                .padding(horizontal = 10.dp, vertical = 10.dp),
            verticalArrangement = Arrangement.spacedBy(8.dp),
        ) {
            // 00 // LLM PROMPT ARCHITECT
            Column(
                modifier = Modifier
                    .fillMaxWidth()
                    .background(c.surface, RectangleShape)
                    .border(1.dp, if (showArchitect) c.borderStrong else c.border, RectangleShape),
            ) {
                Row(
                    modifier = Modifier
                        .fillMaxWidth()
                        .background(if (showArchitect) c.ink else c.surface)
                        .clickable { showArchitect = !showArchitect }
                        .padding(horizontal = 10.dp, vertical = 8.dp),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.SpaceBetween,
                ) {
                    Row(
                        modifier = Modifier.weight(1f),
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.spacedBy(6.dp),
                    ) {
                        Text(
                            text = "00",
                            fontFamily = FontFamily.Monospace,
                            fontSize = 10.sp,
                            fontWeight = FontWeight.Bold,
                            color = c.orange,
                        )
                        Text(
                            text = "//",
                            fontFamily = FontFamily.Monospace,
                            fontSize = 10.sp,
                            color = if (showArchitect) c.displayMuted else c.border,
                        )
                        Text(
                            text = "LLM PROMPT ARCHITECT",
                            fontFamily = FontFamily.Monospace,
                            fontSize = 10.sp,
                            fontWeight = FontWeight.Bold,
                            letterSpacing = 0.8.sp,
                            color = if (showArchitect) c.onInk else c.ink,
                            maxLines = 1,
                            overflow = TextOverflow.Ellipsis,
                        )
                    }
                    Text(
                        text = if (showArchitect) "CLOSE" else "THEME → LLM",
                        fontFamily = FontFamily.Monospace,
                        fontSize = 9.sp,
                        fontWeight = FontWeight.Bold,
                        color = if (showArchitect) c.orange else c.inkMuted,
                    )
                }

                AnimatedVisibility(visible = showArchitect) {
                    Column(
                        modifier = Modifier
                            .fillMaxWidth()
                            .padding(10.dp),
                        verticalArrangement = Arrangement.spacedBy(8.dp),
                    ) {
                        Text(
                            text = "Enter a song idea → Copy prompt to any LLM (Gemini / ChatGPT / Claude) → Paste response to auto-fill Style & Lyrics.",
                            fontSize = 11.sp,
                            color = c.inkMuted,
                            lineHeight = 15.sp,
                        )

                        BraunTextField(
                            value = songTheme,
                            onValueChange = { songTheme = it; architectNotice = null },
                            label = "SONG THEME / STORY",
                            placeholder = "e.g. Late-night motorcycle ride through Tokyo rain, bittersweet freedom",
                            minLines = 2,
                            maxLines = 4,
                        )

                        Text(
                            text = "VOCAL",
                            fontFamily = FontFamily.Monospace,
                            fontSize = 9.sp,
                            fontWeight = FontWeight.Bold,
                            color = c.inkMuted,
                        )
                        BraunSegmentedRow(
                            options = PromptTemplateBuilder.VOCAL_OPTIONS,
                            selectedIndex = vocalIdx,
                            onSelect = { vocalIdx = it },
                        )

                        Text(
                            text = "LANGUAGE",
                            fontFamily = FontFamily.Monospace,
                            fontSize = 9.sp,
                            fontWeight = FontWeight.Bold,
                            color = c.inkMuted,
                        )
                        BraunSegmentedRow(
                            options = PromptTemplateBuilder.LANG_OPTIONS,
                            selectedIndex = langIdx,
                            onSelect = { langIdx = it },
                        )

                        Text(
                            text = "MOOD",
                            fontFamily = FontFamily.Monospace,
                            fontSize = 9.sp,
                            fontWeight = FontWeight.Bold,
                            color = c.inkMuted,
                        )
                        BraunSegmentedRow(
                            options = PromptTemplateBuilder.MOOD_OPTIONS,
                            selectedIndex = moodIdx,
                            onSelect = { moodIdx = it },
                        )

                        Row(
                            modifier = Modifier
                                .fillMaxWidth()
                                .background(c.recessed)
                                .border(1.dp, c.border)
                                .padding(horizontal = 8.dp, vertical = 5.dp),
                            horizontalArrangement = Arrangement.SpaceBetween,
                            verticalAlignment = Alignment.CenterVertically,
                        ) {
                            Text(
                                text = "SYNCED: ${formatDurationLabel(durationSec.roundToInt())} → ${PromptTemplateBuilder.durationGuidance(durationSec.roundToInt())}",
                                modifier = Modifier.weight(1f),
                                fontFamily = FontFamily.Monospace,
                                fontSize = 9.sp,
                                fontWeight = FontWeight.Bold,
                                color = c.ink,
                                maxLines = 1,
                                overflow = TextOverflow.Ellipsis,
                            )
                            Spacer(Modifier.width(8.dp))
                            Text(
                                text = if (showPromptPreview) "HIDE" else "VIEW",
                                modifier = Modifier.clickable { showPromptPreview = !showPromptPreview },
                                fontFamily = FontFamily.Monospace,
                                fontSize = 9.sp,
                                fontWeight = FontWeight.Bold,
                                color = c.orange,
                            )
                        }

                        AnimatedVisibility(visible = showPromptPreview) {
                            Box(
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .heightIn(max = 180.dp)
                                    .background(c.displayBg)
                                    .border(1.dp, c.displayBorder)
                                    .verticalScroll(rememberScrollState())
                                    .padding(8.dp),
                            ) {
                                Text(
                                    text = generatedPrompt,
                                    fontFamily = FontFamily.Monospace,
                                    fontSize = 9.sp,
                                    lineHeight = 13.sp,
                                    color = c.displayInk,
                                )
                            }
                        }

                        Row(
                            modifier = Modifier.fillMaxWidth(),
                            horizontalArrangement = Arrangement.spacedBy(8.dp),
                        ) {
                            BraunButton(
                                text = "COPY PROMPT",
                                icon = Icons.Rounded.ContentCopy,
                                onClick = {
                                    clipboard.setPrimaryClip(ClipData.newPlainText("YuE2 LLM Prompt", generatedPrompt))
                                    architectNotice = false to "PROMPT COPIED — PASTE INTO ANY LLM"
                                },
                                modifier = Modifier.weight(1f),
                                containerColor = c.ink,
                                contentColor = c.onInk,
                                compact = true,
                            )
                            BraunButton(
                                text = "PASTE RESULT",
                                icon = Icons.Rounded.ContentPaste,
                                onClick = {
                                    val clipText = clipboard.primaryClip?.takeIf { it.itemCount > 0 }
                                        ?.getItemAt(0)?.coerceToText(context)?.toString().orEmpty()
                                    if (clipText.isBlank()) {
                                        architectNotice = true to "CLIPBOARD EMPTY"
                                    } else {
                                        val parsed = PromptTemplateBuilder.parseLlmResponse(clipText)
                                        if (parsed == null) {
                                            architectNotice = true to "COULD NOT PARSE STYLE/LYRICS"
                                        } else {
                                            if (parsed.style.isNotBlank()) style = parsed.style
                                            if (parsed.lyrics.isNotBlank()) lyrics = parsed.lyrics
                                            val tag = parsed.title?.let { " \"$it\"" } ?: ""
                                            architectNotice = false to "IMPORTED$tag — READY TO GENERATE"
                                        }
                                    }
                                },
                                modifier = Modifier.weight(1f),
                                containerColor = c.green,
                                compact = true,
                            )
                        }

                        if (architectNotice != null) {
                            val (isErr, msg) = architectNotice!!
                            Row(
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .background(if (isErr) c.red.copy(alpha = 0.12f) else c.green.copy(alpha = 0.12f))
                                    .border(1.dp, if (isErr) c.red else c.green)
                                    .padding(horizontal = 8.dp, vertical = 5.dp),
                                verticalAlignment = Alignment.CenterVertically,
                                horizontalArrangement = Arrangement.spacedBy(6.dp),
                            ) {
                                BraunLed(color = if (isErr) c.red else c.green, size = 5.dp)
                                Text(
                                    text = msg,
                                    fontFamily = FontFamily.Monospace,
                                    fontSize = 9.sp,
                                    fontWeight = FontWeight.Bold,
                                    color = if (isErr) c.red else c.green,
                                )
                            }
                        }
                    }
                }
            }

            // 01 // STYLE & INSTRUMENTATION
            BraunModule(index = "01", title = "STYLE & INSTRUMENTATION") {
                BraunChipStrip(
                    items = PromptTemplateBuilder.STYLE_PRESETS.map { it.first },
                    selectedItem = PromptTemplateBuilder.STYLE_PRESETS.firstOrNull { it.second == style }?.first,
                    onSelect = { label ->
                        PromptTemplateBuilder.STYLE_PRESETS.firstOrNull { it.first == label }?.let { style = it.second }
                    },
                )
                BraunTextField(
                    value = style,
                    onValueChange = { style = it },
                    placeholder = "genre, vocal character, instruments, mood, bpm",
                    minLines = 2,
                    maxLines = 4,
                    mono = true,
                )
            }

            // 02 // LYRICS
            BraunModule(
                index = "02",
                title = "LYRICS",
                trailing = {
                    BraunMiniAction(
                        text = "DEFAULT",
                        onClick = { lyrics = PromptTemplateBuilder.DEFAULT_LYRICS },
                        color = c.ink,
                    )
                    BraunMiniAction(
                        text = "CLEAR",
                        onClick = { lyrics = "" },
                        color = c.red,
                    )
                },
            ) {
                BraunChipStrip(
                    items = PromptTemplateBuilder.SECTION_TAGS,
                    selectedItem = null,
                    onSelect = { tag ->
                        lyrics = if (lyrics.isBlank()) "$tag\n" else "${lyrics.trimEnd()}\n\n$tag\n"
                    },
                )
                BraunTextField(
                    value = lyrics,
                    onValueChange = { lyrics = it },
                    placeholder = "[Intro]\n[Verse 1]\nWrite your lyrics here...",
                    minLines = 6,
                    maxLines = 14,
                    mono = true,
                )
            }

            // 03 // SYNTHESIS PARAMETERS
            BraunModule(index = "03", title = "SYNTHESIS PARAMETERS") {
                Text(
                    text = "ABC SCORE PLANNING",
                    fontFamily = FontFamily.Monospace,
                    fontSize = 9.sp,
                    fontWeight = FontWeight.Bold,
                    letterSpacing = 0.6.sp,
                    color = c.inkMuted,
                )
                BraunSegmentedRow(
                    options = listOf("OFF", "MELODY", "FULL"),
                    selectedIndex = cotMode,
                    onSelect = { cotMode = it },
                )

                BraunLinearFader(
                    label = "MAX DURATION",
                    valueText = formatDurationLabel(durationSec.roundToInt()),
                    value = durationSec,
                    valueRange = 10f..240f,
                    steps = 22,
                    onValueChange = { durationSec = it },
                    tickCount = 9,
                )

                Text(
                    text = "DIFFUSION QUALITY",
                    fontFamily = FontFamily.Monospace,
                    fontSize = 9.sp,
                    fontWeight = FontWeight.Bold,
                    letterSpacing = 0.6.sp,
                    color = c.inkMuted,
                )
                val qIdx = when {
                    samplerType == 0 && steps == 16 -> 0
                    samplerType == 0 && steps == 24 -> 1
                    else -> 2
                }
                BraunSegmentedRow(
                    options = listOf("FAST", "BALANCED", "QUALITY"),
                    subLabels = listOf("EULER 16", "EULER 24", "DPM2 32"),
                    selectedIndex = qIdx,
                    onSelect = { idx ->
                        when (idx) {
                            0 -> { samplerType = 0; steps = 16 }
                            1 -> { samplerType = 0; steps = 24 }
                            else -> { samplerType = 1; steps = 32 }
                        }
                    },
                )

                Box(modifier = Modifier.fillMaxWidth().height(1.dp).background(c.border))

                Row(
                    modifier = Modifier
                        .fillMaxWidth()
                        .clickable { showAdvanced = !showAdvanced }
                        .padding(vertical = 2.dp),
                    horizontalArrangement = Arrangement.SpaceBetween,
                    verticalAlignment = Alignment.CenterVertically,
                ) {
                    Text(
                        text = "ADVANCED CONTROLS",
                        fontFamily = FontFamily.Monospace,
                        fontSize = 9.sp,
                        fontWeight = FontWeight.Bold,
                        letterSpacing = 0.6.sp,
                        color = c.inkMuted,
                    )
                    Text(
                        text = if (showAdvanced) "[-]" else "[+]",
                        fontFamily = FontFamily.Monospace,
                        fontSize = 10.sp,
                        fontWeight = FontWeight.Bold,
                        color = c.ink,
                    )
                }

                AnimatedVisibility(visible = showAdvanced) {
                    Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
                        BraunTextField(
                            value = seed,
                            onValueChange = { seed = it.filter(Char::isDigit) },
                            label = "SEED (BLANK = RANDOM)",
                            placeholder = "42",
                            singleLine = true,
                            mono = true,
                            keyboardType = KeyboardType.Number,
                        )
                        BraunRockerToggle(
                            title = "LEGACY CFG 1.01",
                            subtitle = "Original guidance in Off mode (~2x slower AR)",
                            checked = legacyCfg,
                            onCheckedChange = { legacyCfg = it },
                        )
                        if (cotMode > 0) {
                            BraunTextField(
                                value = abcOverride,
                                onValueChange = { abcOverride = it },
                                label = "CUSTOM ABC SCORE (OPTIONAL)",
                                placeholder = "X:1\nM:4/4\nK:C\n...",
                                minLines = 3,
                                maxLines = 6,
                                mono = true,
                            )
                        }
                    }
                }
            }

            // Recessed Dark VFD/LCD Telemetry Bay
            if (genState.isRunning || genState.error != null || genState.lastResult != null) {
                Column(
                    modifier = Modifier
                        .fillMaxWidth()
                        .background(c.displayBg, RectangleShape)
                        .border(1.dp, c.displayBorder, RectangleShape)
                        .padding(10.dp),
                    verticalArrangement = Arrangement.spacedBy(6.dp),
                ) {
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.SpaceBetween,
                        verticalAlignment = Alignment.CenterVertically,
                    ) {
                        Row(
                            verticalAlignment = Alignment.CenterVertically,
                            horizontalArrangement = Arrangement.spacedBy(6.dp),
                            modifier = Modifier.weight(1f),
                        ) {
                            BraunLed(
                                color = when {
                                    genState.error != null -> c.red
                                    genState.stage == EngineStage.DONE -> c.green
                                    else -> c.orange
                                },
                                size = 6.dp,
                            )
                            Text(
                                text = (if (genState.error != null) "GENERATION FAILED" else genState.stage.label).uppercase(),
                                fontFamily = FontFamily.Monospace,
                                fontSize = 10.sp,
                                fontWeight = FontWeight.Bold,
                                letterSpacing = 0.6.sp,
                                color = when {
                                    genState.error != null -> c.displayError
                                    genState.stage == EngineStage.DONE -> c.displaySuccess
                                    else -> c.displayInk
                                },
                                maxLines = 1,
                                overflow = TextOverflow.Ellipsis,
                            )
                        }
                        if (genState.activeBackend.isNotEmpty()) {
                            BraunTagBadge(
                                text = genState.activeBackend,
                                bg = c.displaySurface,
                                fg = c.orange,
                                border = c.displayBorder,
                            )
                        }
                    }

                    if (genState.isRunning) {
                        if (genState.total > 0) {
                            val frac = (genState.current.toFloat() / genState.total.toFloat()).coerceIn(0f, 1f)
                            BraunProgressBar(progress = frac, trackColor = c.displaySurface, fillColor = c.orange)
                            Row(
                                modifier = Modifier.fillMaxWidth(),
                                horizontalArrangement = Arrangement.SpaceBetween,
                            ) {
                                Text(
                                    text = "${genState.current} / ${genState.total}",
                                    fontFamily = FontFamily.Monospace,
                                    fontSize = 11.sp,
                                    fontWeight = FontWeight.Bold,
                                    color = c.displayInk,
                                )
                                if (genState.tokensPerSec > 0f) {
                                    Text(
                                        text = "%.1f TOK/S".format(genState.tokensPerSec),
                                        fontFamily = FontFamily.Monospace,
                                        fontSize = 11.sp,
                                        fontWeight = FontWeight.Bold,
                                        color = c.orange,
                                    )
                                }
                            }
                        } else {
                            BraunProgressBar(progress = null, trackColor = c.displaySurface, fillColor = c.orange)
                            Text(
                                text = genState.message.uppercase(),
                                fontFamily = FontFamily.Monospace,
                                fontSize = 10.sp,
                                color = c.displayMuted,
                                maxLines = 1,
                                overflow = TextOverflow.Ellipsis,
                            )
                        }
                    } else if (genState.error != null) {
                        Text(
                            text = genState.error!!,
                            fontFamily = FontFamily.Monospace,
                            fontSize = 10.sp,
                            color = c.displayErrorSoft,
                        )
                    } else {
                        val r = genState.lastResult!!
                        val tokRate = if (r.tSem > 0.0) r.numSemantic / r.tSem else 0.0
                        Text(
                            text = "%.1fS AUDIO IN %.1fS  |  %.1f TOK/S  |  PEAK %.0f MB".format(
                                r.durationSec, r.tTotal, tokRate, r.peakRssMb
                            ),
                            fontFamily = FontFamily.Monospace,
                            fontSize = 10.sp,
                            fontWeight = FontWeight.Bold,
                            color = c.displaySuccess,
                        )
                        Text(
                            text = "AR %.1fS [%s] · COND %.1fS · NAR %.1fS [%s] · VAE %.1fS [%s]".format(
                                r.tSem, r.backendAr, r.tCond, r.tNar, r.backendNar, r.tVae, r.backendVae
                            ),
                            fontFamily = FontFamily.Monospace,
                            fontSize = 9.sp,
                            color = c.displayMuted,
                        )
                        if (r.abc.isNotBlank()) {
                            Box(Modifier.fillMaxWidth().height(1.dp).background(c.displayDivider))
                            Text(
                                text = "ABC PREVIEW: " + r.abc.take(280) + if (r.abc.length > 280) "..." else "",
                                fontFamily = FontFamily.Monospace,
                                fontSize = 9.sp,
                                color = c.displayInk,
                            )
                        }
                    }
                }
            }

            // Primary Trigger
            if (genState.isRunning) {
                BraunButton(
                    text = "ABORT GENERATION",
                    icon = Icons.Rounded.Stop,
                    onClick = { vm.cancelGeneration() },
                    modifier = Modifier.fillMaxWidth().height(50.dp),
                    containerColor = c.red,
                )
            } else {
                BraunButton(
                    text = "GENERATE AUDIO",
                    icon = Icons.Rounded.GraphicEq,
                    onClick = {
                        vm.startGeneration(style, lyrics, cotMode, durationSec, samplerType, steps, seed, abcOverride, legacyCfg)
                    },
                    enabled = style.isNotBlank(),
                    modifier = Modifier.fillMaxWidth().height(50.dp),
                    containerColor = c.orange,
                )
            }

            Spacer(Modifier.height(6.dp))
        }
    }
}
