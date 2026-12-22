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

private fun formatClockSec(sec: Float): String {
    val s = sec.toInt().coerceAtLeast(0)
    return "%d:%02d".format(s / 60, s % 60)
}

@Composable
fun GenerateScreen(vm: YuE2ViewModel, onOpenModels: () -> Unit) {
    val c = BraunTheme.colors
    val context = LocalContext.current
    val clipboard = remember { context.getSystemService(Context.CLIPBOARD_SERVICE) as ClipboardManager }

    val genState by vm.genState.collectAsState()
    val installed by vm.installedTiers.collectAsState()
    val selectedTierId by vm.selectedTierId.collectAsState()
    val draft by vm.studioDraft.collectAsState()
    val selectedTier = ModelCatalog.tiers.firstOrNull { it.id == selectedTierId }
    val tierReady = selectedTierId in installed

    var showPromptPreview by remember { mutableStateOf(false) }
    var architectNotice by remember { mutableStateOf<Pair<Boolean, String>?>(null) }

    val generatedPrompt = remember(
        draft.songTheme,
        draft.vocalIdx,
        draft.langIdx,
        draft.moodIdx,
        draft.durationSec,
        draft.cotMode,
    ) {
        PromptTemplateBuilder.buildLlmPrompt(
            PromptBrief(
                theme = draft.songTheme,
                mood = PromptTemplateBuilder.MOOD_OPTIONS[draft.moodIdx],
                vocalMode = PromptTemplateBuilder.VOCAL_OPTIONS[draft.vocalIdx],
                language = PromptTemplateBuilder.LANG_OPTIONS[draft.langIdx],
                durationSec = draft.durationSec.roundToInt(),
                cotMode = draft.cotMode,
            )
        )
    }

    Column(
        modifier = Modifier
            .fillMaxSize()
            .background(c.canvas),
    ) {
        BraunScreenHeader(
            code = "ALUNAN // DECK 01",
            title = "STUDIO",
            subtitle = "YUE2-3B · 48 KHZ STEREO NPU SYNTH",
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
                    .border(1.dp, if (draft.showArchitect) c.borderStrong else c.border, RectangleShape),
            ) {
                Row(
                    modifier = Modifier
                        .fillMaxWidth()
                        .background(if (draft.showArchitect) c.ink else c.surface)
                        .clickable { vm.updateStudioDraft { it.copy(showArchitect = !it.showArchitect) } }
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
                            color = if (draft.showArchitect) c.displayMuted else c.border,
                        )
                        Text(
                            text = "LLM PROMPT ARCHITECT",
                            fontFamily = FontFamily.Monospace,
                            fontSize = 10.sp,
                            fontWeight = FontWeight.Bold,
                            letterSpacing = 0.8.sp,
                            color = if (draft.showArchitect) c.onInk else c.ink,
                            maxLines = 1,
                            overflow = TextOverflow.Ellipsis,
                        )
                    }
                    Text(
                        text = if (draft.showArchitect) "CLOSE" else "THEME → LLM",
                        fontFamily = FontFamily.Monospace,
                        fontSize = 9.sp,
                        fontWeight = FontWeight.Bold,
                        color = if (draft.showArchitect) c.orange else c.inkMuted,
                    )
                }

                AnimatedVisibility(visible = draft.showArchitect) {
                    Column(
                        modifier = Modifier
                            .fillMaxWidth()
                            .padding(10.dp),
                        verticalArrangement = Arrangement.spacedBy(8.dp),
                    ) {
                        Text(
                            text = "Enter a song idea → Copy prompt to any LLM (Gemini / ChatGPT / Claude) → Paste response to auto-fill Title, Style & Lyrics.",
                            fontSize = 11.sp,
                            color = c.inkMuted,
                            lineHeight = 15.sp,
                        )

                        BraunTextField(
                            value = draft.songTheme,
                            onValueChange = { value ->
                                vm.updateStudioDraft { it.copy(songTheme = value) }
                                architectNotice = null
                            },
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
                            selectedIndex = draft.vocalIdx,
                            onSelect = { idx -> vm.updateStudioDraft { it.copy(vocalIdx = idx) } },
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
                            selectedIndex = draft.langIdx,
                            onSelect = { idx -> vm.updateStudioDraft { it.copy(langIdx = idx) } },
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
                            selectedIndex = draft.moodIdx,
                            onSelect = { idx -> vm.updateStudioDraft { it.copy(moodIdx = idx) } },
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
                                text = "SYNCED: ${formatDurationLabel(draft.durationSec.roundToInt())} → ${PromptTemplateBuilder.durationGuidance(draft.durationSec.roundToInt())}",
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
                                    clipboard.setPrimaryClip(ClipData.newPlainText("Alunan LLM Prompt", generatedPrompt))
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
                                            architectNotice = true to "COULD NOT PARSE TITLE/STYLE/LYRICS"
                                        } else {
                                            vm.updateStudioDraft { cur ->
                                                cur.copy(
                                                    songTitle = parsed.title?.takeIf { it.isNotBlank() } ?: cur.songTitle,
                                                    style = parsed.style.ifBlank { cur.style },
                                                    lyrics = parsed.lyrics.ifBlank { cur.lyrics },
                                                )
                                            }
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

            // 01 // TITLE, STYLE & INSTRUMENTATION
            BraunModule(
                index = "01",
                title = "TRACK & STYLE",
                trailing = {
                    if (draft.songTitle.isNotBlank()) {
                        BraunMiniAction(
                            text = "CLR TITLE",
                            onClick = { vm.updateStudioDraft { it.copy(songTitle = "") } },
                            color = c.inkMuted,
                        )
                    }
                },
            ) {
                BraunTextField(
                    value = draft.songTitle,
                    onValueChange = { v -> vm.updateStudioDraft { it.copy(songTitle = v) } },
                    label = "SONG TITLE (OPTIONAL · AUTO-FILLED FROM LLM)",
                    placeholder = "e.g. Neon Rain Over Shibuya",
                    singleLine = true,
                )
                BraunChipStrip(
                    items = PromptTemplateBuilder.STYLE_PRESETS.map { it.first },
                    selectedItem = PromptTemplateBuilder.STYLE_PRESETS.firstOrNull { it.second == draft.style }?.first,
                    onSelect = { label ->
                        PromptTemplateBuilder.STYLE_PRESETS.firstOrNull { it.first == label }?.let { preset ->
                            vm.updateStudioDraft { it.copy(style = preset.second) }
                        }
                    },
                )
                BraunTextField(
                    value = draft.style,
                    onValueChange = { v -> vm.updateStudioDraft { it.copy(style = v) } },
                    label = "STYLE & INSTRUMENTATION",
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
                        onClick = { vm.updateStudioDraft { it.copy(lyrics = PromptTemplateBuilder.DEFAULT_LYRICS) } },
                        color = c.ink,
                    )
                    BraunMiniAction(
                        text = "CLEAR",
                        onClick = { vm.updateStudioDraft { it.copy(lyrics = "") } },
                        color = c.red,
                    )
                },
            ) {
                BraunChipStrip(
                    items = PromptTemplateBuilder.SECTION_TAGS,
                    selectedItem = null,
                    onSelect = { tag ->
                        vm.updateStudioDraft { cur ->
                            val updated = if (cur.lyrics.isBlank()) "$tag\n" else "${cur.lyrics.trimEnd()}\n\n$tag\n"
                            cur.copy(lyrics = updated)
                        }
                    },
                )
                BraunTextField(
                    value = draft.lyrics,
                    onValueChange = { v -> vm.updateStudioDraft { it.copy(lyrics = v) } },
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
                    selectedIndex = draft.cotMode,
                    onSelect = { idx -> vm.updateStudioDraft { it.copy(cotMode = idx) } },
                )

                BraunLinearFader(
                    label = "MAX DURATION",
                    valueText = formatDurationLabel(draft.durationSec.roundToInt()),
                    value = draft.durationSec,
                    valueRange = 10f..240f,
                    steps = 22,
                    onValueChange = { v -> vm.updateStudioDraft { it.copy(durationSec = v) } },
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
                    draft.samplerType == 2 && draft.steps <= 12 -> 0
                    draft.samplerType == 2 && draft.steps <= 18 -> 1
                    draft.samplerType == 2 -> 2
                    draft.samplerType == 0 && draft.steps <= 16 -> 0
                    draft.samplerType == 0 && draft.steps <= 24 -> 1
                    else -> 2
                }
                BraunSegmentedRow(
                    options = listOf("FAST", "BALANCED", "QUALITY"),
                    subLabels = listOf("DPM2M 12", "DPM2M 16", "DPM2M 24"),
                    selectedIndex = qIdx,
                    onSelect = { idx ->
                        vm.updateStudioDraft { cur ->
                            when (idx) {
                                0 -> cur.copy(samplerType = 2, steps = 12)
                                1 -> cur.copy(samplerType = 2, steps = 16)
                                else -> cur.copy(samplerType = 2, steps = 24)
                            }
                        }
                    },
                )

                Box(modifier = Modifier.fillMaxWidth().height(1.dp).background(c.border))

                Row(
                    modifier = Modifier
                        .fillMaxWidth()
                        .clickable { vm.updateStudioDraft { it.copy(showAdvanced = !it.showAdvanced) } }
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
                        text = if (draft.showAdvanced) "[-]" else "[+]",
                        fontFamily = FontFamily.Monospace,
                        fontSize = 10.sp,
                        fontWeight = FontWeight.Bold,
                        color = c.ink,
                    )
                }

                AnimatedVisibility(visible = draft.showAdvanced) {
                    Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
                        BraunTextField(
                            value = draft.seed,
                            onValueChange = { v -> vm.updateStudioDraft { it.copy(seed = v.filter(Char::isDigit)) } },
                            label = "SEED (BLANK = RANDOM)",
                            placeholder = "42",
                            singleLine = true,
                            mono = true,
                            keyboardType = KeyboardType.Number,
                        )
                        BraunRockerToggle(
                            title = "LEGACY CFG 1.01",
                            subtitle = "Original guidance in Off mode (~2x slower AR)",
                            checked = draft.legacyCfg,
                            onCheckedChange = { checked -> vm.updateStudioDraft { it.copy(legacyCfg = checked) } },
                        )
                        if (draft.cotMode > 0) {
                            BraunTextField(
                                value = draft.abcOverride,
                                onValueChange = { v -> vm.updateStudioDraft { it.copy(abcOverride = v) } },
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
                        val dispRate = if (genState.instantTokPerSec > 0f) genState.instantTokPerSec else genState.tokensPerSec
                        val tempColor = when {
                            genState.batteryTempC >= 45f -> c.red
                            genState.batteryTempC >= 41f -> c.orange
                            else -> c.displayMuted
                        }
                        if (genState.total > 0) {
                            val frac = (genState.current.toFloat() / genState.total.toFloat()).coerceIn(0f, 1f)
                            BraunProgressBar(progress = frac, trackColor = c.displaySurface, fillColor = c.orange)
                            Row(
                                modifier = Modifier.fillMaxWidth(),
                                horizontalArrangement = Arrangement.SpaceBetween,
                                verticalAlignment = Alignment.CenterVertically,
                            ) {
                                Text(
                                    text = "${genState.current} / ${genState.total}",
                                    fontFamily = FontFamily.Monospace,
                                    fontSize = 11.sp,
                                    fontWeight = FontWeight.Bold,
                                    color = c.displayInk,
                                )
                                if (dispRate > 0f) {
                                    Text(
                                        text = "%.1f TOK/S".format(dispRate),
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
                        Row(
                            modifier = Modifier.fillMaxWidth(),
                            horizontalArrangement = Arrangement.SpaceBetween,
                            verticalAlignment = Alignment.CenterVertically,
                        ) {
                            val etaLabel = if (genState.etaSec >= 0f) "  ·  ETA ${formatClockSec(genState.etaSec)}" else ""
                            Text(
                                text = "ELAPSED ${formatClockSec(genState.elapsedSec)}$etaLabel",
                                fontFamily = FontFamily.Monospace,
                                fontSize = 9.sp,
                                color = c.displayMuted,
                            )
                            if (genState.batteryTempC > 0f) {
                                Text(
                                    text = "%.1f°C".format(genState.batteryTempC),
                                    fontFamily = FontFamily.Monospace,
                                    fontSize = 9.sp,
                                    fontWeight = FontWeight.Bold,
                                    color = tempColor,
                                )
                            }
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
                        val abcPart = if (r.tAbc > 0.0) "ABC %.1fS · ".format(r.tAbc) else ""
                        Text(
                            text = "${abcPart}AR %.1fS [%s] · COND %.2fS · NAR %.1fS [%s] · VAE %.1fS [%s]".format(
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
                    onClick = { vm.startGeneration() },
                    enabled = draft.style.isNotBlank(),
                    modifier = Modifier.fillMaxWidth().height(50.dp),
                    containerColor = c.orange,
                )
            }

            Spacer(Modifier.height(6.dp))
        }
    }
}
