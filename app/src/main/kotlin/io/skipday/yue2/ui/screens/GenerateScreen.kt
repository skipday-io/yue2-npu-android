package io.skipday.yue2.ui.screens

import androidx.compose.animation.AnimatedVisibility
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.rounded.*
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import io.skipday.yue2.data.ModelCatalog
import io.skipday.yue2.engine.EngineStage
import io.skipday.yue2.ui.YuE2ViewModel
import io.skipday.yue2.ui.theme.*
import kotlin.math.roundToInt

private val STYLE_PRESETS = listOf(
    "Indie Pop" to "upbeat indie pop, warm acoustic guitar, soft drums, bright female vocal, 115 bpm",
    "Lo-Fi Chill" to "lo-fi hip hop, dusty vinyl crackle, mellow rhodes chords, soft boom bap drums, 82 bpm",
    "Synthwave" to "retro 80s synthwave, pulsing analog bassline, lush reverb pads, driving drums, 118 bpm",
    "Acoustic Folk" to "intimate acoustic folk, fingerpicked steel guitar, gentle male vocal, warm analog tape, 92 bpm",
    "Rock Anthem" to "alternative rock, crunchy electric guitars, punchy live drums, emotional soaring vocal, 128 bpm",
)

private val SECTION_TAGS = listOf("[Intro]", "[Verse 1]", "[Chorus]", "[Verse 2]", "[Bridge]", "[Outro]", "[End]")

@Composable
fun GenerateScreen(vm: YuE2ViewModel, onOpenModels: () -> Unit) {
    val genState by vm.genState.collectAsState()
    val installed by vm.installedTiers.collectAsState()
    val selectedTierId by vm.selectedTierId.collectAsState()
    val selectedTier = ModelCatalog.tiers.firstOrNull { it.id == selectedTierId }
    val tierReady = selectedTierId in installed

    var style by remember { mutableStateOf(STYLE_PRESETS.first().second) }
    var lyrics by remember {
        mutableStateOf(
            "[Verse 1: female vocal]\nMorning sun across the wooden floor\nCoffee cooling by the open door\n\n[Chorus]\nWe got time to watch the clouds roll by\nBlue and golden in the summer sky"
        )
    }
    var cotMode by remember { mutableIntStateOf(0) } // 0=Off, 1=Melody, 2=Full
    var durationSec by remember { mutableFloatStateOf(30f) }
    var samplerType by remember { mutableIntStateOf(0) } // 0=Euler, 1=DPM-2
    var steps by remember { mutableIntStateOf(16) }
    var seed by remember { mutableStateOf("") }
    var abcOverride by remember { mutableStateOf("") }
    var legacyCfg by remember { mutableStateOf(false) }
    var showAdvanced by remember { mutableStateOf(false) }

    Column(
        modifier = Modifier
            .fillMaxSize()
            .verticalScroll(rememberScrollState())
            .padding(horizontal = 16.dp, vertical = 12.dp),
        verticalArrangement = Arrangement.spacedBy(14.dp),
    ) {
        // Header
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.SpaceBetween,
            verticalAlignment = Alignment.CenterVertically,
        ) {
            Column(modifier = Modifier.weight(1f)) {
                Text("YuE2 Studio", style = MaterialTheme.typography.headlineSmall, fontWeight = FontWeight.Bold, maxLines = 1)
                Text("On-device text-to-music • 48 kHz stereo", style = MaterialTheme.typography.bodySmall, color = TextSecondary, maxLines = 1)
            }
            Spacer(Modifier.width(8.dp))
            AssistChip(
                onClick = onOpenModels,
                label = { Text(if (tierReady) selectedTier?.label ?: "Ready" else "Get Model") },
                leadingIcon = {
                    Icon(
                        if (tierReady) Icons.Rounded.CheckCircle else Icons.Rounded.Download,
                        contentDescription = null,
                        tint = if (tierReady) AccentTeal else AccentCoral,
                        modifier = Modifier.size(16.dp),
                    )
                },
            )
        }

        // Style Prompt
        Card(colors = CardDefaults.cardColors(containerColor = SurfaceDark), shape = RoundedCornerShape(16.dp)) {
            Column(Modifier.padding(14.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                Text("Style & Instrumentation", style = MaterialTheme.typography.titleSmall, color = AccentTeal)
                Row(
                    modifier = Modifier.horizontalScroll(rememberScrollState()),
                    horizontalArrangement = Arrangement.spacedBy(6.dp),
                ) {
                    STYLE_PRESETS.forEach { (label, prompt) ->
                        FilterChip(
                            selected = style == prompt,
                            onClick = { style = prompt },
                            label = { Text(label) },
                        )
                    }
                }
                OutlinedTextField(
                    value = style,
                    onValueChange = { style = it },
                    modifier = Modifier.fillMaxWidth(),
                    minLines = 2,
                    maxLines = 4,
                    placeholder = { Text("Genre, vocal, instruments, tempo...") },
                )
            }
        }

        // Lyrics
        Card(colors = CardDefaults.cardColors(containerColor = SurfaceDark), shape = RoundedCornerShape(16.dp)) {
            Column(Modifier.padding(14.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                Text("Lyrics", style = MaterialTheme.typography.titleSmall, color = AccentTeal)
                Row(
                    modifier = Modifier.horizontalScroll(rememberScrollState()),
                    horizontalArrangement = Arrangement.spacedBy(6.dp),
                ) {
                    SECTION_TAGS.forEach { tag ->
                        SuggestionChip(
                            onClick = {
                                lyrics = if (lyrics.isEmpty()) "$tag\n" else "$lyrics\n\n$tag\n"
                            },
                            label = { Text(tag) },
                        )
                    }
                }
                OutlinedTextField(
                    value = lyrics,
                    onValueChange = { lyrics = it },
                    modifier = Modifier.fillMaxWidth(),
                    minLines = 5,
                    maxLines = 12,
                    placeholder = { Text("[Verse 1]\nWrite your lyrics here...") },
                )
            }
        }

        // ABC Planning + Duration + Quality
        Card(colors = CardDefaults.cardColors(containerColor = SurfaceDark), shape = RoundedCornerShape(16.dp)) {
            Column(Modifier.padding(14.dp), verticalArrangement = Arrangement.spacedBy(12.dp)) {
                Text("ABC Score Planning (Optional)", style = MaterialTheme.typography.titleSmall, color = AccentTeal)
                SingleChoiceSegmentedButtonRow(modifier = Modifier.fillMaxWidth()) {
                    listOf("Off", "Melody", "Full").forEachIndexed { idx, label ->
                        SegmentedButton(
                            selected = cotMode == idx,
                            onClick = { cotMode = idx },
                            shape = SegmentedButtonDefaults.itemShape(idx, 3),
                        ) {
                            Text(label)
                        }
                    }
                }

                Column {
                    Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween) {
                        Text("Max Duration", style = MaterialTheme.typography.bodyMedium)
                        Text("${durationSec.roundToInt()}s", color = AccentPurple, fontWeight = FontWeight.SemiBold)
                    }
                    Slider(
                        value = durationSec,
                        onValueChange = { durationSec = it },
                        valueRange = 10f..180f,
                        steps = 16,
                    )
                }

                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                ) {
                    listOf(
                        Triple("Fast", "Euler 16", 0 to 16),
                        Triple("Balanced", "Euler 24", 0 to 24),
                        Triple("Quality", "DPM2 32", 1 to 32),
                    ).forEach { (title, sub, cfg) ->
                        val (smp, st) = cfg
                        val selected = samplerType == smp && steps == st
                        Surface(
                            modifier = Modifier.weight(1f),
                            onClick = { samplerType = smp; steps = st },
                            shape = RoundedCornerShape(12.dp),
                            color = if (selected) AccentPurple.copy(alpha = 0.25f) else SurfaceElevated,
                            border = androidx.compose.foundation.BorderStroke(
                                1.dp,
                                if (selected) AccentPurple else TextSecondary.copy(alpha = 0.25f),
                            ),
                        ) {
                            Column(
                                modifier = Modifier.padding(horizontal = 6.dp, vertical = 10.dp),
                                horizontalAlignment = Alignment.CenterHorizontally,
                            ) {
                                Text(
                                    title,
                                    style = MaterialTheme.typography.labelMedium,
                                    fontWeight = if (selected) FontWeight.Bold else FontWeight.Medium,
                                    color = if (selected) TextPrimary else TextSecondary,
                                    maxLines = 1,
                                    softWrap = false,
                                )
                                Text(
                                    sub,
                                    style = MaterialTheme.typography.labelSmall,
                                    color = if (selected) AccentTeal else TextSecondary.copy(alpha = 0.8f),
                                    maxLines = 1,
                                    softWrap = false,
                                )
                            }
                        }
                    }
                }

                TextButton(
                    onClick = { showAdvanced = !showAdvanced },
                    contentPadding = PaddingValues(0.dp),
                ) {
                    Icon(if (showAdvanced) Icons.Rounded.ExpandLess else Icons.Rounded.ExpandMore, null)
                    Spacer(Modifier.width(4.dp))
                    Text("Advanced Options")
                }

                AnimatedVisibility(visible = showAdvanced) {
                    Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
                        OutlinedTextField(
                            value = seed,
                            onValueChange = { seed = it.filter(Char::isDigit) },
                            modifier = Modifier.fillMaxWidth(),
                            label = { Text("Seed (blank = random)") },
                            singleLine = true,
                        )
                        Row(
                            modifier = Modifier.fillMaxWidth(),
                            horizontalArrangement = Arrangement.SpaceBetween,
                            verticalAlignment = Alignment.CenterVertically,
                        ) {
                            Column(modifier = Modifier.weight(1f)) {
                                Text("Legacy CFG 1.01 (Off mode)", style = MaterialTheme.typography.bodyMedium)
                                Text("Matches original prompt guidance, ~2x slower AR", style = MaterialTheme.typography.labelSmall, color = TextSecondary)
                            }
                            Switch(checked = legacyCfg, onCheckedChange = { legacyCfg = it })
                        }
                        if (cotMode > 0) {
                            OutlinedTextField(
                                value = abcOverride,
                                onValueChange = { abcOverride = it },
                                modifier = Modifier.fillMaxWidth(),
                                minLines = 3,
                                maxLines = 6,
                                label = { Text("Custom ABC Score (optional)") },
                                textStyle = LocalTextStyle.current.copy(fontFamily = FontFamily.Monospace),
                            )
                        }
                    }
                }
            }
        }

        // Progress / Status Card
        if (genState.isRunning || genState.error != null || genState.lastResult != null) {
            Card(
                colors = CardDefaults.cardColors(
                    containerColor = when {
                        genState.error != null -> AccentCoral.copy(alpha = 0.14f)
                        genState.stage == EngineStage.DONE -> AccentTeal.copy(alpha = 0.12f)
                        else -> SurfaceElevated
                    }
                ),
                shape = RoundedCornerShape(16.dp),
            ) {
                Column(Modifier.padding(14.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.SpaceBetween,
                        verticalAlignment = Alignment.CenterVertically,
                    ) {
                        Text(
                            if (genState.error != null) "Generation Failed" else genState.stage.label,
                            fontWeight = FontWeight.SemiBold,
                            color = if (genState.error != null) AccentCoral else TextPrimary,
                        )
                        if (genState.activeBackend.isNotEmpty()) {
                            Surface(color = AccentPurple.copy(alpha = 0.25f), shape = RoundedCornerShape(8.dp)) {
                                Text(
                                    genState.activeBackend,
                                    modifier = Modifier.padding(horizontal = 8.dp, vertical = 2.dp),
                                    style = MaterialTheme.typography.labelSmall,
                                    color = AccentTeal,
                                )
                            }
                        }
                    }
                    if (genState.isRunning) {
                        if (genState.total > 0) {
                            LinearProgressIndicator(
                                progress = { (genState.current.toFloat() / genState.total.toFloat()).coerceIn(0f, 1f) },
                                modifier = Modifier.fillMaxWidth(),
                            )
                            Text(
                                "${genState.current} / ${genState.total}" +
                                    if (genState.tokensPerSec > 0f) "  •  %.1f tok/s".format(genState.tokensPerSec) else "",
                                style = MaterialTheme.typography.bodySmall,
                                color = TextSecondary,
                            )
                        } else {
                            LinearProgressIndicator(modifier = Modifier.fillMaxWidth())
                            Text(genState.message, style = MaterialTheme.typography.bodySmall, color = TextSecondary)
                        }
                    } else if (genState.error != null) {
                        Text(genState.error!!, style = MaterialTheme.typography.bodySmall, color = AccentCoral)
                    } else {
                        val r = genState.lastResult!!
                        val tokRate = if (r.tSem > 0.0) r.numSemantic / r.tSem else 0.0
                        Text(
                            "%.1fs audio in %.1fs • %.1f tok/s • Peak %.0f MB\nAR:%.1fs (%s) • Cond:%.1fs • NAR:%.1fs (%s) • VAE:%.1fs (%s)".format(
                                r.durationSec, r.tTotal, tokRate, r.peakRssMb,
                                r.tSem, r.backendAr, r.tCond, r.tNar, r.backendNar, r.tVae, r.backendVae
                            ),
                            style = MaterialTheme.typography.bodySmall,
                            color = AccentTeal,
                        )
                        if (r.abc.isNotBlank()) {
                            Text("Generated ABC preview:", style = MaterialTheme.typography.labelSmall, color = TextSecondary)
                            Text(
                                r.abc.take(360) + if (r.abc.length > 360) "..." else "",
                                style = MaterialTheme.typography.bodySmall.copy(fontFamily = FontFamily.Monospace),
                                color = TextPrimary,
                            )
                        }
                    }
                }
            }
        }

        // Action Button
        if (genState.isRunning) {
            Button(
                onClick = { vm.cancelGeneration() },
                modifier = Modifier.fillMaxWidth().height(54.dp),
                colors = ButtonDefaults.buttonColors(containerColor = AccentCoral),
                shape = RoundedCornerShape(16.dp),
            ) {
                Icon(Icons.Rounded.Stop, contentDescription = null)
                Spacer(Modifier.width(8.dp))
                Text("Cancel Generation", fontWeight = FontWeight.SemiBold)
            }
        } else {
            Button(
                onClick = {
                    vm.startGeneration(style, lyrics, cotMode, durationSec, samplerType, steps, seed, abcOverride, legacyCfg)
                },
                enabled = style.isNotBlank(),
                modifier = Modifier.fillMaxWidth().height(54.dp),
                colors = ButtonDefaults.buttonColors(containerColor = AccentPurple),
                shape = RoundedCornerShape(16.dp),
            ) {
                Icon(Icons.Rounded.GraphicEq, contentDescription = null)
                Spacer(Modifier.width(8.dp))
                Text("Generate Music", fontWeight = FontWeight.SemiBold)
            }
        }
        Spacer(Modifier.height(12.dp))
    }
}
