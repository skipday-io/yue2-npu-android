package io.skipday.yue2.ui.screens

import android.os.Build
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Text
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.RectangleShape
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import io.skipday.yue2.ui.YuE2ViewModel
import io.skipday.yue2.ui.theme.*

@Composable
fun SettingsScreen(vm: YuE2ViewModel) {
    val c = BraunTheme.colors
    val backends by vm.backends.collectAsState()
    val engineError by vm.engineError.collectAsState()
    val backendPref by vm.backendPref.collectAsState()
    val kvType by vm.kvType.collectAsState()
    val nThreads by vm.nThreads.collectAsState()
    val themeMode by vm.themeMode.collectAsState()
    val outputFormat by vm.outputFormat.collectAsState()

    Column(
        modifier = Modifier
            .fillMaxSize()
            .background(c.canvas),
    ) {
        BraunScreenHeader(
            code = "ALUNAN // DECK 04",
            title = "SYSTEM",
            subtitle = "THEME, AUDIO OUTPUT & COMPUTE BACKENDS",
        )

        Column(
            modifier = Modifier
                .fillMaxSize()
                .verticalScroll(rememberScrollState())
                .padding(horizontal = 10.dp, vertical = 10.dp),
            verticalArrangement = Arrangement.spacedBy(8.dp),
        ) {
            // 01 // APPEARANCE & AUDIO OUTPUT
            BraunModule(index = "01", title = "APPEARANCE & OUTPUT") {
                Text(
                    text = "CHASSIS FINISH",
                    fontFamily = FontFamily.Monospace,
                    fontSize = 9.sp,
                    fontWeight = FontWeight.Bold,
                    letterSpacing = 0.6.sp,
                    color = c.inkMuted,
                )
                BraunSegmentedRow(
                    options = listOf("SYSTEM", "LIGHT", "DARK"),
                    subLabels = listOf("AUTO", "ALUMINUM", "ANODIZED"),
                    selectedIndex = themeMode.coerceIn(0, 2),
                    onSelect = { vm.setThemeMode(it) },
                )

                Text(
                    text = "SAVED AUDIO FORMAT",
                    fontFamily = FontFamily.Monospace,
                    fontSize = 9.sp,
                    fontWeight = FontWeight.Bold,
                    letterSpacing = 0.6.sp,
                    color = c.inkMuted,
                )
                BraunSegmentedRow(
                    options = listOf("WAV", "M4A"),
                    subLabels = listOf("FASTEST · ID3", "AAC · COMPACT"),
                    selectedIndex = outputFormat.coerceIn(0, 1),
                    onSelect = { vm.setOutputFormat(it) },
                )
                Text(
                    text = "Both formats embed title & lyrics metadata. WAV writes instantly (lossless 48 kHz); M4A runs a ~1s hardware AAC pass (~85% smaller).",
                    fontSize = 10.sp,
                    color = c.inkMuted,
                    lineHeight = 14.sp,
                )
            }

            // 02 // DETECTED BACKENDS
            BraunModule(index = "02", title = "COMPUTE BACKENDS") {
                if (engineError != null) {
                    Text(
                        text = "NATIVE LOAD ERROR: $engineError",
                        fontFamily = FontFamily.Monospace,
                        fontSize = 10.sp,
                        color = c.red,
                    )
                } else if (backends.isEmpty()) {
                    Text(
                        text = "PROBING DEVICES...",
                        fontFamily = FontFamily.Monospace,
                        fontSize = 10.sp,
                        color = c.inkMuted,
                    )
                } else {
                    backends.forEach { b ->
                        Row(
                            modifier = Modifier
                                .fillMaxWidth()
                                .background(c.recessed, RectangleShape)
                                .border(1.dp, c.border, RectangleShape)
                                .padding(horizontal = 9.dp, vertical = 7.dp),
                            verticalAlignment = Alignment.CenterVertically,
                            horizontalArrangement = Arrangement.SpaceBetween,
                        ) {
                            Row(
                                modifier = Modifier.weight(1f),
                                verticalAlignment = Alignment.CenterVertically,
                                horizontalArrangement = Arrangement.spacedBy(8.dp),
                            ) {
                                BraunLed(
                                    color = when (b.kind) {
                                        "NPU" -> c.green
                                        "GPU" -> c.orange
                                        else -> c.inkMuted
                                    },
                                    size = 6.dp,
                                )
                                Column {
                                    Text(
                                        text = "${b.kind} // ${b.name}",
                                        fontFamily = FontFamily.Monospace,
                                        fontSize = 11.sp,
                                        fontWeight = FontWeight.Bold,
                                        color = c.ink,
                                        maxLines = 1,
                                        overflow = TextOverflow.Ellipsis,
                                    )
                                    if (b.description.isNotBlank()) {
                                        Text(
                                            text = b.description,
                                            fontFamily = FontFamily.Monospace,
                                            fontSize = 9.sp,
                                            color = c.inkMuted,
                                            maxLines = 1,
                                            overflow = TextOverflow.Ellipsis,
                                        )
                                    }
                                }
                            }
                            BraunTagBadge(
                                text = b.kind,
                                bg = if (b.kind == "NPU") c.green else c.surface,
                                fg = if (b.kind == "NPU") c.onAccent else c.ink,
                                border = null,
                            )
                        }
                    }
                }
            }

            // 03 // BACKEND ROUTING
            BraunModule(index = "03", title = "BACKEND ROUTING") {
                BraunSegmentedRow(
                    options = listOf("AUTO", "NPU", "GPU", "CPU"),
                    selectedIndex = backendPref,
                    onSelect = { vm.setBackendPref(it) },
                )
                Text(
                    text = "AUTO prioritizes Hexagon NPU (AR + Cond KV + NAR + Audio VAE at splits=1) → Vulkan GPU → ARM64 CPU.",
                    fontSize = 11.sp,
                    color = c.inkMuted,
                    lineHeight = 15.sp,
                )
            }

            // 04 // MEMORY & THREADS
            BraunModule(index = "04", title = "MEMORY & THREADS") {
                Text(
                    text = "AR KV CACHE PRECISION",
                    fontFamily = FontFamily.Monospace,
                    fontSize = 9.sp,
                    fontWeight = FontWeight.Bold,
                    letterSpacing = 0.6.sp,
                    color = c.inkMuted,
                )
                val kvUiIdx = when (kvType) {
                    2 -> 0 // AUTO
                    0 -> 1 // F16
                    1 -> 2 // Q8_0
                    else -> 0
                }
                BraunSegmentedRow(
                    options = listOf("AUTO", "F16", "Q8_0"),
                    subLabels = listOf("SMART", "FULL PREC", "HALF RAM"),
                    selectedIndex = kvUiIdx,
                    onSelect = { idx ->
                        vm.setKvType(
                            when (idx) {
                                0 -> 2 // AUTO
                                1 -> 0 // F16
                                else -> 1 // Q8_0
                            }
                        )
                    },
                )
                Text(
                    text = "AUTO uses F16 on short songs and Q8_0 on >60s or ABC runs to halve NPU RAM & thermal load.",
                    fontSize = 10.sp,
                    color = c.inkMuted,
                    lineHeight = 14.sp,
                )
                BraunLinearFader(
                    label = "CPU THREADS",
                    valueText = if (nThreads == 0) "AUTO" else "$nThreads",
                    value = nThreads.toFloat(),
                    valueRange = 0f..8f,
                    steps = 7,
                    onValueChange = { vm.setThreads(it.toInt()) },
                    tickCount = 9,
                )
            }

            // 05 // HARDWARE & LICENSE
            BraunModule(index = "05", title = "HARDWARE & LICENSE") {
                SpecRow("DEVICE", "${Build.MANUFACTURER} ${Build.MODEL}")
                SpecRow("SOC", Build.HARDWARE.uppercase())
                SpecRow("OS", "Android ${Build.VERSION.RELEASE} (SDK ${Build.VERSION.SDK_INT})")
                SpecRow("PACKAGE", "io.skipday.yue2")
                SpecRow("ENGINE", "llama.cpp (ggml-hexagon 2.0 + HTP_OP_UNARY_SIN)")
                SpecRow("APP LICENSE", "MIT (skipday-io)")
                SpecRow("WEIGHTS", "m-a-p/YuE2-3B & YuE2-Vae (CC BY-NC 4.0)")
            }

            Spacer(Modifier.height(6.dp))
        }
    }
}

@Composable
private fun SpecRow(label: String, value: String) {
    val c = BraunTheme.colors
    Row(
        modifier = Modifier
            .fillMaxWidth()
            .border(1.dp, c.border, RectangleShape)
            .background(c.recessed, RectangleShape)
            .padding(horizontal = 8.dp, vertical = 5.dp),
        horizontalArrangement = Arrangement.SpaceBetween,
        verticalAlignment = Alignment.CenterVertically,
    ) {
        Text(
            text = label,
            fontFamily = FontFamily.Monospace,
            fontSize = 9.sp,
            fontWeight = FontWeight.Bold,
            color = c.inkMuted,
        )
        Spacer(Modifier.width(12.dp))
        Text(
            text = value,
            fontFamily = FontFamily.Monospace,
            fontSize = 10.sp,
            fontWeight = FontWeight.SemiBold,
            color = c.ink,
            maxLines = 1,
            overflow = TextOverflow.Ellipsis,
        )
    }
}
