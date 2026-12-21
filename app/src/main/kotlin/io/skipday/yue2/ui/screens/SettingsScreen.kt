package io.skipday.yue2.ui.screens

import android.os.Build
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
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import io.skipday.yue2.ui.YuE2ViewModel
import io.skipday.yue2.ui.theme.*

@Composable
fun SettingsScreen(vm: YuE2ViewModel) {
    val backends by vm.backends.collectAsState()
    val engineError by vm.engineError.collectAsState()
    val backendPref by vm.backendPref.collectAsState()
    val kvType by vm.kvType.collectAsState()
    val nThreads by vm.nThreads.collectAsState()

    Column(
        modifier = Modifier
            .fillMaxSize()
            .verticalScroll(rememberScrollState())
            .padding(horizontal = 16.dp, vertical = 12.dp),
        verticalArrangement = Arrangement.spacedBy(12.dp),
    ) {
        Text("Settings", style = MaterialTheme.typography.headlineSmall, fontWeight = FontWeight.Bold)

        // Detected Hardware Backends
        Card(colors = CardDefaults.cardColors(containerColor = SurfaceDark), shape = RoundedCornerShape(16.dp)) {
            Column(Modifier.padding(14.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                Text("Detected Compute Backends", style = MaterialTheme.typography.titleSmall, color = AccentTeal)
                if (engineError != null) {
                    Text("Native load error: $engineError", color = AccentCoral, style = MaterialTheme.typography.bodySmall)
                } else if (backends.isEmpty()) {
                    Text("Probing devices...", style = MaterialTheme.typography.bodySmall, color = TextSecondary)
                } else {
                    backends.forEach { b ->
                        Row(
                            verticalAlignment = Alignment.CenterVertically,
                            horizontalArrangement = Arrangement.spacedBy(8.dp),
                        ) {
                            Icon(
                                when (b.kind) {
                                    "NPU" -> Icons.Rounded.Memory
                                    "GPU" -> Icons.Rounded.VideogameAsset
                                    else -> Icons.Rounded.DeveloperBoard
                                },
                                contentDescription = null,
                                tint = when (b.kind) {
                                    "NPU" -> AccentTeal
                                    "GPU" -> AccentPurple
                                    else -> TextSecondary
                                },
                                modifier = Modifier.size(20.dp),
                            )
                            Column {
                                Text("[${b.kind}] ${b.name}", fontWeight = FontWeight.SemiBold, style = MaterialTheme.typography.bodyMedium)
                                if (b.description.isNotBlank()) {
                                    Text(b.description, style = MaterialTheme.typography.labelSmall, color = TextSecondary)
                                }
                            }
                        }
                    }
                }
            }
        }

        // Backend Preference
        Card(colors = CardDefaults.cardColors(containerColor = SurfaceDark), shape = RoundedCornerShape(16.dp)) {
            Column(Modifier.padding(14.dp), verticalArrangement = Arrangement.spacedBy(10.dp)) {
                Text("Preferred Backend", style = MaterialTheme.typography.titleSmall, color = AccentTeal)
                SingleChoiceSegmentedButtonRow(Modifier.fillMaxWidth()) {
                    listOf("Auto", "NPU", "GPU", "CPU").forEachIndexed { idx, label ->
                        SegmentedButton(
                            selected = backendPref == idx,
                            onClick = { vm.setBackendPref(idx) },
                            shape = SegmentedButtonDefaults.itemShape(idx, 4),
                        ) {
                            Text(label, maxLines = 1, softWrap = false)
                        }
                    }
                }
                Text(
                    "Auto selects Hexagon NPU → Vulkan GPU → ARM64 CPU with seamless fallback. Audio VAE runs on GPU/CPU.",
                    style = MaterialTheme.typography.bodySmall,
                    color = TextSecondary,
                )
            }
        }

        // KV Cache & Threads
        Card(colors = CardDefaults.cardColors(containerColor = SurfaceDark), shape = RoundedCornerShape(16.dp)) {
            Column(Modifier.padding(14.dp), verticalArrangement = Arrangement.spacedBy(10.dp)) {
                Text("Memory & Performance", style = MaterialTheme.typography.titleSmall, color = AccentTeal)
                Text("AR KV Cache Precision", style = MaterialTheme.typography.bodyMedium)
                SingleChoiceSegmentedButtonRow(Modifier.fillMaxWidth()) {
                    listOf("F16", "Q8_0").forEachIndexed { idx, label ->
                        SegmentedButton(
                            selected = kvType == idx,
                            onClick = { vm.setKvType(idx) },
                            shape = SegmentedButtonDefaults.itemShape(idx, 2),
                        ) {
                            Text(label, maxLines = 1, softWrap = false)
                        }
                    }
                }
                Text(
                    "F16 preserves full precision; Q8_0 cuts KV memory in half for longer songs.",
                    style = MaterialTheme.typography.bodySmall,
                    color = TextSecondary,
                )
                Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween) {
                    Text("CPU Threads", style = MaterialTheme.typography.bodyMedium)
                    Text(if (nThreads == 0) "Auto" else "$nThreads", color = AccentPurple, fontWeight = FontWeight.SemiBold)
                }
                Slider(
                    value = nThreads.toFloat(),
                    onValueChange = { vm.setThreads(it.toInt()) },
                    valueRange = 0f..8f,
                    steps = 7,
                )
            }
        }

        // Device Info
        Card(colors = CardDefaults.cardColors(containerColor = SurfaceDark), shape = RoundedCornerShape(16.dp)) {
            Column(Modifier.padding(14.dp), verticalArrangement = Arrangement.spacedBy(4.dp)) {
                Text("Device Info", style = MaterialTheme.typography.titleSmall, color = AccentTeal)
                Text("${Build.MANUFACTURER} ${Build.MODEL}", style = MaterialTheme.typography.bodyMedium)
                Text("SoC: ${Build.HARDWARE} • Android ${Build.VERSION.RELEASE} (SDK ${Build.VERSION.SDK_INT})", style = MaterialTheme.typography.bodySmall, color = TextSecondary)
                Text("App: io.skipday.yue2 • Base model: m-a-p/YuE2-3B (CC-BY-NC-4.0)", style = MaterialTheme.typography.bodySmall, color = TextSecondary)
            }
        }
    }
}
