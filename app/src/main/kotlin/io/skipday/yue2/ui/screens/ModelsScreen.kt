package io.skipday.yue2.ui.screens

import android.content.Intent
import android.net.Uri
import android.os.Build
import android.os.Environment
import android.provider.Settings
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
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import io.skipday.yue2.data.ModelCatalog
import io.skipday.yue2.ui.YuE2ViewModel
import io.skipday.yue2.ui.theme.*

@Composable
fun ModelsScreen(vm: YuE2ViewModel) {
    val context = LocalContext.current
    val installed by vm.installedTiers.collectAsState()
    val selectedTierId by vm.selectedTierId.collectAsState()
    val dlTierId by vm.downloadingTierId.collectAsState()
    val dlProg by vm.downloadProgress.collectAsState()
    val dlErr by vm.downloadError.collectAsState()
    val hasAllFilesAccess = ModelCatalog.hasAllFilesAccess()
    val downloadDestLabel = if (hasAllFilesAccess) "Download/skipday_yue2/" else "app external files/models/"

    Column(
        modifier = Modifier
            .fillMaxSize()
            .verticalScroll(rememberScrollState())
            .padding(horizontal = 16.dp, vertical = 12.dp),
        verticalArrangement = Arrangement.spacedBy(12.dp),
    ) {
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.SpaceBetween,
            verticalAlignment = Alignment.CenterVertically,
        ) {
            Column(Modifier.weight(1f)) {
                Text("Models", style = MaterialTheme.typography.headlineSmall, fontWeight = FontWeight.Bold)
                Text(ModelCatalog.HF_REPO, style = MaterialTheme.typography.bodySmall, color = TextSecondary, maxLines = 1, overflow = TextOverflow.Ellipsis)
            }
            Row(verticalAlignment = Alignment.CenterVertically) {
                IconButton(onClick = {
                    context.startActivity(Intent(Intent.ACTION_VIEW, Uri.parse(ModelCatalog.HF_REPO_URL)))
                }) {
                    Icon(Icons.Rounded.OpenInNew, contentDescription = "Open Hugging Face repository")
                }
                IconButton(onClick = { vm.refreshModels() }) {
                    Icon(Icons.Rounded.Refresh, contentDescription = "Rescan local models")
                }
            }
        }

        if (!hasAllFilesAccess) {
            Card(colors = CardDefaults.cardColors(containerColor = AccentPurple.copy(alpha = 0.16f)), shape = RoundedCornerShape(12.dp)) {
                Column(Modifier.padding(12.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                    Text(
                        "Grant All Files Access so downloads save directly to Download/skipday_yue2/ and sideloaded GGUF files there are detected automatically.",
                        style = MaterialTheme.typography.bodySmall,
                        color = TextPrimary,
                    )
                    Button(
                        onClick = {
                            val intent = Intent(
                                Settings.ACTION_MANAGE_APP_ALL_FILES_ACCESS_PERMISSION,
                                Uri.parse("package:${context.packageName}"),
                            )
                            context.startActivity(intent)
                        },
                    ) {
                        Text("Allow Access")
                    }
                }
            }
        }

        if (dlErr != null) {
            Card(colors = CardDefaults.cardColors(containerColor = AccentCoral.copy(alpha = 0.16f))) {
                Text(
                    "Download error: $dlErr",
                    modifier = Modifier.padding(12.dp),
                    style = MaterialTheme.typography.bodySmall,
                    color = AccentCoral,
                )
            }
        }

        ModelCatalog.tiers.forEach { tier ->
            val isInstalled = tier.id in installed
            val isSelected = tier.id == selectedTierId
            val isDownloading = tier.id == dlTierId

            Card(
                colors = CardDefaults.cardColors(
                    containerColor = if (isSelected && isInstalled) SurfaceElevated else SurfaceDark
                ),
                shape = RoundedCornerShape(16.dp),
            ) {
                Column(Modifier.padding(14.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.SpaceBetween,
                        verticalAlignment = Alignment.CenterVertically,
                    ) {
                        Row(
                            modifier = Modifier.weight(1f),
                            verticalAlignment = Alignment.CenterVertically,
                            horizontalArrangement = Arrangement.spacedBy(8.dp),
                        ) {
                            Text(tier.label, style = MaterialTheme.typography.titleMedium, fontWeight = FontWeight.Bold, maxLines = 1)
                            Surface(color = AccentPurple.copy(alpha = 0.25f), shape = RoundedCornerShape(6.dp)) {
                                Text(
                                    tier.badge,
                                    modifier = Modifier.padding(horizontal = 6.dp, vertical = 2.dp),
                                    style = MaterialTheme.typography.labelSmall,
                                    color = AccentTeal,
                                    maxLines = 1,
                                    overflow = TextOverflow.Ellipsis,
                                )
                            }
                        }
                        Spacer(Modifier.width(8.dp))
                        Text(tier.approxTotalGb, style = MaterialTheme.typography.labelMedium, color = TextSecondary, maxLines = 1)
                    }

                    Text(tier.description, style = MaterialTheme.typography.bodySmall, color = TextSecondary)
                    Text(
                        "${tier.arFile} • ${tier.narFile} • ${ModelCatalog.VAE_FILE} (${tier.recommendedRamGb}GB+ RAM)",
                        style = MaterialTheme.typography.labelSmall,
                        color = TextSecondary.copy(alpha = 0.7f),
                    )

                    if (isDownloading && dlProg != null) {
                        val p = dlProg!!
                        val frac = if (p.bytesTotal > 0) (p.bytesDone.toFloat() / p.bytesTotal.toFloat()).coerceIn(0f, 1f) else 0f
                        LinearProgressIndicator(progress = { frac }, modifier = Modifier.fillMaxWidth())
                        Row(
                            Modifier.fillMaxWidth(),
                            horizontalArrangement = Arrangement.SpaceBetween,
                            verticalAlignment = Alignment.CenterVertically,
                        ) {
                            Text(
                                "[${p.fileIndex}/${p.fileCount}] ${p.fileName} (${p.bytesDone / (1024 * 1024)} / ${p.bytesTotal / (1024 * 1024)} MB)",
                                modifier = Modifier.weight(1f),
                                style = MaterialTheme.typography.labelSmall,
                                color = AccentTeal,
                                maxLines = 1,
                                overflow = TextOverflow.Ellipsis,
                            )
                            Spacer(Modifier.width(8.dp))
                            TextButton(onClick = { vm.cancelDownload() }, contentPadding = PaddingValues(0.dp)) {
                                Text("Cancel", color = AccentCoral, maxLines = 1)
                            }
                        }
                    } else {
                        Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                            if (isInstalled) {
                                Button(
                                    onClick = { vm.selectTier(tier.id) },
                                    colors = ButtonDefaults.buttonColors(
                                        containerColor = if (isSelected) AccentTeal else AccentPurple,
                                        contentColor = if (isSelected) BgDark else TextPrimary,
                                    ),
                                ) {
                                    Icon(if (isSelected) Icons.Rounded.Check else Icons.Rounded.PlayArrow, null, Modifier.size(18.dp))
                                    Spacer(Modifier.width(4.dp))
                                    Text(if (isSelected) "Active" else "Use Tier")
                                }
                                OutlinedButton(onClick = { vm.deleteTier(tier) }) {
                                    Icon(Icons.Rounded.DeleteOutline, null, Modifier.size(18.dp))
                                    Spacer(Modifier.width(4.dp))
                                    Text("Delete")
                                }
                            } else {
                                Button(
                                    onClick = { vm.downloadTier(tier) },
                                    enabled = dlTierId == null,
                                ) {
                                    Icon(Icons.Rounded.Download, null, Modifier.size(18.dp))
                                    Spacer(Modifier.width(4.dp))
                                    Text("Download (${tier.approxTotalGb})")
                                }
                            }
                        }
                    }
                }
            }
        }

        Card(colors = CardDefaults.cardColors(containerColor = SurfaceDark), shape = RoundedCornerShape(16.dp)) {
            Column(Modifier.padding(14.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                Row(
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                ) {
                    Icon(Icons.Rounded.CloudDownload, null, tint = AccentTeal, modifier = Modifier.size(20.dp))
                    Text("Manual Download (Hugging Face)", style = MaterialTheme.typography.titleSmall, fontWeight = FontWeight.SemiBold)
                }
                Text(
                    "In-app downloads save to: $downloadDestLabel",
                    style = MaterialTheme.typography.bodySmall,
                    color = AccentTeal,
                )
                Text(
                    "1. Open the repo and download 3 files for one tier: yue2-vae-f16.gguf + yue2-ar-<tier>.gguf + yue2-nar-<tier>.gguf.\n" +
                        "2. Place them inside Download/skipday_yue2/ on your device.\n" +
                        "3. Tap Refresh above to detect them.",
                    style = MaterialTheme.typography.bodySmall,
                    color = TextSecondary,
                )
                OutlinedButton(
                    onClick = {
                        context.startActivity(Intent(Intent.ACTION_VIEW, Uri.parse(ModelCatalog.HF_REPO_URL)))
                    },
                    modifier = Modifier.fillMaxWidth(),
                ) {
                    Icon(Icons.Rounded.OpenInNew, null, Modifier.size(18.dp))
                    Spacer(Modifier.width(8.dp))
                    Text("Open Hugging Face Repo", maxLines = 1, overflow = TextOverflow.Ellipsis)
                }
                Text(
                    "Model weights: m-a-p/YuE2-3B & YuE2-Vae (CC BY-NC 4.0, non-commercial use).",
                    style = MaterialTheme.typography.labelSmall,
                    color = TextSecondary.copy(alpha = 0.7f),
                )
            }
        }
    }
}
