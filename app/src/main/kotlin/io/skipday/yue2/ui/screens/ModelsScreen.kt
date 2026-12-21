package io.skipday.yue2.ui.screens

import android.content.Intent
import android.net.Uri
import android.provider.Settings
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.rounded.OpenInNew
import androidx.compose.material.icons.rounded.*
import androidx.compose.material3.Text
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.RectangleShape
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import io.skipday.yue2.data.DownloadStatus
import io.skipday.yue2.data.ModelCatalog
import io.skipday.yue2.service.DownloadService
import io.skipday.yue2.ui.YuE2ViewModel
import io.skipday.yue2.ui.theme.*

@Composable
fun ModelsScreen(vm: YuE2ViewModel) {
    val c = BraunTheme.colors
    val context = LocalContext.current
    val installed by vm.installedTiers.collectAsState()
    val partialBytesMap by vm.partialTierBytes.collectAsState()
    val selectedTierId by vm.selectedTierId.collectAsState()
    val dlState by vm.downloadState.collectAsState()

    val isAnyActive = dlState.status == DownloadStatus.DOWNLOADING || dlState.status == DownloadStatus.WAITING_NETWORK
    val hasAllFilesAccess = ModelCatalog.hasAllFilesAccess()
    val downloadDestLabel = if (hasAllFilesAccess) "Download/skipday_yue2/" else "app external files/models/"

    Column(
        modifier = Modifier
            .fillMaxSize()
            .background(c.canvas),
    ) {
        BraunScreenHeader(
            code = "YUE2-3B // DECK 02",
            title = "MODELS",
            subtitle = ModelCatalog.HF_REPO,
            trailing = {
                BraunIconKey(
                    icon = Icons.AutoMirrored.Rounded.OpenInNew,
                    contentDescription = "Open Hugging Face repository",
                    onClick = {
                        context.startActivity(Intent(Intent.ACTION_VIEW, Uri.parse(ModelCatalog.HF_REPO_URL)))
                    },
                )
                BraunIconKey(
                    icon = Icons.Rounded.Refresh,
                    contentDescription = "Rescan local models",
                    onClick = { vm.refreshModels() },
                )
            },
        )

        Column(
            modifier = Modifier
                .fillMaxSize()
                .verticalScroll(rememberScrollState())
                .padding(horizontal = 10.dp, vertical = 10.dp),
            verticalArrangement = Arrangement.spacedBy(8.dp),
        ) {
            if (!hasAllFilesAccess) {
                BraunModule(
                    index = "!",
                    title = "STORAGE ACCESS REQUIRED",
                    borderColor = c.orange,
                ) {
                    Text(
                        "Grant All Files Access so downloads save directly into Download/skipday_yue2/ and sideloaded GGUF files there are detected automatically.",
                        fontSize = 11.sp,
                        color = c.ink,
                    )
                    BraunButton(
                        text = "ALLOW ALL FILES ACCESS",
                        onClick = {
                            val intent = Intent(
                                Settings.ACTION_MANAGE_APP_ALL_FILES_ACCESS_PERMISSION,
                                Uri.parse("package:${context.packageName}"),
                            )
                            context.startActivity(intent)
                        },
                        compact = true,
                        containerColor = c.orange,
                    )
                }
            }

            if (dlState.status == DownloadStatus.ERROR && dlState.error != null) {
                Column(
                    modifier = Modifier
                        .fillMaxWidth()
                        .background(c.red.copy(alpha = 0.12f))
                        .border(1.dp, c.red)
                        .padding(10.dp),
                    verticalArrangement = Arrangement.spacedBy(6.dp),
                ) {
                    Row(
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.spacedBy(8.dp),
                    ) {
                        BraunLed(color = c.red, size = 6.dp)
                        Text(
                            text = "DOWNLOAD INTERRUPTED (${dlState.tierLabel}): ${dlState.error}",
                            fontFamily = FontFamily.Monospace,
                            fontSize = 10.sp,
                            fontWeight = FontWeight.Bold,
                            color = c.red,
                        )
                    }
                    if (dlState.tierId.isNotBlank()) {
                        BraunButton(
                            text = "RESUME ${dlState.tierLabel}",
                            icon = Icons.Rounded.PlayArrow,
                            onClick = { vm.resumeDownload(dlState.tierId) },
                            containerColor = c.orange,
                            compact = true,
                        )
                    }
                }
            }

            ModelCatalog.tiers.forEachIndexed { idx, tier ->
                val isInstalled = tier.id in installed
                val isSelected = tier.id == selectedTierId
                val isThisActive = isAnyActive && dlState.tierId == tier.id
                val isThisPaused = dlState.status == DownloadStatus.PAUSED && dlState.tierId == tier.id
                val partialBytes = partialBytesMap[tier.id] ?: 0L
                val hasPartial = !isInstalled && (partialBytes > 0L || isThisPaused)

                val ledColor = when {
                    isInstalled && isSelected -> c.green
                    isInstalled -> c.ink
                    isThisActive && dlState.status == DownloadStatus.WAITING_NETWORK -> c.amber
                    isThisActive -> c.orange
                    hasPartial -> c.amber
                    else -> c.border
                }

                BraunModule(
                    index = "0${idx + 1}",
                    title = tier.label,
                    borderColor = when {
                        isSelected && isInstalled -> c.borderStrong
                        isThisActive -> c.orange
                        else -> c.border
                    },
                    trailing = {
                        BraunTagBadge(
                            text = tier.badge.uppercase(),
                            bg = if (isSelected && isInstalled) c.green else c.recessed,
                            fg = if (isSelected && isInstalled) c.onAccent else c.ink,
                            border = null,
                        )
                        Text(
                            text = tier.approxTotalGb.uppercase(),
                            fontFamily = FontFamily.Monospace,
                            fontSize = 10.sp,
                            fontWeight = FontWeight.Bold,
                            color = c.ink,
                        )
                        BraunLed(color = ledColor, size = 6.dp)
                    },
                ) {
                    Text(
                        text = tier.description,
                        fontSize = 11.sp,
                        color = c.inkMuted,
                        lineHeight = 15.sp,
                    )
                    Text(
                        text = "${tier.arFile}  ·  ${tier.narFile}  ·  ${ModelCatalog.VAE_FILE}  [${tier.recommendedRamGb}GB+ RAM]",
                        fontFamily = FontFamily.Monospace,
                        fontSize = 9.sp,
                        color = c.inkMuted.copy(alpha = 0.85f),
                    )

                    if (isThisActive) {
                        val isWaitingNet = dlState.status == DownloadStatus.WAITING_NETWORK
                        val mbDone = dlState.bytesDone / (1024 * 1024)
                        val mbTotal = dlState.bytesTotal / (1024 * 1024)
                        val speedMb = dlState.speedBytesPerSec / (1024f * 1024f)
                        val etaStr = DownloadService.formatEta(dlState.etaSeconds)
                        val pct = (dlState.fraction * 100f).toInt().coerceIn(0, 100)

                        Column(
                            modifier = Modifier
                                .fillMaxWidth()
                                .background(c.displayBg)
                                .border(1.dp, c.displayBorder)
                                .padding(8.dp),
                            verticalArrangement = Arrangement.spacedBy(6.dp),
                        ) {
                            Row(
                                modifier = Modifier.fillMaxWidth(),
                                horizontalArrangement = Arrangement.SpaceBetween,
                                verticalAlignment = Alignment.CenterVertically,
                            ) {
                                Row(
                                    verticalAlignment = Alignment.CenterVertically,
                                    horizontalArrangement = Arrangement.spacedBy(5.dp),
                                    modifier = Modifier.weight(1f),
                                ) {
                                    BraunLed(color = if (isWaitingNet) c.amber else c.orange, size = 5.dp)
                                    Text(
                                        text = if (isWaitingNet) {
                                            dlState.statusDetail.uppercase().ifBlank { "WAITING FOR NETWORK..." }
                                        } else {
                                            "[${dlState.fileIndex}/${dlState.fileCount}] ${dlState.fileName}"
                                        },
                                        fontFamily = FontFamily.Monospace,
                                        fontSize = 9.sp,
                                        fontWeight = FontWeight.Bold,
                                        color = if (isWaitingNet) c.amber else c.displayInk,
                                        maxLines = 1,
                                        overflow = TextOverflow.Ellipsis,
                                    )
                                }
                                if (!isWaitingNet && mbTotal > 0L) {
                                    Text(
                                        text = "$pct%",
                                        fontFamily = FontFamily.Monospace,
                                        fontSize = 10.sp,
                                        fontWeight = FontWeight.Bold,
                                        color = c.orange,
                                    )
                                }
                            }

                            BraunProgressBar(
                                progress = if (isWaitingNet || dlState.bytesTotal <= 0L) null else dlState.fraction,
                                trackColor = c.displaySurface,
                                fillColor = if (isWaitingNet) c.amber else c.orange,
                            )

                            Row(
                                modifier = Modifier.fillMaxWidth(),
                                horizontalArrangement = Arrangement.SpaceBetween,
                                verticalAlignment = Alignment.CenterVertically,
                            ) {
                                val metricsText = buildString {
                                    if (mbTotal > 0L) append("$mbDone/$mbTotal MB") else append("$mbDone MB")
                                    if (!isWaitingNet && dlState.speedBytesPerSec > 0L) {
                                        append(" · %.1f MB/S".format(speedMb))
                                    }
                                    if (!isWaitingNet && etaStr.isNotBlank()) {
                                        append(" · ETA ${etaStr.uppercase()}")
                                    }
                                }
                                Text(
                                    text = metricsText,
                                    modifier = Modifier.weight(1f),
                                    fontFamily = FontFamily.Monospace,
                                    fontSize = 9.sp,
                                    color = c.displayMuted,
                                    maxLines = 1,
                                    overflow = TextOverflow.Ellipsis,
                                )
                                Spacer(Modifier.width(6.dp))
                                Row(horizontalArrangement = Arrangement.spacedBy(4.dp)) {
                                    BraunMiniAction(
                                        text = "PAUSE",
                                        onClick = { vm.pauseDownload() },
                                        color = c.amber,
                                    )
                                    BraunMiniAction(
                                        text = "CANCEL",
                                        onClick = { vm.cancelDownload(clearPartial = false) },
                                        color = c.red,
                                    )
                                }
                            }
                        }
                    } else {
                        if (hasPartial) {
                            val partialMb = partialBytes / (1024 * 1024)
                            Row(
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .background(c.recessed)
                                    .border(1.dp, c.amber)
                                    .padding(horizontal = 8.dp, vertical = 5.dp),
                                horizontalArrangement = Arrangement.SpaceBetween,
                                verticalAlignment = Alignment.CenterVertically,
                            ) {
                                Row(
                                    verticalAlignment = Alignment.CenterVertically,
                                    horizontalArrangement = Arrangement.spacedBy(5.dp),
                                ) {
                                    BraunLed(color = c.amber, size = 5.dp)
                                    Text(
                                        text = if (partialMb > 0L) "PAUSED · $partialMb MB SAVED ON DISK" else "PAUSED · READY TO RESUME",
                                        fontFamily = FontFamily.Monospace,
                                        fontSize = 9.sp,
                                        fontWeight = FontWeight.Bold,
                                        color = c.ink,
                                    )
                                }
                            }
                        }
                        Row(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                            if (isInstalled) {
                                BraunButton(
                                    text = if (isSelected) "ACTIVE TIER" else "USE TIER",
                                    icon = if (isSelected) Icons.Rounded.Check else Icons.Rounded.PlayArrow,
                                    onClick = { vm.selectTier(tier.id) },
                                    containerColor = if (isSelected) c.green else c.ink,
                                    contentColor = if (isSelected) c.onAccent else c.onInk,
                                    compact = true,
                                )
                                BraunButton(
                                    text = "DELETE",
                                    icon = Icons.Rounded.DeleteOutline,
                                    onClick = { vm.deleteTier(tier) },
                                    containerColor = c.red,
                                    outlined = true,
                                    compact = true,
                                )
                            } else if (hasPartial) {
                                BraunButton(
                                    text = "RESUME DOWNLOAD",
                                    icon = Icons.Rounded.PlayArrow,
                                    onClick = { vm.resumeDownload(tier.id) },
                                    enabled = !isAnyActive,
                                    containerColor = c.orange,
                                    compact = true,
                                )
                                BraunButton(
                                    text = "CLEAR",
                                    icon = Icons.Rounded.DeleteOutline,
                                    onClick = { vm.clearPartialDownload(tier) },
                                    enabled = !isAnyActive,
                                    containerColor = c.red,
                                    outlined = true,
                                    compact = true,
                                )
                            } else {
                                BraunButton(
                                    text = "DOWNLOAD  ${tier.approxTotalGb.uppercase()}",
                                    icon = Icons.Rounded.Download,
                                    onClick = { vm.downloadTier(tier) },
                                    enabled = !isAnyActive,
                                    containerColor = c.orange,
                                    compact = true,
                                )
                            }
                        }
                    }
                }
            }

            // Manual Download / Hugging Face Module
            BraunModule(index = "HF", title = "MANUAL DOWNLOAD (HUGGING FACE)") {
                Row(
                    modifier = Modifier
                        .fillMaxWidth()
                        .background(c.recessed, RectangleShape)
                        .border(1.dp, c.border, RectangleShape)
                        .padding(horizontal = 8.dp, vertical = 5.dp),
                    horizontalArrangement = Arrangement.SpaceBetween,
                    verticalAlignment = Alignment.CenterVertically,
                ) {
                    Text(
                        text = "DEST: $downloadDestLabel",
                        fontFamily = FontFamily.Monospace,
                        fontSize = 9.sp,
                        fontWeight = FontWeight.Bold,
                        color = c.ink,
                    )
                    BraunLed(color = if (hasAllFilesAccess) c.green else c.amber, size = 5.dp)
                }
                Text(
                    text = "1. Open the repo and download 3 files for one tier:\n" +
                        "   yue2-vae-f16.gguf + yue2-ar-<tier>.gguf + yue2-nar-<tier>.gguf\n" +
                        "2. Place them inside Download/skipday_yue2/ on your device.\n" +
                        "3. Tap Refresh in the top bar to detect them.",
                    fontFamily = FontFamily.Monospace,
                    fontSize = 10.sp,
                    lineHeight = 15.sp,
                    color = c.inkMuted,
                )
                BraunButton(
                    text = "OPEN HUGGING FACE REPO",
                    icon = Icons.AutoMirrored.Rounded.OpenInNew,
                    onClick = {
                        context.startActivity(Intent(Intent.ACTION_VIEW, Uri.parse(ModelCatalog.HF_REPO_URL)))
                    },
                    modifier = Modifier.fillMaxWidth(),
                    containerColor = c.ink,
                    outlined = true,
                    compact = true,
                )
                Text(
                    text = "WEIGHTS: m-a-p/YuE2-3B & YuE2-Vae · CC BY-NC 4.0 (NON-COMMERCIAL)",
                    fontFamily = FontFamily.Monospace,
                    fontSize = 9.sp,
                    color = c.inkMuted.copy(alpha = 0.75f),
                )
            }

            Spacer(Modifier.height(6.dp))
        }
    }
}
