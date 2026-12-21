package io.skipday.yue2.ui.screens

import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.itemsIndexed
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.rounded.*
import androidx.compose.material3.Icon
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
import io.skipday.yue2.ui.components.BraunEqVisualizer
import io.skipday.yue2.ui.components.formatTimecode
import io.skipday.yue2.ui.theme.*
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

@Composable
fun LibraryScreen(
    vm: YuE2ViewModel,
    onOpenFullPlayer: () -> Unit,
) {
    val c = BraunTheme.colors
    val tracks by vm.tracks.collectAsState()
    val playerState by vm.playerState.collectAsState()
    val dateFmt = remember { SimpleDateFormat("MMM dd HH:mm", Locale.getDefault()) }

    Column(
        modifier = Modifier
            .fillMaxSize()
            .background(c.canvas),
    ) {
        BraunScreenHeader(
            code = "YUE2-3B // DECK 03",
            title = "TAPE LIBRARY",
            subtitle = "LOCAL 48 KHZ STEREO ARCHIVE",
            trailing = {
                BraunTagBadge(
                    text = "%02d TRACKS".format(tracks.size),
                    bg = c.displayBg,
                    fg = c.displayInk,
                    border = c.displayBorder,
                )
            },
        )

        if (tracks.isEmpty()) {
            Box(
                modifier = Modifier.fillMaxSize().padding(24.dp),
                contentAlignment = Alignment.Center,
            ) {
                Column(
                    modifier = Modifier
                        .background(c.surface, RectangleShape)
                        .border(1.dp, c.border, RectangleShape)
                        .padding(horizontal = 24.dp, vertical = 20.dp),
                    horizontalAlignment = Alignment.CenterHorizontally,
                    verticalArrangement = Arrangement.spacedBy(8.dp),
                ) {
                    Icon(Icons.Rounded.MusicNote, null, tint = c.inkMuted, modifier = Modifier.size(32.dp))
                    Text(
                        text = "NO RECORDINGS",
                        fontFamily = FontFamily.Monospace,
                        fontSize = 12.sp,
                        fontWeight = FontWeight.Bold,
                        letterSpacing = 1.sp,
                        color = c.ink,
                    )
                    Text(
                        text = "Generate your first track in DECK 01 // STUDIO.",
                        fontFamily = FontFamily.Monospace,
                        fontSize = 10.sp,
                        color = c.inkMuted,
                    )
                }
            }
        } else {
            LazyColumn(
                modifier = Modifier.fillMaxSize(),
                contentPadding = PaddingValues(10.dp),
                verticalArrangement = Arrangement.spacedBy(8.dp),
            ) {
                itemsIndexed(tracks, key = { _, t -> t.id }) { idx, track ->
                    val isCurrent = playerState.trackId == track.id
                    val isPlaying = isCurrent && playerState.isPlaying

                    Column(
                        modifier = Modifier
                            .fillMaxWidth()
                            .background(c.surface, RectangleShape)
                            .border(1.dp, if (isCurrent) c.orange else c.border, RectangleShape),
                    ) {
                        Row(
                            modifier = Modifier
                                .fillMaxWidth()
                                .clickable {
                                    if (isCurrent) {
                                        onOpenFullPlayer()
                                    } else {
                                        vm.playTrack(track)
                                    }
                                }
                                .padding(10.dp),
                            verticalAlignment = Alignment.CenterVertically,
                            horizontalArrangement = Arrangement.spacedBy(10.dp),
                        ) {
                            Box(
                                modifier = Modifier
                                    .size(42.dp)
                                    .background(if (isPlaying) c.orange else c.ink, RectangleShape)
                                    .clickable { vm.playTrack(track) },
                                contentAlignment = Alignment.Center,
                            ) {
                                Icon(
                                    imageVector = if (isPlaying) Icons.Rounded.Pause else Icons.Rounded.PlayArrow,
                                    contentDescription = if (isPlaying) "Pause" else "Play",
                                    tint = if (isPlaying) c.onAccent else c.onInk,
                                    modifier = Modifier.size(22.dp),
                                )
                            }

                            Column(Modifier.weight(1f), verticalArrangement = Arrangement.spacedBy(2.dp)) {
                                Row(
                                    verticalAlignment = Alignment.CenterVertically,
                                    horizontalArrangement = Arrangement.spacedBy(6.dp),
                                ) {
                                    Text(
                                        text = "%02d".format(idx + 1),
                                        fontFamily = FontFamily.Monospace,
                                        fontSize = 10.sp,
                                        fontWeight = FontWeight.Bold,
                                        color = c.orange,
                                    )
                                    Text(
                                        text = track.title,
                                        modifier = Modifier.weight(1f, fill = false),
                                        fontSize = 13.sp,
                                        fontWeight = FontWeight.Bold,
                                        color = c.ink,
                                        maxLines = 1,
                                        overflow = TextOverflow.Ellipsis,
                                    )
                                    if (isCurrent) {
                                        Box(
                                            modifier = Modifier
                                                .background(c.displayBg, RectangleShape)
                                                .padding(horizontal = 4.dp, vertical = 2.dp),
                                        ) {
                                            BraunEqVisualizer(
                                                isPlaying = isPlaying,
                                                barCount = 4,
                                                height = 10.dp,
                                                barWidth = 2.dp,
                                                barGap = 1.5.dp,
                                            )
                                        }
                                    }
                                }
                                Text(
                                    text = "%.1fS  ·  %s  ·  %s".format(
                                        track.durationSec,
                                        track.tierId.uppercase().ifEmpty { "GGUF" },
                                        dateFmt.format(Date(track.createdAtMs)).uppercase(),
                                    ),
                                    fontFamily = FontFamily.Monospace,
                                    fontSize = 9.sp,
                                    color = c.inkMuted,
                                    maxLines = 1,
                                    overflow = TextOverflow.Ellipsis,
                                )
                            }

                            Row(horizontalArrangement = Arrangement.spacedBy(4.dp)) {
                                if (isCurrent) {
                                    BraunIconKey(
                                        icon = Icons.Rounded.OpenInFull,
                                        contentDescription = "Open full player",
                                        onClick = onOpenFullPlayer,
                                        fg = c.orange,
                                        border = c.orange,
                                    )
                                }
                                BraunIconKey(
                                    icon = Icons.Rounded.Share,
                                    contentDescription = "Share WAV",
                                    onClick = { vm.shareTrack(track) },
                                )
                                BraunIconKey(
                                    icon = Icons.Rounded.DeleteOutline,
                                    contentDescription = "Delete",
                                    onClick = { vm.deleteTrack(track) },
                                    fg = c.red,
                                    border = c.red.copy(alpha = 0.5f),
                                )
                            }
                        }

                        if (isCurrent && playerState.durationMs > 0) {
                            Column(
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .background(c.displayBg)
                                    .padding(horizontal = 10.dp, vertical = 6.dp),
                                verticalArrangement = Arrangement.spacedBy(2.dp),
                            ) {
                                BraunLinearFader(
                                    label = if (isPlaying) "PLAYING" else "PAUSED",
                                    valueText = "${formatTimecode(playerState.positionMs)} / ${formatTimecode(playerState.durationMs)}",
                                    value = playerState.positionMs.toFloat(),
                                    valueRange = 0f..playerState.durationMs.toFloat(),
                                    onValueChange = { vm.seekTo(it.toInt()) },
                                    darkMode = true,
                                    tickCount = 7,
                                )
                            }
                        }

                        Box(Modifier.fillMaxWidth().height(1.dp).background(c.border))
                        Row(
                            modifier = Modifier
                                .fillMaxWidth()
                                .background(c.recessed)
                                .padding(horizontal = 10.dp, vertical = 4.dp),
                            horizontalArrangement = Arrangement.SpaceBetween,
                            verticalAlignment = Alignment.CenterVertically,
                        ) {
                            Text(
                                text = track.backendSummary.uppercase(),
                                fontFamily = FontFamily.Monospace,
                                fontSize = 9.sp,
                                fontWeight = FontWeight.Bold,
                                color = c.green,
                                maxLines = 1,
                                overflow = TextOverflow.Ellipsis,
                            )
                            Text(
                                text = "RENDER %.1fS".format(track.generationTimeSec),
                                fontFamily = FontFamily.Monospace,
                                fontSize = 9.sp,
                                color = c.inkMuted,
                            )
                        }
                    }
                }
            }
        }
    }
}
