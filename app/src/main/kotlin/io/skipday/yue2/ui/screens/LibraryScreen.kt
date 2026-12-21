package io.skipday.yue2.ui.screens

import androidx.compose.foundation.layout.*
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.shape.RoundedCornerShape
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
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

@Composable
fun LibraryScreen(vm: YuE2ViewModel) {
    val tracks by vm.tracks.collectAsState()
    val playerState by vm.player.state.collectAsState()
    val dateFmt = remember { SimpleDateFormat("MMM d, HH:mm", Locale.getDefault()) }

    Column(
        modifier = Modifier.fillMaxSize().padding(horizontal = 16.dp, vertical = 12.dp),
        verticalArrangement = Arrangement.spacedBy(12.dp),
    ) {
        Text("Library", style = MaterialTheme.typography.headlineSmall, fontWeight = FontWeight.Bold)

        if (tracks.isEmpty()) {
            Box(Modifier.fillMaxSize(), contentAlignment = Alignment.Center) {
                Column(horizontalAlignment = Alignment.CenterHorizontally, verticalArrangement = Arrangement.spacedBy(8.dp)) {
                    Icon(Icons.Rounded.MusicNote, null, tint = TextSecondary, modifier = Modifier.size(48.dp))
                    Text("No tracks yet", color = TextSecondary)
                    Text("Generate your first song in the Studio tab", style = MaterialTheme.typography.bodySmall, color = TextSecondary)
                }
            }
        } else {
            LazyColumn(verticalArrangement = Arrangement.spacedBy(10.dp)) {
                items(tracks, key = { it.id }) { track ->
                    val isCurrent = playerState.trackId == track.id
                    val isPlaying = isCurrent && playerState.isPlaying

                    Card(
                        colors = CardDefaults.cardColors(containerColor = if (isCurrent) SurfaceElevated else SurfaceDark),
                        shape = RoundedCornerShape(16.dp),
                    ) {
                        Column(Modifier.padding(14.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                            Row(
                                modifier = Modifier.fillMaxWidth(),
                                verticalAlignment = Alignment.CenterVertically,
                                horizontalArrangement = Arrangement.spacedBy(10.dp),
                            ) {
                                FilledIconButton(onClick = { vm.player.togglePlay(track.id, track.wavPath) }) {
                                    Icon(if (isPlaying) Icons.Rounded.Pause else Icons.Rounded.PlayArrow, contentDescription = null)
                                }
                                Column(Modifier.weight(1f)) {
                                    Text(track.title, fontWeight = FontWeight.SemiBold, maxLines = 1)
                                    Text(
                                        "%.1fs • %s • %s".format(
                                            track.durationSec,
                                            track.tierId.ifEmpty { "GGUF" },
                                            dateFmt.format(Date(track.createdAtMs)),
                                        ),
                                        style = MaterialTheme.typography.bodySmall,
                                        color = TextSecondary,
                                    )
                                }
                                IconButton(onClick = { vm.shareTrack(track) }) {
                                    Icon(Icons.Rounded.Share, contentDescription = "Share WAV")
                                }
                                IconButton(onClick = { vm.deleteTrack(track) }) {
                                    Icon(Icons.Rounded.DeleteOutline, contentDescription = "Delete", tint = AccentCoral)
                                }
                            }

                            if (isCurrent && playerState.durationMs > 0) {
                                Slider(
                                    value = playerState.positionMs.toFloat(),
                                    onValueChange = { vm.player.seekTo(it.toInt()) },
                                    valueRange = 0f..playerState.durationMs.toFloat(),
                                )
                            }

                            Text(
                                "${track.backendSummary} • generated in %.1fs".format(track.generationTimeSec),
                                style = MaterialTheme.typography.labelSmall,
                                color = AccentTeal,
                            )
                        }
                    }
                }
            }
        }
    }
}
