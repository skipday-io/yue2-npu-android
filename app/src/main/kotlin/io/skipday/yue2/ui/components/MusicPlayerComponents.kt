package io.skipday.yue2.ui.components

import androidx.compose.animation.AnimatedVisibility
import androidx.compose.animation.core.LinearEasing
import androidx.compose.animation.core.RepeatMode
import androidx.compose.animation.core.animateFloat
import androidx.compose.animation.core.animateFloatAsState
import androidx.compose.animation.core.infiniteRepeatable
import androidx.compose.animation.core.rememberInfiniteTransition
import androidx.compose.animation.core.tween
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.rounded.*
import androidx.compose.material3.Icon
import androidx.compose.material3.Text
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.RectangleShape
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import io.skipday.yue2.data.SavedTrack
import io.skipday.yue2.service.MusicPlayerState
import io.skipday.yue2.service.RepeatMode as PlayerRepeatMode
import io.skipday.yue2.ui.theme.*
import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.sin

fun formatTimecode(ms: Int): String {
    val totalSec = (ms / 1000).coerceAtLeast(0)
    return "%02d:%02d".format(totalSec / 60, totalSec % 60)
}

/**
 * Animated Braun LED multi-band equalizer bars.
 * Smoothly animates when playing and settles to a minimal baseline when paused.
 */
@Composable
fun BraunEqVisualizer(
    isPlaying: Boolean,
    modifier: Modifier = Modifier,
    barCount: Int = 5,
    height: Dp = 18.dp,
    barWidth: Dp = 3.dp,
    barGap: Dp = 2.dp,
) {
    val c = BraunTheme.colors
    val transition = rememberInfiniteTransition(label = "braun_eq")
    val phase by transition.animateFloat(
        initialValue = 0f,
        targetValue = (2.0 * PI).toFloat(),
        animationSpec = infiniteRepeatable(
            animation = tween(durationMillis = 1200, easing = LinearEasing),
            repeatMode = RepeatMode.Restart,
        ),
        label = "braun_eq_phase",
    )
    val energy by animateFloatAsState(
        targetValue = if (isPlaying) 1f else 0f,
        animationSpec = tween(durationMillis = 280),
        label = "braun_eq_energy",
    )

    val totalW = barWidth * barCount + barGap * (barCount - 1)
    Canvas(modifier = modifier.width(totalW).height(height)) {
        val bw = barWidth.toPx()
        val gap = barGap.toPx()
        val minFrac = 0.16f
        for (i in 0 until barCount) {
            val freq = 1.0f + (i % 3) * 0.55f
            val offset = i * 1.15f
            val wave = ((sin(phase * freq + offset) + cos(phase * (freq * 0.7f) - offset * 0.5f)) * 0.25f + 0.5f)
                .coerceIn(0.12f, 1.0f)
            val frac = minFrac + (wave - minFrac) * energy
            val bh = size.height * frac
            val x = i * (bw + gap)
            val barColor = if (isPlaying && frac > 0.78f) c.orange else if (isPlaying) c.displayInk else c.displayMuted
            drawRect(
                color = barColor,
                topLeft = Offset(x, size.height - bh),
                size = Size(bw, bh),
            )
        }
    }
}

/**
 * Animated Braun TG-1000 / TP-1 inspired dual-reel tape transport deck.
 * Smoothly rotates both tape reels when playing and holds angle when paused.
 */
@Composable
fun BraunTapeReelDeck(
    isPlaying: Boolean,
    progress: Float,
    modifier: Modifier = Modifier,
) {
    val c = BraunTheme.colors
    var angleDeg by remember { mutableFloatStateOf(0f) }

    LaunchedEffect(isPlaying) {
        if (!isPlaying) return@LaunchedEffect
        var lastFrameNs = withFrameNanos { it }
        while (true) {
            val nowNs = withFrameNanos { it }
            val dtSec = ((nowNs - lastFrameNs) / 1_000_000_000f).coerceIn(0f, 0.1f)
            lastFrameNs = nowNs
            angleDeg = (angleDeg + dtSec * 84f) % 360f
        }
    }

    Box(
        modifier = modifier
            .fillMaxWidth()
            .height(176.dp)
            .background(c.displayBg, RectangleShape)
            .border(1.dp, c.displayBorder, RectangleShape)
            .padding(12.dp),
    ) {
        Canvas(modifier = Modifier.fillMaxSize()) {
            val w = size.width
            val h = size.height
            val centerY = h * 0.50f
            val leftX = w * 0.27f
            val rightX = w * 0.73f
            val outerR = (minOf(w * 0.22f, h * 0.43f)).coerceAtLeast(36.dp.toPx())
            val hubR = outerR * 0.34f
            val clampedProg = progress.coerceIn(0f, 1f)

            // Tape pack radii shift smoothly from supply (left) to take-up (right)
            val leftTapeR = hubR + (outerR * 0.88f - hubR) * (1f - clampedProg * 0.55f)
            val rightTapeR = hubR + (outerR * 0.88f - hubR) * (0.35f + clampedProg * 0.55f)

            // Tape path bridge & tension rollers
            val rollerY = h * 0.86f
            val leftRollerX = leftX + outerR * 0.42f
            val rightRollerX = rightX - outerR * 0.42f
            drawLine(
                color = c.displayMuted.copy(alpha = 0.65f),
                start = Offset(leftX, centerY + leftTapeR),
                end = Offset(leftRollerX, rollerY),
                strokeWidth = 1.5.dp.toPx(),
            )
            drawLine(
                color = c.orange.copy(alpha = if (isPlaying) 0.9f else 0.4f),
                start = Offset(leftRollerX, rollerY),
                end = Offset(rightRollerX, rollerY),
                strokeWidth = 2.dp.toPx(),
            )
            drawLine(
                color = c.displayMuted.copy(alpha = 0.65f),
                start = Offset(rightRollerX, rollerY),
                end = Offset(rightX, centerY + rightTapeR),
                strokeWidth = 1.5.dp.toPx(),
            )

            // Precision magnetic head block in center
            val headW = 28.dp.toPx()
            val headH = 12.dp.toPx()
            drawRect(
                color = c.displaySurface,
                topLeft = Offset(w / 2f - headW / 2f, rollerY - headH / 2f),
                size = Size(headW, headH),
            )
            drawRect(
                color = c.displayBorder,
                topLeft = Offset(w / 2f - headW / 2f, rollerY - headH / 2f),
                size = Size(headW, headH),
                style = Stroke(width = 1.dp.toPx()),
            )
            drawCircle(
                color = if (isPlaying) c.orange else c.displayMuted,
                radius = 2.5.dp.toPx(),
                center = Offset(w / 2f, rollerY),
            )

            // Guide rollers
            drawCircle(color = c.displayInk, radius = 3.5.dp.toPx(), center = Offset(leftRollerX, rollerY))
            drawCircle(color = c.displayInk, radius = 3.5.dp.toPx(), center = Offset(rightRollerX, rollerY))

            fun drawReel(cx: Float, tapeR: Float, rotDeg: Float) {
                val center = Offset(cx, centerY)
                // Tape pack
                drawCircle(color = c.displaySurface, radius = tapeR, center = center)
                drawCircle(
                    color = c.displayBorder,
                    radius = tapeR,
                    center = center,
                    style = Stroke(width = 1.dp.toPx()),
                )
                // Outer aluminum flange
                drawCircle(
                    color = c.displayInk.copy(alpha = 0.85f),
                    radius = outerR,
                    center = center,
                    style = Stroke(width = 2.dp.toPx()),
                )
                // 3 precision spokes rotating smoothly
                for (k in 0 until 3) {
                    val rad = Math.toRadians((rotDeg + k * 120f).toDouble())
                    val innerPt = Offset(
                        cx + (hubR * 1.12f) * cos(rad).toFloat(),
                        centerY + (hubR * 1.12f) * sin(rad).toFloat(),
                    )
                    val outerPt = Offset(
                        cx + (outerR * 0.92f) * cos(rad).toFloat(),
                        centerY + (outerR * 0.92f) * sin(rad).toFloat(),
                    )
                    drawLine(
                        color = if (k == 0) c.orange else c.displayMuted,
                        start = innerPt,
                        end = outerPt,
                        strokeWidth = if (k == 0) 2.5.dp.toPx() else 1.5.dp.toPx(),
                    )
                }
                // Center hub
                drawCircle(color = c.displayBg, radius = hubR, center = center)
                drawCircle(
                    color = c.displayInk,
                    radius = hubR,
                    center = center,
                    style = Stroke(width = 1.5.dp.toPx()),
                )
                // Spindle core
                drawCircle(
                    color = if (isPlaying) c.orange else c.displayMuted,
                    radius = hubR * 0.38f,
                    center = center,
                )
            }

            drawReel(leftX, leftTapeR, angleDeg)
            drawReel(rightX, rightTapeR, angleDeg * 1.12f + 40f)
        }

        // Top-left & top-right technical deck markings
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .align(Alignment.TopCenter),
            horizontalArrangement = Arrangement.SpaceBetween,
            verticalAlignment = Alignment.CenterVertically,
        ) {
            Row(
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(5.dp),
            ) {
                BraunLed(color = if (isPlaying) c.orange else c.displayMuted, size = 5.dp)
                Text(
                    text = if (isPlaying) "TRANSPORT ACTIVE" else "STANDBY",
                    fontFamily = FontFamily.Monospace,
                    fontSize = 8.sp,
                    fontWeight = FontWeight.Bold,
                    letterSpacing = 0.8.sp,
                    color = if (isPlaying) c.orange else c.displayMuted,
                )
            }
            Text(
                text = "48 KHZ · 2CH",
                fontFamily = FontFamily.Monospace,
                fontSize = 8.sp,
                color = c.displayMuted,
            )
        }
    }
}

/**
 * Persistent Braun Mini Player placed in Scaffold bottomBar directly above the tab bar.
 * Because it lives inside Scaffold's bottomBar, all screen content automatically shifts above it
 * and nothing is ever covered.
 */
@Composable
fun MiniPlayerBar(
    playerState: MusicPlayerState,
    onExpand: () -> Unit,
    onTogglePlay: () -> Unit,
    onPrev: () -> Unit,
    onNext: () -> Unit,
    onClose: () -> Unit,
) {
    val c = BraunTheme.colors
    val track = playerState.currentTrack ?: return

    Column(
        modifier = Modifier
            .fillMaxWidth()
            .background(c.displayBg),
    ) {
        // Live song progress hairline at top of mini player
        BraunProgressBar(
            progress = playerState.progress,
            height = 3.dp,
            trackColor = c.displaySurface,
            fillColor = c.orange,
        )
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .clickable(onClick = onExpand)
                .padding(horizontal = 10.dp, vertical = 7.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(8.dp),
        ) {
            // Animated EQ badge
            Box(
                modifier = Modifier
                    .size(34.dp)
                    .background(c.displaySurface, RectangleShape)
                    .border(1.dp, if (playerState.isPlaying) c.orange else c.displayBorder, RectangleShape),
                contentAlignment = Alignment.Center,
            ) {
                BraunEqVisualizer(
                    isPlaying = playerState.isPlaying,
                    barCount = 4,
                    height = 16.dp,
                    barWidth = 3.dp,
                    barGap = 2.dp,
                )
            }

            // Title & live timecode
            Column(
                modifier = Modifier.weight(1f),
                verticalArrangement = Arrangement.spacedBy(1.dp),
            ) {
                Text(
                    text = track.title,
                    fontSize = 12.sp,
                    fontWeight = FontWeight.Bold,
                    color = c.displayInk,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis,
                )
                Row(
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(6.dp),
                ) {
                    Text(
                        text = "${formatTimecode(playerState.positionMs)} / ${formatTimecode(playerState.durationMs)}",
                        fontFamily = FontFamily.Monospace,
                        fontSize = 9.sp,
                        fontWeight = FontWeight.Bold,
                        color = c.orange,
                    )
                    Text(
                        text = "· TAP FOR DECK",
                        fontFamily = FontFamily.Monospace,
                        fontSize = 8.sp,
                        color = c.displayMuted,
                        maxLines = 1,
                    )
                }
            }

            // Transport keys
            Row(
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(4.dp),
            ) {
                BraunIconKey(
                    icon = Icons.Rounded.SkipPrevious,
                    contentDescription = "Previous",
                    onClick = onPrev,
                    bg = c.displaySurface,
                    fg = c.displayInk,
                    border = c.displayBorder,
                    size = 30.dp,
                )
                BraunIconKey(
                    icon = if (playerState.isPlaying) Icons.Rounded.Pause else Icons.Rounded.PlayArrow,
                    contentDescription = if (playerState.isPlaying) "Pause" else "Play",
                    onClick = onTogglePlay,
                    bg = if (playerState.isPlaying) c.orange else c.displayInk,
                    fg = if (playerState.isPlaying) c.onAccent else c.displayBg,
                    border = if (playerState.isPlaying) c.orange else c.displayInk,
                    size = 32.dp,
                )
                BraunIconKey(
                    icon = Icons.Rounded.SkipNext,
                    contentDescription = "Next",
                    onClick = onNext,
                    bg = c.displaySurface,
                    fg = c.displayInk,
                    border = c.displayBorder,
                    size = 30.dp,
                )
                BraunIconKey(
                    icon = Icons.Rounded.Close,
                    contentDescription = "Stop player",
                    onClick = onClose,
                    bg = c.displayBg,
                    fg = c.displayMuted,
                    border = c.displayBorder,
                    size = 28.dp,
                )
            }
        }
    }
}

/**
 * Full-screen Braun Tape Deck Music Player modal overlay.
 */
@Composable
fun FullPlayerModal(
    playerState: MusicPlayerState,
    onDismiss: () -> Unit,
    onTogglePlay: () -> Unit,
    onSeek: (Int) -> Unit,
    onPrev: () -> Unit,
    onNext: () -> Unit,
    onCycleRepeat: () -> Unit,
    onToggleShuffle: () -> Unit,
    onShare: (SavedTrack) -> Unit,
) {
    val c = BraunTheme.colors
    val track = playerState.currentTrack ?: return
    var showLyrics by remember(track.id) { mutableStateOf(track.lyrics.isNotBlank()) }

    Column(
        modifier = Modifier
            .fillMaxSize()
            .background(c.canvas)
            .statusBarsPadding()
            .navigationBarsPadding(),
    ) {
        // Header bar
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .background(c.surface)
                .padding(horizontal = 12.dp, vertical = 10.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.SpaceBetween,
        ) {
            Row(
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(8.dp),
            ) {
                BraunIconKey(
                    icon = Icons.Rounded.KeyboardArrowDown,
                    contentDescription = "Collapse player",
                    onClick = onDismiss,
                    size = 32.dp,
                )
                Column {
                    Text(
                        text = "NOW PLAYING // DECK 03",
                        fontFamily = FontFamily.Monospace,
                        fontSize = 9.sp,
                        fontWeight = FontWeight.Bold,
                        letterSpacing = 1.sp,
                        color = c.orange,
                    )
                    Text(
                        text = if (playerState.queue.isNotEmpty()) {
                            "TRACK %02d OF %02d".format(playerState.currentIndex + 1, playerState.queue.size)
                        } else {
                            "LOCAL MASTER"
                        },
                        fontFamily = FontFamily.Monospace,
                        fontSize = 10.sp,
                        color = c.inkMuted,
                    )
                }
            }
            Row(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                BraunIconKey(
                    icon = Icons.Rounded.Share,
                    contentDescription = "Share track",
                    onClick = { onShare(track) },
                    size = 32.dp,
                )
            }
        }
        Box(Modifier.fillMaxWidth().height(1.dp).background(c.borderStrong))

        Column(
            modifier = Modifier
                .fillMaxSize()
                .verticalScroll(rememberScrollState())
                .padding(12.dp),
            verticalArrangement = Arrangement.spacedBy(12.dp),
        ) {
            // Animated Dual-Reel Tape Deck
            BraunTapeReelDeck(
                isPlaying = playerState.isPlaying,
                progress = playerState.progress,
            )

            // Track Metadata & Live EQ Visualizer
            Column(
                modifier = Modifier
                    .fillMaxWidth()
                    .background(c.surface, RectangleShape)
                    .border(1.dp, c.border, RectangleShape)
                    .padding(12.dp),
                verticalArrangement = Arrangement.spacedBy(6.dp),
            ) {
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.SpaceBetween,
                    verticalAlignment = Alignment.CenterVertically,
                ) {
                    Text(
                        text = track.title,
                        modifier = Modifier.weight(1f),
                        fontSize = 17.sp,
                        fontWeight = FontWeight.Bold,
                        color = c.ink,
                        maxLines = 2,
                        overflow = TextOverflow.Ellipsis,
                    )
                    Spacer(Modifier.width(10.dp))
                    Box(
                        modifier = Modifier
                            .background(c.displayBg, RectangleShape)
                            .border(1.dp, c.displayBorder, RectangleShape)
                            .padding(horizontal = 8.dp, vertical = 6.dp),
                    ) {
                        BraunEqVisualizer(
                            isPlaying = playerState.isPlaying,
                            barCount = 7,
                            height = 20.dp,
                            barWidth = 3.dp,
                            barGap = 2.dp,
                        )
                    }
                }
                if (track.style.isNotBlank()) {
                    Text(
                        text = track.style,
                        fontFamily = FontFamily.Monospace,
                        fontSize = 10.sp,
                        lineHeight = 14.sp,
                        color = c.inkMuted,
                    )
                }
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.spacedBy(6.dp),
                ) {
                    if (track.tierId.isNotBlank()) {
                        BraunTagBadge(text = track.tierId.uppercase())
                    }
                    if (track.backendSummary.isNotBlank()) {
                        BraunTagBadge(
                            text = track.backendSummary.uppercase(),
                            fg = c.green,
                        )
                    }
                }
            }

            // Seekbar & Transport Controls Bay
            Column(
                modifier = Modifier
                    .fillMaxWidth()
                    .background(c.displayBg, RectangleShape)
                    .border(1.dp, c.displayBorder, RectangleShape)
                    .padding(12.dp),
                verticalArrangement = Arrangement.spacedBy(12.dp),
            ) {
                BraunLinearFader(
                    label = "TIMECODE",
                    valueText = "${formatTimecode(playerState.positionMs)} / ${formatTimecode(playerState.durationMs)}",
                    value = playerState.positionMs.toFloat(),
                    valueRange = 0f..playerState.durationMs.coerceAtLeast(1).toFloat(),
                    onValueChange = { onSeek(it.toInt()) },
                    darkMode = true,
                    tickCount = 9,
                )

                // Primary transport row
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.SpaceBetween,
                    verticalAlignment = Alignment.CenterVertically,
                ) {
                    // Shuffle
                    BraunIconKey(
                        icon = Icons.Rounded.Shuffle,
                        contentDescription = "Shuffle",
                        onClick = onToggleShuffle,
                        bg = if (playerState.shuffleEnabled) c.orange else c.displaySurface,
                        fg = if (playerState.shuffleEnabled) c.onAccent else c.displayMuted,
                        border = if (playerState.shuffleEnabled) c.orange else c.displayBorder,
                        size = 38.dp,
                    )
                    // Prev
                    BraunIconKey(
                        icon = Icons.Rounded.SkipPrevious,
                        contentDescription = "Previous",
                        onClick = onPrev,
                        bg = c.displaySurface,
                        fg = c.displayInk,
                        border = c.displayBorder,
                        size = 44.dp,
                    )
                    // Play / Pause main key
                    Box(
                        modifier = Modifier
                            .size(56.dp)
                            .background(if (playerState.isPlaying) c.orange else c.displayInk, RectangleShape)
                            .border(1.dp, if (playerState.isPlaying) c.orange else c.displayInk, RectangleShape)
                            .clickable(onClick = onTogglePlay),
                        contentAlignment = Alignment.Center,
                    ) {
                        Icon(
                            imageVector = if (playerState.isPlaying) Icons.Rounded.Pause else Icons.Rounded.PlayArrow,
                            contentDescription = if (playerState.isPlaying) "Pause" else "Play",
                            tint = if (playerState.isPlaying) c.onAccent else c.displayBg,
                            modifier = Modifier.size(30.dp),
                        )
                    }
                    // Next
                    BraunIconKey(
                        icon = Icons.Rounded.SkipNext,
                        contentDescription = "Next",
                        onClick = onNext,
                        bg = c.displaySurface,
                        fg = c.displayInk,
                        border = c.displayBorder,
                        size = 44.dp,
                    )
                    // Repeat
                    val repeatIcon = when (playerState.repeatMode) {
                        PlayerRepeatMode.ONE -> Icons.Rounded.RepeatOne
                        else -> Icons.Rounded.Repeat
                    }
                    val repeatActive = playerState.repeatMode != PlayerRepeatMode.OFF
                    BraunIconKey(
                        icon = repeatIcon,
                        contentDescription = "Repeat mode",
                        onClick = onCycleRepeat,
                        bg = if (repeatActive) c.orange else c.displaySurface,
                        fg = if (repeatActive) c.onAccent else c.displayMuted,
                        border = if (repeatActive) c.orange else c.displayBorder,
                        size = 38.dp,
                    )
                }
            }

            // Expandable Lyrics & ABC Score sheet
            if (track.lyrics.isNotBlank() || track.abc.isNotBlank()) {
                Column(
                    modifier = Modifier
                        .fillMaxWidth()
                        .background(c.surface, RectangleShape)
                        .border(1.dp, c.border, RectangleShape),
                ) {
                    Row(
                        modifier = Modifier
                            .fillMaxWidth()
                            .clickable { showLyrics = !showLyrics }
                            .padding(horizontal = 10.dp, vertical = 9.dp),
                        horizontalArrangement = Arrangement.SpaceBetween,
                        verticalAlignment = Alignment.CenterVertically,
                    ) {
                        Text(
                            text = "LYRICS & SCORE NOTES",
                            fontFamily = FontFamily.Monospace,
                            fontSize = 10.sp,
                            fontWeight = FontWeight.Bold,
                            letterSpacing = 0.8.sp,
                            color = c.ink,
                        )
                        Text(
                            text = if (showLyrics) "HIDE [-]" else "SHOW [+]",
                            fontFamily = FontFamily.Monospace,
                            fontSize = 9.sp,
                            fontWeight = FontWeight.Bold,
                            color = c.orange,
                        )
                    }
                    AnimatedVisibility(visible = showLyrics) {
                        Column(
                            modifier = Modifier
                                .fillMaxWidth()
                                .background(c.recessed)
                                .padding(10.dp),
                            verticalArrangement = Arrangement.spacedBy(8.dp),
                        ) {
                            if (track.lyrics.isNotBlank()) {
                                Text(
                                    text = track.lyrics,
                                    fontFamily = FontFamily.Monospace,
                                    fontSize = 11.sp,
                                    lineHeight = 16.sp,
                                    color = c.ink,
                                )
                            }
                            if (track.abc.isNotBlank()) {
                                Box(Modifier.fillMaxWidth().height(1.dp).background(c.border))
                                Text(
                                    text = "ABC SCORE:\n${track.abc}",
                                    fontFamily = FontFamily.Monospace,
                                    fontSize = 10.sp,
                                    lineHeight = 14.sp,
                                    color = c.inkMuted,
                                )
                            }
                        }
                    }
                }
            }
        }
    }
}
