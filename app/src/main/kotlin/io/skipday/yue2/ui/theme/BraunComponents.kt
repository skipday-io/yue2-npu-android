package io.skipday.yue2.ui.theme

import androidx.compose.animation.core.LinearEasing
import androidx.compose.animation.core.RepeatMode
import androidx.compose.animation.core.animateFloat
import androidx.compose.animation.core.infiniteRepeatable
import androidx.compose.animation.core.rememberInfiniteTransition
import androidx.compose.animation.core.tween
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.gestures.detectHorizontalDragGestures
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.interaction.MutableInteractionSource
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.text.BasicTextField
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.material3.Icon
import androidx.compose.material3.Text
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.focus.onFocusChanged
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.RectangleShape
import androidx.compose.ui.graphics.SolidColor
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.layout.onSizeChanged
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.input.KeyboardType
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import kotlin.math.roundToInt

@Composable
fun BraunScreenHeader(
    code: String,
    title: String,
    subtitle: String,
    trailing: @Composable RowScope.() -> Unit = {},
) {
    val c = BraunTheme.colors
    Column(
        modifier = Modifier
            .fillMaxWidth()
            .background(c.surface),
    ) {
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .padding(horizontal = 12.dp, vertical = 10.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.SpaceBetween,
        ) {
            Column(modifier = Modifier.weight(1f)) {
                Row(
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(6.dp),
                ) {
                    BraunLed(color = c.orange, size = 6.dp)
                    Text(
                        text = code,
                        fontFamily = FontFamily.Monospace,
                        fontSize = 10.sp,
                        fontWeight = FontWeight.Bold,
                        letterSpacing = 1.2.sp,
                        color = c.inkMuted,
                        maxLines = 1,
                    )
                }
                Spacer(Modifier.height(2.dp))
                Text(
                    text = title,
                    fontSize = 18.sp,
                    fontWeight = FontWeight.Bold,
                    letterSpacing = 0.6.sp,
                    color = c.ink,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis,
                )
                Text(
                    text = subtitle,
                    fontFamily = FontFamily.Monospace,
                    fontSize = 10.sp,
                    color = c.inkMuted,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis,
                )
            }
            Spacer(Modifier.width(8.dp))
            Row(
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(4.dp),
                content = trailing,
            )
        }
        Box(
            modifier = Modifier
                .fillMaxWidth()
                .height(1.dp)
                .background(c.borderStrong),
        )
    }
}

@Composable
fun BraunModule(
    index: String,
    title: String,
    modifier: Modifier = Modifier,
    trailing: @Composable RowScope.() -> Unit = {},
    borderColor: Color = BraunTheme.colors.border,
    headerBg: Color = BraunTheme.colors.surface,
    bodyBg: Color = BraunTheme.colors.surface,
    contentPadding: Dp = 10.dp,
    content: @Composable ColumnScope.() -> Unit,
) {
    val c = BraunTheme.colors
    Column(
        modifier = modifier
            .fillMaxWidth()
            .background(bodyBg, RectangleShape)
            .border(1.dp, borderColor, RectangleShape),
    ) {
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .background(headerBg)
                .padding(horizontal = 10.dp, vertical = 6.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.SpaceBetween,
        ) {
            Row(
                modifier = Modifier.weight(1f),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(6.dp),
            ) {
                Text(
                    text = index,
                    fontFamily = FontFamily.Monospace,
                    fontSize = 10.sp,
                    fontWeight = FontWeight.Bold,
                    color = c.orange,
                    maxLines = 1,
                )
                Text(
                    text = "//",
                    fontFamily = FontFamily.Monospace,
                    fontSize = 10.sp,
                    color = c.border,
                    maxLines = 1,
                )
                Text(
                    text = title,
                    fontFamily = FontFamily.Monospace,
                    fontSize = 10.sp,
                    fontWeight = FontWeight.Bold,
                    letterSpacing = 0.8.sp,
                    color = c.ink,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis,
                )
            }
            Row(
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(6.dp),
                content = trailing,
            )
        }
        Box(
            modifier = Modifier
                .fillMaxWidth()
                .height(1.dp)
                .background(c.border),
        )
        Column(
            modifier = Modifier
                .fillMaxWidth()
                .padding(contentPadding),
            verticalArrangement = Arrangement.spacedBy(8.dp),
            content = content,
        )
    }
}

@Composable
fun BraunLed(
    color: Color,
    size: Dp = 6.dp,
    modifier: Modifier = Modifier,
) {
    Box(
        modifier = modifier
            .size(size)
            .background(color, RectangleShape),
    )
}

@Composable
fun BraunTagBadge(
    text: String,
    bg: Color = BraunTheme.colors.recessed,
    fg: Color = BraunTheme.colors.ink,
    border: Color? = BraunTheme.colors.border,
    modifier: Modifier = Modifier,
) {
    val mod = if (border != null) {
        modifier.background(bg, RectangleShape).border(1.dp, border, RectangleShape)
    } else {
        modifier.background(bg, RectangleShape)
    }
    Text(
        text = text,
        modifier = mod.padding(horizontal = 5.dp, vertical = 2.dp),
        fontFamily = FontFamily.Monospace,
        fontSize = 9.sp,
        fontWeight = FontWeight.Bold,
        letterSpacing = 0.6.sp,
        color = fg,
        maxLines = 1,
        softWrap = false,
        overflow = TextOverflow.Ellipsis,
    )
}

@Composable
fun BraunMiniAction(
    text: String,
    onClick: () -> Unit,
    color: Color = BraunTheme.colors.inkMuted,
    enabled: Boolean = true,
) {
    val c = BraunTheme.colors
    Text(
        text = text,
        modifier = Modifier
            .clickable(enabled = enabled, onClick = onClick)
            .border(1.dp, if (enabled) c.border else c.border.copy(alpha = 0.5f), RectangleShape)
            .background(c.canvas, RectangleShape)
            .padding(horizontal = 6.dp, vertical = 2.dp),
        fontFamily = FontFamily.Monospace,
        fontSize = 9.sp,
        fontWeight = FontWeight.Bold,
        letterSpacing = 0.6.sp,
        color = if (enabled) color else c.inkMuted.copy(alpha = 0.45f),
        maxLines = 1,
        softWrap = false,
    )
}

@Composable
fun BraunSegmentedRow(
    options: List<String>,
    selectedIndex: Int,
    onSelect: (Int) -> Unit,
    modifier: Modifier = Modifier,
    subLabels: List<String>? = null,
    accentSelected: Color = BraunTheme.colors.orange,
) {
    val c = BraunTheme.colors
    Row(
        modifier = modifier
            .fillMaxWidth()
            .border(1.dp, c.borderStrong, RectangleShape)
            .height(IntrinsicSize.Min),
    ) {
        options.forEachIndexed { idx, label ->
            val selected = idx == selectedIndex
            if (idx > 0) {
                Box(
                    modifier = Modifier
                        .width(1.dp)
                        .fillMaxHeight()
                        .background(c.borderStrong),
                )
            }
            Box(
                modifier = Modifier
                    .weight(1f)
                    .fillMaxHeight()
                    .background(if (selected) c.ink else c.recessed)
                    .clickable { onSelect(idx) },
            ) {
                if (selected) {
                    Box(
                        modifier = Modifier
                            .fillMaxWidth()
                            .height(2.dp)
                            .align(Alignment.TopCenter)
                            .background(accentSelected),
                    )
                }
                Column(
                    modifier = Modifier
                        .fillMaxWidth()
                        .align(Alignment.Center)
                        .padding(horizontal = 4.dp, vertical = if (subLabels != null) 7.dp else 8.dp),
                    horizontalAlignment = Alignment.CenterHorizontally,
                ) {
                    Text(
                        text = label,
                        fontFamily = FontFamily.Monospace,
                        fontSize = 10.sp,
                        fontWeight = if (selected) FontWeight.Bold else FontWeight.SemiBold,
                        letterSpacing = 0.5.sp,
                        color = if (selected) c.onInk else c.ink,
                        maxLines = 1,
                        softWrap = false,
                        overflow = TextOverflow.Ellipsis,
                    )
                    if (subLabels != null && idx < subLabels.size) {
                        Text(
                            text = subLabels[idx],
                            fontFamily = FontFamily.Monospace,
                            fontSize = 8.sp,
                            color = if (selected) accentSelected else c.inkMuted,
                            maxLines = 1,
                            softWrap = false,
                            overflow = TextOverflow.Ellipsis,
                        )
                    }
                }
            }
        }
    }
}

@Composable
fun BraunChipStrip(
    items: List<String>,
    selectedItem: String?,
    onSelect: (String) -> Unit,
    modifier: Modifier = Modifier,
) {
    val c = BraunTheme.colors
    Row(
        modifier = modifier
            .fillMaxWidth()
            .horizontalScroll(rememberScrollState()),
        horizontalArrangement = Arrangement.spacedBy(4.dp),
    ) {
        items.forEach { item ->
            val selected = item == selectedItem
            Box(
                modifier = Modifier
                    .background(if (selected) c.ink else c.recessed, RectangleShape)
                    .border(
                        1.dp,
                        if (selected) c.ink else c.border,
                        RectangleShape,
                    )
                    .clickable { onSelect(item) }
                    .padding(horizontal = 8.dp, vertical = 5.dp),
            ) {
                Text(
                    text = item,
                    fontFamily = FontFamily.Monospace,
                    fontSize = 10.sp,
                    fontWeight = if (selected) FontWeight.Bold else FontWeight.Medium,
                    letterSpacing = 0.4.sp,
                    color = if (selected) c.onInk else c.ink,
                    maxLines = 1,
                    softWrap = false,
                )
            }
        }
    }
}

@Composable
fun BraunLinearFader(
    label: String,
    valueText: String,
    value: Float,
    valueRange: ClosedFloatingPointRange<Float>,
    onValueChange: (Float) -> Unit,
    modifier: Modifier = Modifier,
    steps: Int = 0,
    darkMode: Boolean = false,
    tickCount: Int = 9,
) {
    val c = BraunTheme.colors
    val span = (valueRange.endInclusive - valueRange.start).coerceAtLeast(1e-6f)
    val frac = ((value - valueRange.start) / span).coerceIn(0f, 1f)
    val currentValue by rememberUpdatedState(value)
    val currentOnChange by rememberUpdatedState(onValueChange)
    var trackWidthPx by remember { mutableIntStateOf(1) }

    fun snapAndEmit(rawFrac: Float) {
        val clamped = rawFrac.coerceIn(0f, 1f)
        val rawVal = valueRange.start + clamped * span
        val snapped = if (steps > 0) {
            val stepSize = span / (steps + 1).toFloat()
            val idx = ((rawVal - valueRange.start) / stepSize).roundToInt().coerceIn(0, steps + 1)
            valueRange.start + idx * stepSize
        } else {
            rawVal
        }
        if (snapped != currentValue) currentOnChange(snapped)
    }

    val labelColor = if (darkMode) c.displayMuted else c.inkMuted
    val valueColor = if (darkMode) c.displayInk else c.ink
    val railColor = if (darkMode) c.displaySurface else c.recessed
    val railBorder = if (darkMode) c.displayBorder else c.border
    val tickColor = if (darkMode) c.displayTick else c.border
    val thumbColor = if (darkMode) c.displayInk else c.ink
    val activeFill = c.orange

    Column(modifier = modifier.fillMaxWidth(), verticalArrangement = Arrangement.spacedBy(3.dp)) {
        if (label.isNotEmpty() || valueText.isNotEmpty()) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically,
            ) {
                Text(
                    text = label,
                    fontFamily = FontFamily.Monospace,
                    fontSize = 10.sp,
                    fontWeight = FontWeight.Bold,
                    letterSpacing = 0.6.sp,
                    color = labelColor,
                )
                Text(
                    text = valueText,
                    fontFamily = FontFamily.Monospace,
                    fontSize = 11.sp,
                    fontWeight = FontWeight.Bold,
                    color = valueColor,
                )
            }
        }
        Box(
            modifier = Modifier
                .fillMaxWidth()
                .height(26.dp)
                .onSizeChanged { trackWidthPx = it.width.coerceAtLeast(1) }
                .pointerInput(valueRange, steps) {
                    detectTapGestures { offset ->
                        snapAndEmit(offset.x / trackWidthPx.toFloat())
                    }
                }
                .pointerInput(valueRange, steps) {
                    detectHorizontalDragGestures { change, _ ->
                        change.consume()
                        snapAndEmit(change.position.x / trackWidthPx.toFloat())
                    }
                },
            contentAlignment = Alignment.Center,
        ) {
            Canvas(modifier = Modifier.fillMaxSize()) {
                val railH = 6.dp.toPx()
                val railY = (size.height - railH) / 2f
                val padX = 3.dp.toPx()
                val usableW = (size.width - padX * 2f).coerceAtLeast(1f)

                if (tickCount > 1) {
                    for (i in 0 until tickCount) {
                        val tx = padX + usableW * (i.toFloat() / (tickCount - 1).toFloat())
                        val isMajor = (i == 0 || i == tickCount - 1 || i == tickCount / 2)
                        drawLine(
                            color = tickColor,
                            start = Offset(tx, railY + railH + 2.dp.toPx()),
                            end = Offset(tx, railY + railH + (if (isMajor) 6.dp else 4.dp).toPx()),
                            strokeWidth = 1.dp.toPx(),
                        )
                    }
                }

                drawRect(
                    color = railColor,
                    topLeft = Offset(padX, railY),
                    size = Size(usableW, railH),
                )
                drawRect(
                    color = activeFill,
                    topLeft = Offset(padX, railY),
                    size = Size(usableW * frac, railH),
                )
                drawRect(
                    color = railBorder,
                    topLeft = Offset(padX, railY),
                    size = Size(usableW, railH),
                    style = Stroke(width = 1.dp.toPx()),
                )

                val thumbW = 6.dp.toPx()
                val thumbH = 18.dp.toPx()
                val thumbX = (padX + usableW * frac - thumbW / 2f).coerceIn(0f, size.width - thumbW)
                val thumbY = (size.height - thumbH) / 2f
                drawRect(
                    color = thumbColor,
                    topLeft = Offset(thumbX, thumbY),
                    size = Size(thumbW, thumbH),
                )
                drawLine(
                    color = activeFill,
                    start = Offset(thumbX + thumbW / 2f, thumbY + 3.dp.toPx()),
                    end = Offset(thumbX + thumbW / 2f, thumbY + thumbH - 3.dp.toPx()),
                    strokeWidth = 1.dp.toPx(),
                )
            }
        }
    }
}

@Composable
fun BraunRockerToggle(
    title: String,
    subtitle: String,
    checked: Boolean,
    onCheckedChange: (Boolean) -> Unit,
    modifier: Modifier = Modifier,
) {
    val c = BraunTheme.colors
    Row(
        modifier = modifier
            .fillMaxWidth()
            .clickable(
                interactionSource = remember { MutableInteractionSource() },
                indication = null,
            ) { onCheckedChange(!checked) },
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.SpaceBetween,
    ) {
        Column(modifier = Modifier.weight(1f)) {
            Text(
                text = title,
                fontFamily = FontFamily.Monospace,
                fontSize = 11.sp,
                fontWeight = FontWeight.Bold,
                color = c.ink,
                maxLines = 1,
                overflow = TextOverflow.Ellipsis,
            )
            if (subtitle.isNotBlank()) {
                Text(
                    text = subtitle,
                    fontSize = 10.sp,
                    color = c.inkMuted,
                )
            }
        }
        Spacer(Modifier.width(10.dp))
        Row(
            modifier = Modifier
                .width(74.dp)
                .height(26.dp)
                .border(1.dp, c.borderStrong, RectangleShape),
        ) {
            Box(
                modifier = Modifier
                    .weight(1f)
                    .fillMaxHeight()
                    .background(if (!checked) c.ink else c.recessed),
                contentAlignment = Alignment.Center,
            ) {
                Text(
                    "OFF",
                    fontFamily = FontFamily.Monospace,
                    fontSize = 9.sp,
                    fontWeight = FontWeight.Bold,
                    color = if (!checked) c.onInk else c.inkMuted,
                )
            }
            Box(
                modifier = Modifier
                    .width(1.dp)
                    .fillMaxHeight()
                    .background(c.borderStrong),
            )
            Box(
                modifier = Modifier
                    .weight(1f)
                    .fillMaxHeight()
                    .background(if (checked) c.orange else c.recessed),
                contentAlignment = Alignment.Center,
            ) {
                Text(
                    "ON",
                    fontFamily = FontFamily.Monospace,
                    fontSize = 9.sp,
                    fontWeight = FontWeight.Bold,
                    color = if (checked) c.onAccent else c.inkMuted,
                )
            }
        }
    }
}

@Composable
fun BraunTextField(
    value: String,
    onValueChange: (String) -> Unit,
    placeholder: String,
    modifier: Modifier = Modifier,
    label: String? = null,
    minLines: Int = 1,
    maxLines: Int = 1,
    singleLine: Boolean = false,
    mono: Boolean = false,
    keyboardType: KeyboardType = KeyboardType.Text,
) {
    val c = BraunTheme.colors
    var focused by remember { mutableStateOf(false) }

    Column(modifier = modifier.fillMaxWidth(), verticalArrangement = Arrangement.spacedBy(3.dp)) {
        if (label != null) {
            Text(
                text = label,
                fontFamily = FontFamily.Monospace,
                fontSize = 9.sp,
                fontWeight = FontWeight.Bold,
                letterSpacing = 0.6.sp,
                color = if (focused) c.ink else c.inkMuted,
            )
        }
        Box(
            modifier = Modifier
                .fillMaxWidth()
                .background(if (focused) c.surface else c.recessed, RectangleShape)
                .border(1.dp, if (focused) c.borderStrong else c.border, RectangleShape)
                .padding(horizontal = 9.dp, vertical = 8.dp),
        ) {
            if (value.isEmpty()) {
                Text(
                    text = placeholder,
                    fontFamily = if (mono) FontFamily.Monospace else FontFamily.SansSerif,
                    fontSize = if (mono) 11.sp else 12.sp,
                    color = c.inkMuted.copy(alpha = 0.65f),
                )
            }
            BasicTextField(
                value = value,
                onValueChange = onValueChange,
                modifier = Modifier
                    .fillMaxWidth()
                    .onFocusChanged { focused = it.isFocused },
                singleLine = singleLine,
                minLines = minLines,
                maxLines = maxLines,
                cursorBrush = SolidColor(c.orange),
                keyboardOptions = KeyboardOptions(keyboardType = keyboardType),
                textStyle = TextStyle(
                    fontFamily = if (mono) FontFamily.Monospace else FontFamily.SansSerif,
                    fontSize = if (mono) 11.sp else 12.sp,
                    lineHeight = if (mono) 16.sp else 17.sp,
                    color = c.ink,
                ),
            )
        }
    }
}

@Composable
fun BraunButton(
    text: String,
    onClick: () -> Unit,
    modifier: Modifier = Modifier,
    icon: ImageVector? = null,
    containerColor: Color = BraunTheme.colors.orange,
    contentColor: Color = BraunTheme.colors.onAccent,
    borderColor: Color? = null,
    enabled: Boolean = true,
    outlined: Boolean = false,
    compact: Boolean = false,
) {
    val c = BraunTheme.colors
    val resolvedContent = if (containerColor == c.ink && contentColor == c.onAccent) c.onInk else contentColor
    val bg = when {
        !enabled -> c.recessed
        outlined -> c.surface
        else -> containerColor
    }
    val fg = when {
        !enabled -> c.inkMuted.copy(alpha = 0.55f)
        outlined -> containerColor
        else -> resolvedContent
    }
    val border = borderColor ?: when {
        !enabled -> c.border
        outlined -> containerColor
        else -> c.ink.copy(alpha = 0.25f)
    }

    Row(
        modifier = modifier
            .height(if (compact) 34.dp else 46.dp)
            .background(bg, RectangleShape)
            .border(1.dp, border, RectangleShape)
            .clickable(enabled = enabled, onClick = onClick)
            .padding(horizontal = if (compact) 10.dp else 14.dp),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.Center,
    ) {
        if (icon != null) {
            Icon(
                imageVector = icon,
                contentDescription = null,
                tint = fg,
                modifier = Modifier.size(if (compact) 14.dp else 16.dp),
            )
            Spacer(Modifier.width(6.dp))
        }
        Text(
            text = text,
            fontFamily = FontFamily.Monospace,
            fontSize = if (compact) 10.sp else 12.sp,
            fontWeight = FontWeight.Bold,
            letterSpacing = if (compact) 0.6.sp else 1.sp,
            color = fg,
            maxLines = 1,
            softWrap = false,
            overflow = TextOverflow.Ellipsis,
        )
    }
}

@Composable
fun BraunIconKey(
    icon: ImageVector,
    contentDescription: String,
    onClick: () -> Unit,
    modifier: Modifier = Modifier,
    bg: Color = BraunTheme.colors.canvas,
    fg: Color = BraunTheme.colors.ink,
    border: Color = BraunTheme.colors.border,
    size: Dp = 32.dp,
) {
    Box(
        modifier = modifier
            .size(size)
            .background(bg, RectangleShape)
            .border(1.dp, border, RectangleShape)
            .clickable(onClick = onClick),
        contentAlignment = Alignment.Center,
    ) {
        Icon(
            imageVector = icon,
            contentDescription = contentDescription,
            tint = fg,
            modifier = Modifier.size(16.dp),
        )
    }
}

@Composable
fun BraunProgressBar(
    progress: Float?,
    modifier: Modifier = Modifier,
    height: Dp = 6.dp,
    trackColor: Color = BraunTheme.colors.displaySurface,
    fillColor: Color = BraunTheme.colors.orange,
    borderColor: Color? = null,
) {
    val barMod = modifier
        .fillMaxWidth()
        .height(height)
        .clip(RectangleShape)
        .background(trackColor, RectangleShape)
        .let { if (borderColor != null) it.border(1.dp, borderColor, RectangleShape) else it }

    if (progress != null) {
        val clamped = progress.coerceIn(0f, 1f)
        Box(barMod) {
            Box(
                modifier = Modifier
                    .fillMaxWidth(clamped)
                    .fillMaxHeight()
                    .background(fillColor, RectangleShape),
            )
        }
    } else {
        val transition = rememberInfiniteTransition(label = "braun_prog")
        val offset by transition.animateFloat(
            initialValue = 0f,
            targetValue = 1f,
            animationSpec = infiniteRepeatable(
                animation = tween(durationMillis = 1100, easing = LinearEasing),
                repeatMode = RepeatMode.Restart,
            ),
            label = "braun_prog_offset",
        )
        Canvas(modifier = barMod) {
            val segW = size.width * 0.28f
            val x = -segW + (size.width + segW) * offset
            drawRect(
                color = fillColor,
                topLeft = Offset(x, 0f),
                size = Size(segW, size.height),
            )
        }
    }
}
