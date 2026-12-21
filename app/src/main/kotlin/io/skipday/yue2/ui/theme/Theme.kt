package io.skipday.yue2.ui.theme

import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.darkColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.ui.graphics.Color

val BgDark = Color(0xFF0B0E14)
val SurfaceDark = Color(0xFF131823)
val SurfaceElevated = Color(0xFF1B2232)
val AccentPurple = Color(0xFF7C5CFF)
val AccentTeal = Color(0xFF38D9C0)
val AccentCoral = Color(0xFFFF6B81)
val TextPrimary = Color(0xFFF3F5FA)
val TextSecondary = Color(0xFF9AA4B8)

private val YuE2DarkScheme = darkColorScheme(
    primary = AccentPurple,
    secondary = AccentTeal,
    tertiary = AccentCoral,
    background = BgDark,
    surface = SurfaceDark,
    surfaceVariant = SurfaceElevated,
    onPrimary = Color.White,
    onSecondary = BgDark,
    onBackground = TextPrimary,
    onSurface = TextPrimary,
    onSurfaceVariant = TextSecondary,
)

@Composable
fun YuE2Theme(content: @Composable () -> Unit) {
    MaterialTheme(
        colorScheme = YuE2DarkScheme,
        content = content,
    )
}
