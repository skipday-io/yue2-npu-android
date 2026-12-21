package io.skipday.yue2.ui.theme

import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Shapes
import androidx.compose.material3.darkColorScheme
import androidx.compose.material3.lightColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.CompositionLocalProvider
import androidx.compose.runtime.Immutable
import androidx.compose.runtime.ReadOnlyComposable
import androidx.compose.runtime.staticCompositionLocalOf
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.unit.dp

object ThemeMode {
    const val SYSTEM = 0
    const val LIGHT = 1
    const val DARK = 2
}

@Immutable
data class BraunColors(
    val isDark: Boolean,
    val canvas: Color,
    val surface: Color,
    val recessed: Color,
    val ink: Color,
    val onInk: Color,
    val inkMuted: Color,
    val border: Color,
    val borderStrong: Color,
    val displayBg: Color,
    val displaySurface: Color,
    val displayInk: Color,
    val displayMuted: Color,
    val displayBorder: Color,
    val displayTick: Color,
    val displayDivider: Color,
    val displaySuccess: Color,
    val displayError: Color,
    val displayErrorSoft: Color,
    val orange: Color,
    val green: Color,
    val amber: Color,
    val red: Color,
    val onAccent: Color,
)

// Dieter Rams / Braun Atelier · Light Matte Aluminum Faceplate
val LightBraunColors = BraunColors(
    isDark = false,
    canvas = Color(0xFFEAE7DF),
    surface = Color(0xFFF4F2EC),
    recessed = Color(0xFFDFDCD3),
    ink = Color(0xFF161614),
    onInk = Color(0xFFF4F2EC),
    inkMuted = Color(0xFF636159),
    border = Color(0xFFC4C0B5),
    borderStrong = Color(0xFF161614),
    displayBg = Color(0xFF151513),
    displaySurface = Color(0xFF23231F),
    displayInk = Color(0xFFECEAE2),
    displayMuted = Color(0xFF8E8C84),
    displayBorder = Color(0xFF3E3D37),
    displayTick = Color(0xFF4A4942),
    displayDivider = Color(0xFF2E2E29),
    displaySuccess = Color(0xFF5FE09E),
    displayError = Color(0xFFFF6B6B),
    displayErrorSoft = Color(0xFFFF8080),
    orange = Color(0xFFE84515),
    green = Color(0xFF1B7F4C),
    amber = Color(0xFFC68400),
    red = Color(0xFFC62828),
    onAccent = Color(0xFFFFFFFF),
)

// Dieter Rams / Braun Atelier · Dark Anodized Matte Chassis (R4 / CC4 / A2 Black Edition)
val DarkBraunColors = BraunColors(
    isDark = true,
    canvas = Color(0xFF111110),
    surface = Color(0xFF1B1B19),
    recessed = Color(0xFF252522),
    ink = Color(0xFFECEAE2),
    onInk = Color(0xFF141412),
    inkMuted = Color(0xFF9A9890),
    border = Color(0xFF34332E),
    borderStrong = Color(0xFFDAD7CE),
    displayBg = Color(0xFF0A0A09),
    displaySurface = Color(0xFF191916),
    displayInk = Color(0xFFF2F0E8),
    displayMuted = Color(0xFF8B8981),
    displayBorder = Color(0xFF363530),
    displayTick = Color(0xFF47463F),
    displayDivider = Color(0xFF262622),
    displaySuccess = Color(0xFF5FE09E),
    displayError = Color(0xFFFF7575),
    displayErrorSoft = Color(0xFFFF9494),
    orange = Color(0xFFFF5722),
    green = Color(0xFF22A06B),
    amber = Color(0xFFE2A020),
    red = Color(0xFFE5484D),
    onAccent = Color(0xFFFFFFFF),
)

val LocalBraunColors = staticCompositionLocalOf { LightBraunColors }

object BraunTheme {
    val colors: BraunColors
        @Composable
        @ReadOnlyComposable
        get() = LocalBraunColors.current
}

private val SharpCornerShape = RoundedCornerShape(0.dp)

private val BraunShapes = Shapes(
    extraSmall = SharpCornerShape,
    small = SharpCornerShape,
    medium = SharpCornerShape,
    large = SharpCornerShape,
    extraLarge = SharpCornerShape,
)

@Composable
fun resolveDarkTheme(themeMode: Int): Boolean = when (themeMode) {
    ThemeMode.LIGHT -> false
    ThemeMode.DARK -> true
    else -> isSystemInDarkTheme()
}

@Composable
fun YuE2Theme(
    themeMode: Int = ThemeMode.SYSTEM,
    content: @Composable () -> Unit,
) {
    val darkTheme = resolveDarkTheme(themeMode)
    val palette = if (darkTheme) DarkBraunColors else LightBraunColors

    val colorScheme = if (darkTheme) {
        darkColorScheme(
            primary = palette.orange,
            onPrimary = palette.onAccent,
            secondary = palette.ink,
            onSecondary = palette.onInk,
            tertiary = palette.green,
            onTertiary = palette.onAccent,
            background = palette.canvas,
            onBackground = palette.ink,
            surface = palette.surface,
            onSurface = palette.ink,
            surfaceVariant = palette.recessed,
            onSurfaceVariant = palette.inkMuted,
            outline = palette.border,
            outlineVariant = palette.border,
            error = palette.red,
            onError = palette.onAccent,
        )
    } else {
        lightColorScheme(
            primary = palette.orange,
            onPrimary = palette.onAccent,
            secondary = palette.ink,
            onSecondary = palette.onInk,
            tertiary = palette.green,
            onTertiary = palette.onAccent,
            background = palette.canvas,
            onBackground = palette.ink,
            surface = palette.surface,
            onSurface = palette.ink,
            surfaceVariant = palette.recessed,
            onSurfaceVariant = palette.inkMuted,
            outline = palette.border,
            outlineVariant = palette.border,
            error = palette.red,
            onError = palette.onAccent,
        )
    }

    CompositionLocalProvider(LocalBraunColors provides palette) {
        MaterialTheme(
            colorScheme = colorScheme,
            shapes = BraunShapes,
            content = content,
        )
    }
}
