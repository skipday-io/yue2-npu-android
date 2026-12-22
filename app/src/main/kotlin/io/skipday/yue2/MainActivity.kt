package io.skipday.yue2

import android.Manifest
import android.content.pm.PackageManager
import android.os.Build
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.BackHandler
import androidx.activity.compose.setContent
import androidx.activity.result.contract.ActivityResultContracts
import androidx.activity.viewModels
import androidx.compose.animation.AnimatedVisibility
import androidx.compose.animation.expandVertically
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.animation.shrinkVertically
import androidx.compose.animation.slideInVertically
import androidx.compose.animation.slideOutVertically
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.*
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.rounded.*
import androidx.compose.material3.Icon
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Text
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.toArgb
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.core.content.ContextCompat
import androidx.core.view.WindowCompat
import io.skipday.yue2.ui.YuE2ViewModel
import io.skipday.yue2.ui.components.FullPlayerModal
import io.skipday.yue2.ui.components.MiniPlayerBar
import io.skipday.yue2.ui.screens.GenerateScreen
import io.skipday.yue2.ui.screens.LibraryScreen
import io.skipday.yue2.ui.screens.ModelsScreen
import io.skipday.yue2.ui.screens.SettingsScreen
import io.skipday.yue2.ui.theme.*

class MainActivity : ComponentActivity() {
    private val notifPerm = registerForActivityResult(ActivityResultContracts.RequestPermission()) {}
    private val vm: YuE2ViewModel by viewModels()

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)

        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU &&
            ContextCompat.checkSelfPermission(this, Manifest.permission.POST_NOTIFICATIONS) != PackageManager.PERMISSION_GRANTED
        ) {
            notifPerm.launch(Manifest.permission.POST_NOTIFICATIONS)
        }

        setContent {
            val themeMode by vm.themeMode.collectAsState()
            val isDark = resolveDarkTheme(themeMode)
            val palette = if (isDark) DarkBraunColors else LightBraunColors

            SideEffect {
                val insets = WindowCompat.getInsetsController(window, window.decorView)
                insets.isAppearanceLightStatusBars = !isDark
                insets.isAppearanceLightNavigationBars = !isDark
                @Suppress("DEPRECATION")
                window.statusBarColor = palette.surface.toArgb()
                @Suppress("DEPRECATION")
                window.navigationBarColor = palette.surface.toArgb()
            }

            YuE2Theme(themeMode = themeMode) {
                YuE2App(vm)
            }
        }
    }

    override fun onResume() {
        super.onResume()
        vm.refreshModels()
    }
}

@Composable
private fun YuE2App(vm: YuE2ViewModel) {
    val c = BraunTheme.colors
    var tab by remember { mutableIntStateOf(0) }
    var showFullPlayer by remember { mutableStateOf(false) }
    val playerState by vm.playerState.collectAsState()

    // Collapse full player automatically if playback is stopped
    LaunchedEffect(playerState.hasActiveTrack) {
        if (!playerState.hasActiveTrack) showFullPlayer = false
    }

    BackHandler(enabled = showFullPlayer) {
        showFullPlayer = false
    }

    val tabs = listOf(
        Triple("01", "STUDIO", Icons.Rounded.GraphicEq),
        Triple("02", "MODELS", Icons.Rounded.CloudDownload),
        Triple("03", "TAPE", Icons.Rounded.LibraryMusic),
        Triple("04", "SYSTEM", Icons.Rounded.Tune),
    )

    Box(modifier = Modifier.fillMaxSize()) {
        Scaffold(
            containerColor = c.canvas,
            bottomBar = {
                Column(
                    modifier = Modifier
                        .fillMaxWidth()
                        .background(c.surface)
                        .navigationBarsPadding(),
                ) {
                    // Persistent Mini Player lives INSIDE Scaffold bottomBar directly above the tab bar.
                    // Scaffold automatically includes its height in innerPadding so no screen component is ever covered.
                    AnimatedVisibility(
                        visible = playerState.hasActiveTrack,
                        enter = expandVertically(expandFrom = Alignment.Bottom) + fadeIn(),
                        exit = shrinkVertically(shrinkTowards = Alignment.Bottom) + fadeOut(),
                    ) {
                        MiniPlayerBar(
                            playerState = playerState,
                            onExpand = { showFullPlayer = true },
                            onTogglePlay = { vm.togglePlayPause() },
                            onPrev = { vm.skipPrevious() },
                            onNext = { vm.skipNext() },
                            onClose = { vm.stopPlayback() },
                        )
                    }

                    Box(
                        modifier = Modifier
                            .fillMaxWidth()
                            .height(1.dp)
                            .background(c.borderStrong),
                    )
                    Row(
                        modifier = Modifier
                            .fillMaxWidth()
                            .height(54.dp),
                    ) {
                        tabs.forEachIndexed { idx, (code, label, icon) ->
                            val selected = tab == idx
                            if (idx > 0) {
                                Box(
                                    modifier = Modifier
                                        .width(1.dp)
                                        .fillMaxHeight()
                                        .background(c.border),
                                )
                            }
                            Box(
                                modifier = Modifier
                                    .weight(1f)
                                    .fillMaxHeight()
                                    .background(if (selected) c.canvas else c.surface)
                                    .clickable { tab = idx },
                            ) {
                                if (selected) {
                                    Box(
                                        modifier = Modifier
                                            .fillMaxWidth()
                                            .height(3.dp)
                                            .align(Alignment.TopCenter)
                                            .background(c.orange),
                                    )
                                }
                                Column(
                                    modifier = Modifier.align(Alignment.Center),
                                    horizontalAlignment = Alignment.CenterHorizontally,
                                    verticalArrangement = Arrangement.spacedBy(2.dp),
                                ) {
                                    Icon(
                                        imageVector = icon,
                                        contentDescription = label,
                                        tint = if (selected) c.ink else c.inkMuted,
                                        modifier = Modifier.size(18.dp),
                                    )
                                    Row(
                                        verticalAlignment = Alignment.CenterVertically,
                                        horizontalArrangement = Arrangement.spacedBy(3.dp),
                                    ) {
                                        Text(
                                            text = code,
                                            fontFamily = FontFamily.Monospace,
                                            fontSize = 8.sp,
                                            fontWeight = FontWeight.Bold,
                                            color = if (selected) c.orange else c.inkMuted.copy(alpha = 0.7f),
                                            maxLines = 1,
                                        )
                                        Text(
                                            text = label,
                                            fontFamily = FontFamily.Monospace,
                                            fontSize = 9.sp,
                                            fontWeight = if (selected) FontWeight.Bold else FontWeight.Medium,
                                            letterSpacing = 0.6.sp,
                                            color = if (selected) c.ink else c.inkMuted,
                                            maxLines = 1,
                                        )
                                    }
                                }
                            }
                        }
                    }
                }
            },
        ) { innerPadding ->
            Box(
                modifier = Modifier
                    .fillMaxSize()
                    .background(c.canvas)
                    .padding(innerPadding),
            ) {
                when (tab) {
                    0 -> GenerateScreen(vm, onOpenModels = { tab = 1 })
                    1 -> ModelsScreen(vm)
                    2 -> LibraryScreen(vm, onOpenFullPlayer = { showFullPlayer = true })
                    3 -> SettingsScreen(vm)
                }
            }
        }

        // Expandable Full-Screen Braun Tape Deck Music Player
        AnimatedVisibility(
            visible = showFullPlayer && playerState.hasActiveTrack,
            enter = slideInVertically(initialOffsetY = { it }) + fadeIn(),
            exit = slideOutVertically(targetOffsetY = { it }) + fadeOut(),
        ) {
            FullPlayerModal(
                playerState = playerState,
                onDismiss = { showFullPlayer = false },
                onTogglePlay = { vm.togglePlayPause() },
                onSeek = { vm.seekTo(it) },
                onPrev = { vm.skipPrevious() },
                onNext = { vm.skipNext() },
                onCycleRepeat = { vm.cycleRepeat() },
                onToggleShuffle = { vm.toggleShuffle() },
                onShare = { vm.shareTrack(it) },
            )
        }
    }
}
