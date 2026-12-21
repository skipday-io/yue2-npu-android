package io.skipday.yue2

import android.Manifest
import android.content.pm.PackageManager
import android.os.Build
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.result.contract.ActivityResultContracts
import androidx.activity.viewModels
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.padding
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.rounded.*
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Modifier
import androidx.core.content.ContextCompat
import androidx.lifecycle.viewmodel.compose.viewModel
import io.skipday.yue2.ui.YuE2ViewModel
import io.skipday.yue2.ui.screens.GenerateScreen
import io.skipday.yue2.ui.screens.LibraryScreen
import io.skipday.yue2.ui.screens.ModelsScreen
import io.skipday.yue2.ui.screens.SettingsScreen
import io.skipday.yue2.ui.theme.BgDark
import io.skipday.yue2.ui.theme.SurfaceDark
import io.skipday.yue2.ui.theme.YuE2Theme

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
            YuE2Theme {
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
    var tab by remember { mutableIntStateOf(0) }
    val tabs = listOf(
        "Generate" to Icons.Rounded.GraphicEq,
        "Models" to Icons.Rounded.CloudDownload,
        "Library" to Icons.Rounded.LibraryMusic,
        "Settings" to Icons.Rounded.Tune,
    )

    Scaffold(
        containerColor = BgDark,
        bottomBar = {
            NavigationBar(containerColor = SurfaceDark) {
                tabs.forEachIndexed { idx, (label, icon) ->
                    NavigationBarItem(
                        selected = tab == idx,
                        onClick = { tab = idx },
                        icon = { Icon(icon, contentDescription = label) },
                        label = { Text(label) },
                    )
                }
            }
        },
    ) { innerPadding ->
        Box(modifier = Modifier.padding(innerPadding)) {
            when (tab) {
                0 -> GenerateScreen(vm, onOpenModels = { tab = 1 })
                1 -> ModelsScreen(vm)
                2 -> LibraryScreen(vm)
                3 -> SettingsScreen(vm)
            }
        }
    }
}
