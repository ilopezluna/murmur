package com.ilopezluna.murmur

import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Tab
import androidx.compose.material3.TabRow
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.unit.dp
import com.ilopezluna.murmur.audio.CaptureService
import com.ilopezluna.murmur.network.MurmurApiClient
import com.ilopezluna.murmur.ui.ClipsScreen
import com.ilopezluna.murmur.ui.SettingsScreen
import kotlinx.coroutines.launch
import java.time.LocalDate

class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContent {
            MaterialTheme {
                MurmurApp()
            }
        }
    }
}

private enum class AppTab(val title: String) {
    CLIPS("Clips"),
    SETTINGS("Settings"),
}

@Composable
private fun MurmurApp() {
    val context = LocalContext.current
    val scope = rememberCoroutineScope()
    val api = remember { MurmurApiClient() }
    val prefs = remember { context.getSharedPreferences("murmur_prefs", 0) }

    var activeTab by remember { mutableStateOf(AppTab.CLIPS) }
    var selectedDate by remember { mutableStateOf(LocalDate.now()) }
    var serverUrl by remember { mutableStateOf(prefs.getString("server_url", "https://your-mac.ts.net") ?: "") }
    var apiToken by remember { mutableStateOf(prefs.getString("api_token", "") ?: "") }
    var capturing by remember { mutableStateOf(CaptureService.isCapturing.get()) }
    var statusText by remember { mutableStateOf("Ready") }
    var refreshSignal by remember { mutableIntStateOf(0) }

    val syncEvents by CaptureService.syncEvents.collectAsState()
    val pendingCount by CaptureService.pendingClipCount.collectAsState()

    LaunchedEffect(Unit) {
        CaptureService.refreshPendingCount(CaptureService.pendingClipsDir(context))
    }

    LaunchedEffect(syncEvents) {
        if (syncEvents > 0 && apiToken.isNotBlank()) {
            statusText = "Synced"
            refreshSignal += 1
        }
    }

    Scaffold { padding ->
        Column(
            modifier = Modifier
                .fillMaxSize()
                .padding(padding)
                .padding(16.dp),
        ) {
            Text("murmur", style = MaterialTheme.typography.headlineMedium)
            Text(statusText, style = MaterialTheme.typography.bodySmall)
            Spacer(Modifier.height(8.dp))

            TabRow(selectedTabIndex = activeTab.ordinal) {
                AppTab.entries.forEach { tab ->
                    Tab(
                        selected = activeTab == tab,
                        onClick = { activeTab = tab },
                        text = { Text(tab.title) },
                    )
                }
            }
            Spacer(Modifier.height(12.dp))

            when (activeTab) {
                AppTab.CLIPS -> ClipsScreen(
                    api = api,
                    serverUrl = serverUrl,
                    apiToken = apiToken,
                    selectedDate = selectedDate,
                    onSelectedDateChange = { selectedDate = it },
                    refreshSignal = refreshSignal,
                    onStatusChange = { statusText = it },
                    modifier = Modifier.weight(1f),
                )

                AppTab.SETTINGS -> SettingsScreen(
                    serverUrl = serverUrl,
                    onServerUrlChange = {
                        serverUrl = it
                        prefs.edit().putString("server_url", it).apply()
                    },
                    apiToken = apiToken,
                    onApiTokenChange = {
                        apiToken = it
                        prefs.edit().putString("api_token", it).apply()
                    },
                    capturing = capturing,
                    onCapturingChange = { capturing = it },
                    pendingCount = pendingCount,
                    onSyncNow = {
                        scope.launch {
                            statusText = "Syncing..."
                            CaptureService.syncNow(context, api, serverUrl, apiToken)
                                .onSuccess { count ->
                                    statusText = "Synced $count clip(s)"
                                    refreshSignal += 1
                                }
                                .onFailure { statusText = it.message ?: "Sync failed" }
                        }
                    },
                    onStatusChange = { statusText = it },
                    modifier = Modifier.weight(1f),
                )
            }
        }
    }
}
