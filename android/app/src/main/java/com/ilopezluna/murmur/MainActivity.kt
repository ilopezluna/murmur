package com.ilopezluna.murmur

import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.lazy.rememberLazyListState
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Tab
import androidx.compose.material3.TabRow
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.unit.dp
import com.ilopezluna.murmur.audio.CaptureService
import com.ilopezluna.murmur.network.MurmurApiClient
import com.ilopezluna.murmur.network.RetentionSettings
import com.ilopezluna.murmur.network.TimelineEntry
import com.ilopezluna.murmur.ui.DayScreen
import com.ilopezluna.murmur.ui.LabelSpeakerDialog
import com.ilopezluna.murmur.ui.LabelTarget
import com.ilopezluna.murmur.ui.TimelineScreen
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
    DAY("Day"),
    TIMELINE("Timeline"),
}

@Composable
private fun MurmurApp() {
    val context = LocalContext.current
    val scope = rememberCoroutineScope()
    val api = remember { MurmurApiClient() }
    val prefs = remember { context.getSharedPreferences("murmur_prefs", 0) }

    var activeTab by remember { mutableStateOf(AppTab.DAY) }
    var selectedDate by remember { mutableStateOf(LocalDate.now()) }
    var selectedConversationKey by remember { mutableStateOf<String?>(null) }
    var serverUrl by remember { mutableStateOf(prefs.getString("server_url", "https://your-mac.ts.net") ?: "") }
    var apiToken by remember { mutableStateOf(prefs.getString("api_token", "") ?: "") }
    var capturing by remember { mutableStateOf(CaptureService.isCapturing.get()) }
    var retentionEnabled by remember { mutableStateOf(true) }
    var entries by remember { mutableStateOf<List<TimelineEntry>>(emptyList()) }
    var currentPage by remember { mutableStateOf(0) }
    var hasNextPage by remember { mutableStateOf(false) }
    var loadingPage by remember { mutableStateOf(false) }
    var latestLoadId by remember { mutableStateOf(0) }
    val listState = rememberLazyListState()
    var statusText by remember { mutableStateOf("Ready") }
    var labelingTarget by remember { mutableStateOf<LabelTarget?>(null) }
    var dayRefreshSignal by remember { mutableStateOf(0) }

    val syncEvents by CaptureService.syncEvents.collectAsState()
    val pendingCount by CaptureService.pendingClipCount.collectAsState()

    fun loadPage(page: Int, resetScroll: Boolean = false) {
        if (apiToken.isBlank()) return
        val requestId = ++latestLoadId
        scope.launch {
            loadingPage = true
            api.fetchTimelinePage(serverUrl, apiToken, page = page)
                .onSuccess { result ->
                    if (requestId == latestLoadId) {
                        val pageChanged = result.page != currentPage
                        entries = result.entries
                        currentPage = result.page
                        hasNextPage = result.hasNextPage
                        if (pageChanged || resetScroll) {
                            listState.scrollToItem(0)
                        }
                    }
                }
                .onFailure {
                    if (requestId == latestLoadId) {
                        statusText = it.message ?: "Timeline fetch failed"
                    }
                }
            if (requestId == latestLoadId) {
                loadingPage = false
            }
        }
    }

    LaunchedEffect(Unit) {
        CaptureService.refreshPendingCount(CaptureService.pendingClipsDir(context))
        if (apiToken.isNotBlank()) {
            loadPage(0)
            api.fetchRetention(serverUrl, apiToken).onSuccess { retentionEnabled = it.enabled }
        }
    }

    LaunchedEffect(syncEvents) {
        if (syncEvents > 0 && apiToken.isNotBlank()) {
            statusText = "Live synced"
            dayRefreshSignal += 1
            if (currentPage == 0) {
                loadPage(0)
            }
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
                AppTab.DAY -> DayScreen(
                    api = api,
                    serverUrl = serverUrl,
                    apiToken = apiToken,
                    selectedDate = selectedDate,
                    onSelectedDateChange = { selectedDate = it },
                    selectedConversationKey = selectedConversationKey,
                    onSelectedConversationKeyChange = { selectedConversationKey = it },
                    refreshSignal = dayRefreshSignal,
                    onStatusChange = { statusText = it },
                    onRequestLabel = { labelingTarget = it },
                    modifier = Modifier.weight(1f),
                )

                AppTab.TIMELINE -> TimelineScreen(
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
                    retentionEnabled = retentionEnabled,
                    onRetentionChange = { enabled ->
                        retentionEnabled = enabled
                        scope.launch {
                            api.updateRetention(serverUrl, apiToken, RetentionSettings(enabled, 30))
                                .onFailure { statusText = it.message ?: "Failed to update retention" }
                        }
                    },
                    entries = entries,
                    listState = listState,
                    currentPage = currentPage,
                    hasNextPage = hasNextPage,
                    loadingPage = loadingPage,
                    onSyncNow = {
                        scope.launch {
                            statusText = "Syncing..."
                            CaptureService.syncNow(context, api, serverUrl, apiToken)
                                .onSuccess { count ->
                                    statusText = "Synced $count clip(s)"
                                    dayRefreshSignal += 1
                                    loadPage(0, resetScroll = true)
                                }
                                .onFailure { statusText = it.message ?: "Sync failed" }
                        }
                    },
                    onLoadPage = { loadPage(it) },
                    onEntryClick = { entry ->
                        labelingTarget = LabelTarget(
                            clusterId = entry.clusterId,
                            speakerLabel = entry.speakerLabel,
                            suggestedName = entry.suggestedName,
                        )
                    },
                    onStatusChange = { statusText = it },
                    modifier = Modifier.weight(1f),
                )
            }
        }
    }

    labelingTarget?.let { target ->
        LabelSpeakerDialog(
            target = target,
            onDismiss = { labelingTarget = null },
            onSave = { chosen ->
                scope.launch {
                    api.labelSpeaker(serverUrl, apiToken, target.clusterId, chosen)
                        .onSuccess {
                            labelingTarget = null
                            dayRefreshSignal += 1
                            loadPage(currentPage)
                        }
                        .onFailure { statusText = it.message ?: "Labeling failed" }
                }
            },
        )
    }
}
