package com.ilopezluna.murmur

import android.Manifest
import android.content.pm.PackageManager
import android.os.Build
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.compose.setContent
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.lazy.rememberLazyListState
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.Card
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.unit.dp
import androidx.core.content.ContextCompat
import com.ilopezluna.murmur.audio.CaptureService
import com.ilopezluna.murmur.network.MurmurApiClient
import com.ilopezluna.murmur.network.RetentionSettings
import com.ilopezluna.murmur.network.TimelineEntry
import kotlinx.coroutines.launch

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

@Composable
private fun MurmurApp() {
    val context = LocalContext.current
    val scope = rememberCoroutineScope()
    val api = remember { MurmurApiClient() }
    val prefs = remember { context.getSharedPreferences("murmur_prefs", 0) }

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
    var labelingTarget by remember { mutableStateOf<TimelineEntry?>(null) }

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
    }

    val permissionLauncher = rememberLauncherForActivityResult(
        ActivityResultContracts.RequestMultiplePermissions(),
    ) { grants ->
        if (grants[Manifest.permission.RECORD_AUDIO] == true) {
            CaptureService.start(context)
            capturing = true
        } else {
            statusText = "Microphone permission required"
        }
    }

    LaunchedEffect(Unit) {
        if (apiToken.isNotBlank()) {
            loadPage(0)
            api.fetchRetention(serverUrl, apiToken).onSuccess { retentionEnabled = it.enabled }
        }
    }

    LaunchedEffect(syncEvents) {
        if (syncEvents > 0 && apiToken.isNotBlank()) {
            statusText = "Live synced"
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
            Spacer(Modifier.height(12.dp))

            OutlinedTextField(
                value = serverUrl,
                onValueChange = {
                    serverUrl = it
                    prefs.edit().putString("server_url", it).apply()
                },
                label = { Text("Mac server URL") },
                singleLine = true,
                modifier = Modifier.fillMaxWidth(),
            )
            Spacer(Modifier.height(8.dp))
            OutlinedTextField(
                value = apiToken,
                onValueChange = {
                    apiToken = it
                    prefs.edit().putString("api_token", it).apply()
                },
                label = { Text("API token (MURMUR_API_TOKEN)") },
                singleLine = true,
                modifier = Modifier.fillMaxWidth(),
            )
            Spacer(Modifier.height(8.dp))

            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(8.dp),
            ) {
                Button(
                    onClick = {
                        if (capturing) {
                            CaptureService.stop(context)
                            capturing = false
                        } else {
                            val needed = buildList {
                                add(Manifest.permission.RECORD_AUDIO)
                                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
                                    add(Manifest.permission.POST_NOTIFICATIONS)
                                }
                            }
                            val allGranted = needed.all {
                                ContextCompat.checkSelfPermission(context, it) == PackageManager.PERMISSION_GRANTED
                            }
                            if (allGranted) {
                                CaptureService.start(context)
                                capturing = true
                            } else {
                                permissionLauncher.launch(needed.toTypedArray())
                            }
                        }
                    },
                    modifier = Modifier.weight(1f),
                ) {
                    Text(if (capturing) "Stop listening" else "Start listening")
                }

                OutlinedButton(
                    onClick = {
                        scope.launch {
                            statusText = "Syncing..."
                            CaptureService.syncNow(context, api, serverUrl, apiToken)
                                .onSuccess { count ->
                                    statusText = "Synced $count clip(s)"
                                    loadPage(0, resetScroll = true)
                                }
                                .onFailure { statusText = it.message ?: "Sync failed" }
                        }
                    },
                    modifier = Modifier.weight(1f),
                ) {
                    Text("Sync ($pendingCount)")
                }
            }

            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(vertical = 8.dp),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.SpaceBetween,
            ) {
                Text("Keep audio clips for 30 days")
                Switch(
                    checked = retentionEnabled,
                    onCheckedChange = { enabled ->
                        retentionEnabled = enabled
                        scope.launch {
                            api.updateRetention(serverUrl, apiToken, RetentionSettings(enabled, 30))
                                .onFailure { statusText = it.message ?: "Failed to update retention" }
                        }
                    },
                )
            }

            Spacer(Modifier.height(8.dp))
            LazyColumn(
                state = listState,
                modifier = Modifier.weight(1f),
                verticalArrangement = Arrangement.spacedBy(8.dp),
            ) {
                items(entries, key = { it.id }) { entry ->
                    Card(
                        modifier = Modifier
                            .fillMaxWidth()
                            .clickable { labelingTarget = entry },
                    ) {
                        Column(Modifier.padding(12.dp)) {
                            val header = if (entry.suggestedName != null) {
                                "${entry.speakerLabel} (${entry.suggestedName}?)"
                            } else {
                                entry.speakerLabel
                            }
                            Text(header, style = MaterialTheme.typography.titleSmall)
                            Spacer(Modifier.height(4.dp))
                            Text(entry.text, style = MaterialTheme.typography.bodyMedium)
                            Spacer(Modifier.height(4.dp))
                            Text(entry.recordedAt, style = MaterialTheme.typography.labelSmall)
                        }
                    }
                }
            }

            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(top = 8.dp),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.SpaceBetween,
            ) {
                OutlinedButton(
                    onClick = { loadPage(currentPage - 1) },
                    enabled = !loadingPage && currentPage > 0,
                ) {
                    Text("Previous")
                }
                Text("Page ${currentPage + 1}", style = MaterialTheme.typography.bodyMedium)
                OutlinedButton(
                    onClick = { loadPage(currentPage + 1) },
                    enabled = !loadingPage && hasNextPage,
                ) {
                    Text("Next")
                }
            }
        }
    }

    labelingTarget?.let { target ->
        var nameInput by remember(target.id) { mutableStateOf(target.suggestedName ?: "") }
        AlertDialog(
            onDismissRequest = { labelingTarget = null },
            title = { Text("Who spoke? (${target.speakerLabel})") },
            text = {
                OutlinedTextField(
                    value = nameInput,
                    onValueChange = { nameInput = it },
                    label = { Text("Speaker name (e.g. Daniela)") },
                    singleLine = true,
                )
            },
            confirmButton = {
                TextButton(
                    onClick = {
                        val chosen = nameInput.trim()
                        if (chosen.isNotEmpty()) {
                            scope.launch {
                                api.labelSpeaker(serverUrl, apiToken, target.clusterId, chosen)
                                    .onSuccess {
                                        labelingTarget = null
                                        loadPage(currentPage)
                                    }
                                    .onFailure { statusText = it.message ?: "Labeling failed" }
                            }
                        }
                    },
                ) {
                    Text("Save")
                }
            },
            dismissButton = {
                TextButton(onClick = { labelingTarget = null }) {
                    Text("Cancel")
                }
            },
        )
    }
}
