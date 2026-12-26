package com.ilopezluna.murmur

import android.Manifest
import android.content.pm.PackageManager
import android.os.Build
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.compose.setContent
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.material3.Button
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Scaffold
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
import androidx.core.content.ContextCompat
import com.ilopezluna.murmur.audio.CaptureService
import com.ilopezluna.murmur.network.MurmurApiClient
import kotlinx.coroutines.launch

class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContent {
            MaterialTheme {
                MurmurRecorderApp()
            }
        }
    }
}

@Composable
private fun MurmurRecorderApp() {
    val context = LocalContext.current
    val scope = rememberCoroutineScope()
    val api = remember { MurmurApiClient() }
    val prefs = remember { context.getSharedPreferences("murmur_prefs", 0) }

    var serverUrl by remember { mutableStateOf(prefs.getString("server_url", "https://your-mac.ts.net") ?: "") }
    var apiToken by remember { mutableStateOf(prefs.getString("api_token", "") ?: "") }
    var capturing by remember { mutableStateOf(CaptureService.isCapturing.get()) }
    var statusText by remember { mutableStateOf("Ready") }

    val syncEvents by CaptureService.syncEvents.collectAsState()
    val pendingCount by CaptureService.pendingClipCount.collectAsState()

    val permissionLauncher = rememberLauncherForActivityResult(
        ActivityResultContracts.RequestMultiplePermissions(),
    ) { grants ->
        if (grants[Manifest.permission.RECORD_AUDIO] == true) {
            CaptureService.start(context)
            capturing = true
            statusText = "Listening"
        } else {
            statusText = "Microphone permission required"
        }
    }

    LaunchedEffect(Unit) {
        CaptureService.refreshPendingCount(CaptureService.pendingClipsDir(context))
    }

    LaunchedEffect(syncEvents) {
        if (syncEvents > 0) {
            statusText = "Synced"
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
            Spacer(Modifier.height(16.dp))

            OutlinedTextField(
                value = serverUrl,
                onValueChange = {
                    serverUrl = it
                    prefs.edit().putString("server_url", it).apply()
                },
                label = { Text("Server URL") },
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
            Spacer(Modifier.height(16.dp))

            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(8.dp),
            ) {
                Button(
                    onClick = {
                        if (capturing) {
                            CaptureService.stop(context)
                            capturing = false
                            statusText = "Stopped"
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
                                statusText = "Listening"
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
                                .onSuccess { count -> statusText = "Synced $count clip(s)" }
                                .onFailure { statusText = it.message ?: "Sync failed" }
                        }
                    },
                    modifier = Modifier.weight(1f),
                ) {
                    Text("Sync ($pendingCount)")
                }
            }

            Spacer(Modifier.height(16.dp))
            Text(
                "Browse, play, and label clips from your browser at your Server URL.",
                style = MaterialTheme.typography.bodySmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
        }
    }
}
