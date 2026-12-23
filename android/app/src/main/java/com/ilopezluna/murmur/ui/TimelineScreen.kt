package com.ilopezluna.murmur.ui

import android.Manifest
import android.content.pm.PackageManager
import android.os.Build
import androidx.activity.compose.rememberLauncherForActivityResult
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
import androidx.compose.foundation.lazy.LazyListState
import androidx.compose.foundation.lazy.items
import androidx.compose.material3.Button
import androidx.compose.material3.Card
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.unit.dp
import androidx.core.content.ContextCompat
import com.ilopezluna.murmur.audio.CaptureService
import com.ilopezluna.murmur.network.TimelineEntry

@Composable
fun TimelineScreen(
    serverUrl: String,
    onServerUrlChange: (String) -> Unit,
    apiToken: String,
    onApiTokenChange: (String) -> Unit,
    capturing: Boolean,
    onCapturingChange: (Boolean) -> Unit,
    pendingCount: Int,
    retentionEnabled: Boolean,
    onRetentionChange: (Boolean) -> Unit,
    entries: List<TimelineEntry>,
    listState: LazyListState,
    currentPage: Int,
    hasNextPage: Boolean,
    loadingPage: Boolean,
    onSyncNow: () -> Unit,
    onLoadPage: (Int) -> Unit,
    onEntryClick: (TimelineEntry) -> Unit,
    onStatusChange: (String) -> Unit,
    modifier: Modifier = Modifier,
) {
    val context = LocalContext.current

    val permissionLauncher = rememberLauncherForActivityResult(
        ActivityResultContracts.RequestMultiplePermissions(),
    ) { grants ->
        if (grants[Manifest.permission.RECORD_AUDIO] == true) {
            CaptureService.start(context)
            onCapturingChange(true)
        } else {
            onStatusChange("Microphone permission required")
        }
    }

    Column(modifier = modifier.fillMaxSize()) {
        OutlinedTextField(
            value = serverUrl,
            onValueChange = onServerUrlChange,
            label = { Text("Mac server URL") },
            singleLine = true,
            modifier = Modifier.fillMaxWidth(),
        )
        Spacer(Modifier.height(8.dp))
        OutlinedTextField(
            value = apiToken,
            onValueChange = onApiTokenChange,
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
                        onCapturingChange(false)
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
                            onCapturingChange(true)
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
                onClick = onSyncNow,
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
                onCheckedChange = onRetentionChange,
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
                        .clickable { onEntryClick(entry) },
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
                onClick = { onLoadPage(currentPage - 1) },
                enabled = !loadingPage && currentPage > 0,
            ) {
                Text("Previous")
            }
            Text("Page ${currentPage + 1}", style = MaterialTheme.typography.bodyMedium)
            OutlinedButton(
                onClick = { onLoadPage(currentPage + 1) },
                enabled = !loadingPage && hasNextPage,
            ) {
                Text("Next")
            }
        }
    }
}
