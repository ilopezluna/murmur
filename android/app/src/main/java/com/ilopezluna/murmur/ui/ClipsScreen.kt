package com.ilopezluna.murmur.ui

import android.app.DatePickerDialog
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Card
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Slider
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.pulltorefresh.PullToRefreshBox
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.unit.dp
import com.ilopezluna.murmur.network.ClipDto
import com.ilopezluna.murmur.network.MurmurApiClient
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch
import java.time.Instant
import java.time.LocalDate
import java.time.ZoneId
import java.time.format.DateTimeFormatter

internal object ClipsFormatter {
    private val timeFormatter = DateTimeFormatter.ofPattern("HH:mm:ss")

    fun tzOffsetMinutes(date: LocalDate, zoneId: ZoneId): Int =
        date.atStartOfDay(zoneId).offset.totalSeconds / 60

    fun formatLocalTime(isoUtc: String, zoneId: ZoneId): String =
        runCatching {
            Instant.parse(isoUtc).atZone(zoneId).format(timeFormatter)
        }.getOrDefault(isoUtc)

    fun formatDurationMs(ms: Long?): String {
        val totalSecs = ((ms ?: 0L).coerceAtLeast(0L) + 500L) / 1000L
        val mins = totalSecs / 60
        val secs = totalSecs % 60
        return if (mins > 0) "${mins}m ${secs}s" else "${secs}s"
    }

    fun formatClockMs(ms: Int): String {
        val totalSecs = (ms.coerceAtLeast(0)) / 1000
        val mins = totalSecs / 60
        val secs = totalSecs % 60
        return "%d:%02d".format(mins, secs)
    }

    fun formatSizeBytes(bytes: Long): String = when {
        bytes >= 1_048_576 -> "%.1f MB".format(bytes / 1_048_576.0)
        bytes >= 1_024 -> "%.0f KB".format(bytes / 1_024.0)
        else -> "$bytes B"
    }
}

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun ClipsScreen(
    api: MurmurApiClient,
    serverUrl: String,
    apiToken: String,
    selectedDate: LocalDate,
    onSelectedDateChange: (LocalDate) -> Unit,
    refreshSignal: Int,
    onStatusChange: (String) -> Unit,
    modifier: Modifier = Modifier,
) {
    val context = LocalContext.current
    val scope = rememberCoroutineScope()
    val zoneId = remember { ZoneId.systemDefault() }
    val audioPlayer = remember { ClipAudioPlayer() }

    var clips by remember { mutableStateOf<List<ClipDto>>(emptyList()) }
    var isRefreshing by remember { mutableStateOf(false) }
    var loadSeq by remember { mutableIntStateOf(0) }

    var activeClipId by remember { mutableStateOf<String?>(null) }
    var isPlaying by remember { mutableStateOf(false) }
    var positionMs by remember { mutableIntStateOf(0) }
    var durationMs by remember { mutableIntStateOf(0) }
    var pendingDelete by remember { mutableStateOf<ClipDto?>(null) }

    fun stopPlayback() {
        audioPlayer.stop()
        activeClipId = null
        isPlaying = false
        positionMs = 0
        durationMs = 0
    }

    DisposableEffect(Unit) {
        onDispose { stopPlayback() }
    }

    LaunchedEffect(activeClipId, isPlaying) {
        while (activeClipId != null && isPlaying) {
            positionMs = audioPlayer.currentPositionMs
            val d = audioPlayer.durationMs
            if (d > 0) durationMs = d
            delay(250L)
        }
    }

    fun loadDay(date: LocalDate) {
        if (apiToken.isBlank()) {
            clips = emptyList()
            return
        }
        val reqId = ++loadSeq
        val tzOffset = ClipsFormatter.tzOffsetMinutes(date, zoneId)
        scope.launch {
            isRefreshing = true
            api.fetchClips(serverUrl, apiToken, date.toString(), tzOffset)
                .onSuccess { fetched ->
                    if (reqId == loadSeq) clips = fetched
                }
                .onFailure { err ->
                    if (reqId == loadSeq) onStatusChange(err.message ?: "Failed to load clips")
                }
            if (reqId == loadSeq) isRefreshing = false
        }
    }

    LaunchedEffect(selectedDate, apiToken, serverUrl, refreshSignal) {
        loadDay(selectedDate)
    }

    fun togglePlay(clip: ClipDto) {
        if (activeClipId == clip.id) {
            if (isPlaying) {
                audioPlayer.pause()
                isPlaying = false
            } else {
                audioPlayer.resume()
                isPlaying = true
            }
            return
        }

        val url = runCatching { api.clipAudioUrl(serverUrl, clip.id) }
            .onFailure { onStatusChange(it.message ?: "Invalid server URL") }
            .getOrNull() ?: return

        activeClipId = clip.id
        isPlaying = true
        positionMs = 0
        durationMs = (clip.durationMs ?: 0L).toInt().coerceAtLeast(0)

        audioPlayer.playStream(
            context = context,
            url = url,
            token = apiToken,
            onPrepared = { dur ->
                if (activeClipId == clip.id && dur > 0) durationMs = dur
            },
            onComplete = {
                if (activeClipId == clip.id) {
                    activeClipId = null
                    isPlaying = false
                    positionMs = 0
                }
            },
            onError = { msg ->
                if (activeClipId == clip.id) {
                    stopPlayback()
                    onStatusChange(msg)
                }
            },
        )
    }

    Column(modifier = modifier.fillMaxSize()) {
        Row(
            modifier = Modifier.fillMaxWidth(),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.SpaceBetween,
        ) {
            OutlinedButton(onClick = {
                stopPlayback()
                onSelectedDateChange(selectedDate.minusDays(1))
            }) {
                Text("< Prev")
            }

            TextButton(onClick = {
                DatePickerDialog(
                    context,
                    { _, year, month, dayOfMonth ->
                        stopPlayback()
                        onSelectedDateChange(LocalDate.of(year, month + 1, dayOfMonth))
                    },
                    selectedDate.year,
                    selectedDate.monthValue - 1,
                    selectedDate.dayOfMonth,
                ).show()
            }) {
                Text(selectedDate.toString(), style = MaterialTheme.typography.titleMedium)
            }

            OutlinedButton(
                onClick = {
                    stopPlayback()
                    onSelectedDateChange(selectedDate.plusDays(1))
                },
                enabled = selectedDate < LocalDate.now(),
            ) {
                Text("Next >")
            }
        }

        Spacer(Modifier.height(8.dp))

        PullToRefreshBox(
            isRefreshing = isRefreshing,
            onRefresh = { loadDay(selectedDate) },
            modifier = Modifier
                .weight(1f)
                .fillMaxWidth(),
        ) {
            if (clips.isEmpty() && !isRefreshing) {
                Box(
                    modifier = Modifier.fillMaxSize(),
                    contentAlignment = Alignment.Center,
                ) {
                    Text(
                        text = if (apiToken.isBlank()) {
                            "Configure server URL and API token in the Settings tab"
                        } else {
                            "No audio clips recorded on $selectedDate"
                        },
                        style = MaterialTheme.typography.bodyMedium,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                }
            } else {
                LazyColumn(
                    modifier = Modifier.fillMaxSize(),
                    verticalArrangement = Arrangement.spacedBy(8.dp),
                ) {
                    items(clips, key = { it.id }) { clip ->
                        val isActive = activeClipId == clip.id
                        Card(modifier = Modifier.fillMaxWidth()) {
                            Column(Modifier.padding(12.dp)) {
                                Row(
                                    modifier = Modifier.fillMaxWidth(),
                                    horizontalArrangement = Arrangement.SpaceBetween,
                                    verticalAlignment = Alignment.CenterVertically,
                                ) {
                                    Text(
                                        ClipsFormatter.formatLocalTime(clip.capturedAt, zoneId),
                                        style = MaterialTheme.typography.titleMedium,
                                    )
                                    Text(
                                        "${ClipsFormatter.formatDurationMs(clip.durationMs)} · ${ClipsFormatter.formatSizeBytes(clip.sizeBytes)}",
                                        style = MaterialTheme.typography.labelMedium,
                                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                                    )
                                }

                                if (isActive && durationMs > 0) {
                                    Spacer(Modifier.height(4.dp))
                                    Slider(
                                        value = positionMs.coerceIn(0, durationMs).toFloat(),
                                        onValueChange = { newPos ->
                                            positionMs = newPos.toInt()
                                            audioPlayer.seekTo(positionMs)
                                        },
                                        valueRange = 0f..durationMs.toFloat(),
                                        modifier = Modifier.fillMaxWidth(),
                                    )
                                    Row(
                                        modifier = Modifier.fillMaxWidth(),
                                        horizontalArrangement = Arrangement.SpaceBetween,
                                    ) {
                                        Text(
                                            ClipsFormatter.formatClockMs(positionMs),
                                            style = MaterialTheme.typography.labelSmall,
                                        )
                                        Text(
                                            ClipsFormatter.formatClockMs(durationMs),
                                            style = MaterialTheme.typography.labelSmall,
                                        )
                                    }
                                }

                                Spacer(Modifier.height(8.dp))
                                Row(
                                    modifier = Modifier.fillMaxWidth(),
                                    horizontalArrangement = Arrangement.SpaceBetween,
                                    verticalAlignment = Alignment.CenterVertically,
                                ) {
                                    OutlinedButton(onClick = { togglePlay(clip) }) {
                                        Text(
                                            when {
                                                isActive && isPlaying -> "Pause"
                                                isActive -> "Resume"
                                                else -> "Play"
                                            },
                                        )
                                    }
                                    TextButton(onClick = { pendingDelete = clip }) {
                                        Text("Delete", color = MaterialTheme.colorScheme.error)
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    pendingDelete?.let { target ->
        AlertDialog(
            onDismissRequest = { pendingDelete = null },
            title = { Text("Delete audio clip?") },
            text = {
                Text("This permanently deletes the clip recorded at ${ClipsFormatter.formatLocalTime(target.capturedAt, zoneId)} from the server.")
            },
            confirmButton = {
                TextButton(
                    onClick = {
                        pendingDelete = null
                        if (activeClipId == target.id) stopPlayback()
                        scope.launch {
                            api.deleteClip(serverUrl, apiToken, target.id)
                                .onSuccess {
                                    clips = clips.filterNot { it.id == target.id }
                                    onStatusChange("Clip deleted")
                                }
                                .onFailure { err ->
                                    onStatusChange(err.message ?: "Delete failed")
                                }
                        }
                    },
                ) {
                    Text("Delete", color = MaterialTheme.colorScheme.error)
                }
            },
            dismissButton = {
                TextButton(onClick = { pendingDelete = null }) {
                    Text("Cancel")
                }
            },
        )
    }
}
