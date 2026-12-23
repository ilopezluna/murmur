package com.ilopezluna.murmur.ui

import android.app.DatePickerDialog
import androidx.activity.compose.BackHandler
import androidx.compose.foundation.clickable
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
import androidx.compose.material3.Card
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.pulltorefresh.PullToRefreshBox
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import com.ilopezluna.murmur.network.ConversationDto
import com.ilopezluna.murmur.network.MurmurApiClient
import kotlinx.coroutines.launch
import java.time.LocalDate
import java.time.ZoneId

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun DayScreen(
    api: MurmurApiClient,
    serverUrl: String,
    apiToken: String,
    selectedDate: LocalDate,
    onSelectedDateChange: (LocalDate) -> Unit,
    selectedConversationKey: String?,
    onSelectedConversationKeyChange: (String?) -> Unit,
    refreshSignal: Int,
    onStatusChange: (String) -> Unit,
    onRequestLabel: (LabelTarget) -> Unit,
    modifier: Modifier = Modifier,
) {
    val context = LocalContext.current
    val scope = rememberCoroutineScope()
    val zoneId = remember { ZoneId.systemDefault() }
    val audioPlayer = remember { ClipAudioPlayer() }

    var rows by remember { mutableStateOf<List<ConversationSummaryRow>>(emptyList()) }
    var loadedDate by remember { mutableStateOf<LocalDate?>(null) }
    var isRefreshing by remember { mutableStateOf(false) }
    var playingClipId by remember { mutableStateOf<String?>(null) }
    var loadSeq by remember { mutableStateOf(0) }
    var playbackSeq by remember { mutableStateOf(0) }

    fun stopPlayback() {
        playbackSeq += 1
        audioPlayer.stop()
        playingClipId = null
    }

    DisposableEffect(Unit) {
        onDispose { stopPlayback() }
    }

    fun loadDay(date: LocalDate) {
        if (loadedDate != date) {
            rows = emptyList()
            loadedDate = date
        }
        if (apiToken.isBlank()) {
            rows = emptyList()
            return
        }
        val reqId = ++loadSeq
        val params = DayViewMapper.buildQueryParams(date, zoneId)
        scope.launch {
            isRefreshing = true
            api.fetchConversations(serverUrl, apiToken, params.date, params.tzOffsetMinutes)
                .onSuccess { convs ->
                    if (reqId == loadSeq) {
                        rows = DayViewMapper.toSummaryRows(convs, zoneId)
                    }
                }
                .onFailure { err ->
                    if (reqId == loadSeq) {
                        onStatusChange(err.message ?: "Failed to load conversations")
                    }
                }
            if (reqId == loadSeq) {
                isRefreshing = false
            }
        }
    }

    LaunchedEffect(selectedDate, apiToken, serverUrl, refreshSignal) {
        loadDay(selectedDate)
    }

    val activeConversation: ConversationDto? = remember(rows, selectedConversationKey) {
        selectedConversationKey?.let { key -> rows.firstOrNull { it.key == key }?.conversation }
    }

    if (activeConversation != null) {
        val closeDetail = {
            stopPlayback()
            onSelectedConversationKeyChange(null)
        }
        BackHandler(onBack = closeDetail)
        ConversationDetailView(
            conversation = activeConversation,
            zoneId = zoneId,
            playingClipId = playingClipId,
            onBack = closeDetail,
            onPlayToggle = { clipId ->
                if (playingClipId == clipId) {
                    stopPlayback()
                } else {
                    val reqId = ++playbackSeq
                    audioPlayer.stop()
                    playingClipId = clipId
                    scope.launch {
                        api.downloadClipAudio(serverUrl, apiToken, clipId, context.cacheDir)
                            .onSuccess { file ->
                                if (reqId != playbackSeq) {
                                    file.delete()
                                    return@onSuccess
                                }
                                audioPlayer.play(
                                    file = file,
                                    onComplete = {
                                        if (reqId == playbackSeq) playingClipId = null
                                    },
                                    onError = { msg ->
                                        if (reqId == playbackSeq) {
                                            playingClipId = null
                                            onStatusChange(msg)
                                        }
                                    },
                                )
                            }
                            .onFailure { err ->
                                if (reqId == playbackSeq) {
                                    playingClipId = null
                                    onStatusChange(err.message ?: "Audio download failed")
                                }
                            }
                    }
                }
            },
            onRequestLabel = onRequestLabel,
            modifier = modifier,
        )
        return
    }

    Column(modifier = modifier.fillMaxSize()) {
        // Day picker bar: previous day / date dialog / next day
        Row(
            modifier = Modifier.fillMaxWidth(),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.SpaceBetween,
        ) {
            OutlinedButton(onClick = {
                onSelectedDateChange(selectedDate.minusDays(1))
                onSelectedConversationKeyChange(null)
            }) {
                Text("< Prev")
            }

            TextButton(onClick = {
                DatePickerDialog(
                    context,
                    { _, year, month, dayOfMonth ->
                        onSelectedDateChange(LocalDate.of(year, month + 1, dayOfMonth))
                        onSelectedConversationKeyChange(null)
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
                    onSelectedDateChange(selectedDate.plusDays(1))
                    onSelectedConversationKeyChange(null)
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
            modifier = Modifier.weight(1f).fillMaxWidth(),
        ) {
            if (rows.isEmpty() && !isRefreshing) {
                Box(
                    modifier = Modifier.fillMaxSize(),
                    contentAlignment = Alignment.Center,
                ) {
                    Text(
                        text = if (apiToken.isBlank()) {
                            "Configure server URL and API token in the Timeline tab"
                        } else {
                            "No conversations recorded on $selectedDate"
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
                    items(rows, key = { it.key }) { row ->
                        Card(
                            modifier = Modifier
                                .fillMaxWidth()
                                .clickable { onSelectedConversationKeyChange(row.key) },
                        ) {
                            Column(Modifier.padding(12.dp)) {
                                Row(
                                    modifier = Modifier.fillMaxWidth(),
                                    horizontalArrangement = Arrangement.SpaceBetween,
                                ) {
                                    Text(row.timeRange, style = MaterialTheme.typography.titleSmall)
                                    Text(
                                        "${row.durationLabel} · ${row.segmentCount} seg",
                                        style = MaterialTheme.typography.labelSmall,
                                    )
                                }
                                Spacer(Modifier.height(4.dp))
                                Text(
                                    row.speakersSummary,
                                    style = MaterialTheme.typography.labelMedium,
                                    color = MaterialTheme.colorScheme.primary,
                                )
                                Spacer(Modifier.height(4.dp))
                                Text(
                                    row.previewText,
                                    style = MaterialTheme.typography.bodyMedium,
                                    maxLines = 2,
                                    overflow = TextOverflow.Ellipsis,
                                )
                            }
                        }
                    }
                }
            }
        }
    }
}

@Composable
private fun ConversationDetailView(
    conversation: ConversationDto,
    zoneId: ZoneId,
    playingClipId: String?,
    onBack: () -> Unit,
    onPlayToggle: (String) -> Unit,
    onRequestLabel: (LabelTarget) -> Unit,
    modifier: Modifier = Modifier,
) {
    Column(modifier = modifier.fillMaxSize()) {
        Row(
            modifier = Modifier.fillMaxWidth(),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.SpaceBetween,
        ) {
            TextButton(onClick = onBack) {
                Text("< Back to day")
            }
            Text(
                "${DayViewMapper.formatLocalTime(conversation.startedAt, zoneId)} · ${DayViewMapper.formatDuration(conversation.startedAt, conversation.endedAt)}",
                style = MaterialTheme.typography.labelMedium,
            )
        }

        Spacer(Modifier.height(8.dp))

        LazyColumn(
            modifier = Modifier.weight(1f).fillMaxWidth(),
            verticalArrangement = Arrangement.spacedBy(8.dp),
        ) {
            items(conversation.segments, key = { it.id }) { seg ->
                Card(modifier = Modifier.fillMaxWidth()) {
                    Column(Modifier.padding(12.dp)) {
                        Row(
                            modifier = Modifier.fillMaxWidth(),
                            verticalAlignment = Alignment.CenterVertically,
                            horizontalArrangement = Arrangement.SpaceBetween,
                        ) {
                            val speakerHeader = if (seg.suggestedName != null) {
                                "${seg.speakerLabel} (${seg.suggestedName}?)"
                            } else {
                                seg.speakerLabel
                            }
                            Text(
                                speakerHeader,
                                style = MaterialTheme.typography.titleSmall,
                                color = MaterialTheme.colorScheme.primary,
                            )
                            Text(
                                DayViewMapper.formatLocalTime(seg.capturedAt, zoneId),
                                style = MaterialTheme.typography.labelSmall,
                            )
                        }
                        Spacer(Modifier.height(4.dp))
                        Text(seg.text, style = MaterialTheme.typography.bodyMedium)
                        Spacer(Modifier.height(6.dp))
                        Row(
                            horizontalArrangement = Arrangement.spacedBy(8.dp),
                            verticalAlignment = Alignment.CenterVertically,
                        ) {
                            if (seg.clipId != null) {
                                OutlinedButton(onClick = { onPlayToggle(seg.clipId) }) {
                                    Text(if (playingClipId == seg.clipId) "Stop" else "Play")
                                }
                            }
                            if (DayViewMapper.isUnknownSpeaker(seg.speakerLabel) || seg.suggestedName != null) {
                                TextButton(
                                    onClick = {
                                        onRequestLabel(
                                            LabelTarget(
                                                clusterId = seg.clusterId,
                                                speakerLabel = seg.speakerLabel,
                                                suggestedName = seg.suggestedName,
                                            ),
                                        )
                                    },
                                ) {
                                    Text("Label voice")
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}
