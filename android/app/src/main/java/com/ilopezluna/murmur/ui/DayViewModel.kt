package com.ilopezluna.murmur.ui

import com.ilopezluna.murmur.network.ConversationDto
import java.time.Duration
import java.time.Instant
import java.time.LocalDate
import java.time.ZoneId
import java.time.format.DateTimeFormatter

data class ConversationQueryParams(
    val date: String,
    val tzOffsetMinutes: Int,
)

data class ConversationSummaryRow(
    val key: String,
    val timeRange: String,
    val durationLabel: String,
    val speakersSummary: String,
    val previewText: String,
    val segmentCount: Int,
    val conversation: ConversationDto,
)

/**
 * Pure Kotlin state mapping and formatting helpers for the Android Day View.
 */
object DayViewMapper {
    private val timeFormatter: DateTimeFormatter = DateTimeFormatter.ofPattern("HH:mm")

    fun buildQueryParams(
        date: LocalDate,
        zoneId: ZoneId = ZoneId.systemDefault(),
    ): ConversationQueryParams {
        val offsetMinutes = zoneId.rules.getOffset(date.atStartOfDay(zoneId).toInstant()).totalSeconds / 60
        return ConversationQueryParams(
            date = date.toString(),
            tzOffsetMinutes = offsetMinutes,
        )
    }

    fun formatLocalTime(isoUtc: String, zoneId: ZoneId = ZoneId.systemDefault()): String =
        runCatching {
            Instant.parse(isoUtc).atZone(zoneId).format(timeFormatter)
        }.getOrDefault(isoUtc)

    fun formatDuration(startedAtIso: String, endedAtIso: String): String {
        val secs = runCatching {
            val start = Instant.parse(startedAtIso)
            val end = Instant.parse(endedAtIso)
            Duration.between(start, end).seconds.coerceAtLeast(0L)
        }.getOrDefault(0L)

        val hours = secs / 3600
        val minutes = (secs % 3600) / 60
        val remSecs = secs % 60
        return when {
            hours > 0 -> "${hours}h ${minutes}m"
            minutes > 0 -> "${minutes}m ${remSecs}s"
            else -> "${remSecs}s"
        }
    }

    fun isUnknownSpeaker(speakerLabel: String): Boolean =
        speakerLabel.startsWith("Unknown #")

    fun toSummaryRow(
        conversation: ConversationDto,
        zoneId: ZoneId = ZoneId.systemDefault(),
    ): ConversationSummaryRow {
        val startTime = formatLocalTime(conversation.startedAt, zoneId)
        val endTime = formatLocalTime(conversation.endedAt, zoneId)
        val timeRange = if (startTime == endTime) startTime else "$startTime – $endTime"
        val speakers = conversation.participants
            .map { it.speakerLabel }
            .distinct()
            .joinToString(", ")
            .ifBlank { "Unknown" }
        val preview = conversation.segments.firstOrNull()?.text?.trim().orEmpty()
        val key = "${conversation.startedAt}_${conversation.segments.firstOrNull()?.id ?: 0}"
        return ConversationSummaryRow(
            key = key,
            timeRange = timeRange,
            durationLabel = formatDuration(conversation.startedAt, conversation.endedAt),
            speakersSummary = speakers,
            previewText = preview,
            segmentCount = conversation.segments.size,
            conversation = conversation,
        )
    }

    fun toSummaryRows(
        conversations: List<ConversationDto>,
        zoneId: ZoneId = ZoneId.systemDefault(),
    ): List<ConversationSummaryRow> = conversations.map { toSummaryRow(it, zoneId) }
}
