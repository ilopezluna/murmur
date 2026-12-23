package com.ilopezluna.murmur.ui

import com.ilopezluna.murmur.network.ConversationDto
import com.ilopezluna.murmur.network.ConversationParticipantDto
import com.ilopezluna.murmur.network.ConversationSegmentDto
import com.ilopezluna.murmur.network.MurmurApiClient
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import java.time.LocalDate
import java.time.ZoneOffset

class DayViewModelTest {
    @Test
    fun buildQueryParamsAndUrlMapDateAndTimezoneOffset() {
        val date = LocalDate.of(2026, 6, 1)
        val params = DayViewMapper.buildQueryParams(date, ZoneOffset.ofHours(2))
        assertEquals("2026-06-01", params.date)
        assertEquals(120, params.tzOffsetMinutes)

        val url = MurmurApiClient.buildConversationsUrl(
            "https://mac.ts.net",
            params.date,
            params.tzOffsetMinutes,
        )
        assertEquals(
            "https://mac.ts.net/api/conversations?date=2026-06-01&tz_offset_minutes=120",
            url,
        )

        val negParams = DayViewMapper.buildQueryParams(date, ZoneOffset.ofHours(-5))
        assertEquals(-300, negParams.tzOffsetMinutes)
    }

    @Test
    fun toSummaryRowFormatsLocalTimeRangeDurationSpeakersAndPreview() {
        val conv = ConversationDto(
            startedAt = "2026-06-01T08:00:00Z",
            endedAt = "2026-06-01T08:05:12Z",
            participants = listOf(
                ConversationParticipantDto("c1", "Speaker A"),
                ConversationParticipantDto("c2", "Unknown #2"),
                ConversationParticipantDto("c1", "Speaker A"),
            ),
            segments = listOf(
                ConversationSegmentDto(
                    id = 10,
                    clusterId = "c1",
                    speakerLabel = "Speaker A",
                    suggestedName = null,
                    text = "Good morning, ready for coffee?",
                    capturedAt = "2026-06-01T08:00:00Z",
                    durationMs = 4_000,
                    clipId = "clip-10",
                ),
                ConversationSegmentDto(
                    id = 11,
                    clusterId = "c2",
                    speakerLabel = "Unknown #2",
                    suggestedName = "Speaker B",
                    text = "Yes, let's go!",
                    capturedAt = "2026-06-01T08:05:00Z",
                    durationMs = 12_000,
                    clipId = "clip-11",
                ),
            ),
        )

        val row = DayViewMapper.toSummaryRow(conv, ZoneOffset.ofHours(2))
        assertEquals("10:00 – 10:05", row.timeRange)
        assertEquals("5m 12s", row.durationLabel)
        assertEquals("Speaker A, Unknown #2", row.speakersSummary)
        assertEquals("Good morning, ready for coffee?", row.previewText)
        assertEquals(2, row.segmentCount)
    }

    @Test
    fun formatDurationHandlesSecondsMinutesAndHours() {
        assertEquals("42s", DayViewMapper.formatDuration("2026-06-01T10:00:00Z", "2026-06-01T10:00:42Z"))
        assertEquals("3m 5s", DayViewMapper.formatDuration("2026-06-01T10:00:00Z", "2026-06-01T10:03:05Z"))
        assertEquals("1h 15m", DayViewMapper.formatDuration("2026-06-01T10:00:00Z", "2026-06-01T11:15:30Z"))
    }

    @Test
    fun isUnknownSpeakerIdentifiesUnlabelledClusters() {
        assertTrue(DayViewMapper.isUnknownSpeaker("Unknown #1"))
        assertFalse(DayViewMapper.isUnknownSpeaker("Speaker A"))
    }
}
