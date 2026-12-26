package com.ilopezluna.murmur.network

import com.ilopezluna.murmur.ui.ClipsFormatter
import org.junit.Assert.assertEquals
import org.junit.Test
import java.time.LocalDate
import java.time.ZoneId

class ClipsApiTest {
    @Test
    fun buildsClipsDayUrlWithDateAndTimezoneOffset() {
        val url = MurmurApiClient.buildClipsUrl("https://mac.ts.net", "2026-12-26", 60)
        assertEquals("https://mac.ts.net/api/clips?date=2026-12-26&tz_offset_minutes=60", url)
    }

    @Test
    fun buildsClipAndAudioStreamUrls() {
        assertEquals(
            "https://mac.ts.net/api/clips/clip-001",
            MurmurApiClient.buildClipUrl("https://mac.ts.net", "clip-001"),
        )
        assertEquals(
            "https://mac.ts.net/api/clips/clip-001/audio",
            MurmurApiClient.buildClipAudioUrl("https://mac.ts.net", "clip-001"),
        )
    }

    @Test
    fun formatsLocalTimeDurationAndSize() {
        val zone = ZoneId.of("UTC+01:00")
        assertEquals("11:30:05", ClipsFormatter.formatLocalTime("2026-12-26T10:30:05.000Z", zone))
        assertEquals("4s", ClipsFormatter.formatDurationMs(4_200L))
        assertEquals("1m 5s", ClipsFormatter.formatDurationMs(65_000L))
        assertEquals("1:05", ClipsFormatter.formatClockMs(65_000))
        assertEquals("60", ClipsFormatter.tzOffsetMinutes(LocalDate.of(2026, 12, 26), zone).toString())
        assertEquals("12 KB", ClipsFormatter.formatSizeBytes(12_288L))
    }
}
