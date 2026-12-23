package com.ilopezluna.murmur.network

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class TimelinePaginationTest {
    private fun entry(id: Int) = TimelineEntry(
        id = id,
        clusterId = "Unknown #1",
        speakerLabel = "Unknown #1",
        suggestedName = null,
        text = "Text $id",
        recordedAt = "2026-12-22T20:00:00Z",
    )

    @Test
    fun buildTimelineUrlIncludesPaginationAndSpeakerParameters() {
        assertEquals(
            "https://mac.ts.net/api/timeline?limit=21",
            MurmurApiClient.buildTimelineUrl("https://mac.ts.net", limit = 21, offset = 0),
        )
        assertEquals(
            "https://mac.ts.net/api/timeline?speaker=Daniela&limit=21&offset=20",
            MurmurApiClient.buildTimelineUrl(
                "https://mac.ts.net",
                speakerFilter = " Daniela ",
                limit = 21,
                offset = 20,
            ),
        )
    }

    @Test
    fun sliceTimelinePageDetectsNextPageWithoutExceedingPageSize() {
        val exact = MurmurApiClient.sliceTimelinePage(listOf(entry(3), entry(2)), page = 0, pageSize = 2)
        assertEquals(listOf(3, 2), exact.entries.map { it.id })
        assertFalse(exact.hasNextPage)

        val withMore = MurmurApiClient.sliceTimelinePage(
            listOf(entry(3), entry(2), entry(1)),
            page = 0,
            pageSize = 2,
        )
        assertEquals(listOf(3, 2), withMore.entries.map { it.id })
        assertTrue(withMore.hasNextPage)
    }

    @Test
    fun pageQueryParamsClampsPageSizeBelowServerCap() {
        val clamped = MurmurApiClient.pageQueryParams(page = 2, pageSize = 200)
        assertEquals(199, clamped.pageSize)
        assertEquals(200, clamped.limit)
        assertEquals(398, clamped.offset)

        val min = MurmurApiClient.pageQueryParams(page = -1, pageSize = 0)
        assertEquals(0, min.page)
        assertEquals(1, min.pageSize)
        assertEquals(2, min.limit)
        assertEquals(0, min.offset)
    }
}
