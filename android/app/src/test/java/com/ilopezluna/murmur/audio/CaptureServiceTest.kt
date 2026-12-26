package com.ilopezluna.murmur.audio

import org.junit.Assert.assertEquals
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.File

class CaptureServiceTest {
    @get:Rule
    val tempFolder = TemporaryFolder()

    @Test
    fun enforcePendingClipLimitEvictsOldestWavFilesFirst() {
        val dir = tempFolder.newFolder("pending_clips")
        val names = listOf(
            "2026-12-22T10-00-00Z_a.wav",
            "2026-12-22T10-01-00Z_b.opus",
            "2026-12-22T10-02-00Z_c.wav",
            "2026-12-22T10-03-00Z_d.opus",
        )
        names.forEach { File(dir, it).writeText("audio") }
        File(dir, "keep.tmp").writeText("ignored")

        CaptureService.enforcePendingClipLimit(dir, maxChunksToKeep = 2)

        val remaining = dir.listFiles { f -> OpusEncoder.isSupportedClipFile(f) }
            ?.map { it.name }
            ?.sorted()
        assertEquals(
            listOf("2026-12-22T10-02-00Z_c.wav", "2026-12-22T10-03-00Z_d.opus"),
            remaining,
        )
        assertEquals(true, File(dir, "keep.tmp").exists())
    }

    @Test
    fun computeBackoffMsScalesExponentiallyAndCapsAtSixtySeconds() {
        assertEquals(0L, CaptureService.computeBackoffMs(0))
        assertEquals(5_000L, CaptureService.computeBackoffMs(1))
        assertEquals(10_000L, CaptureService.computeBackoffMs(2))
        assertEquals(20_000L, CaptureService.computeBackoffMs(3))
        assertEquals(40_000L, CaptureService.computeBackoffMs(4))
        assertEquals(60_000L, CaptureService.computeBackoffMs(5))
        assertEquals(60_000L, CaptureService.computeBackoffMs(20))
    }
}
