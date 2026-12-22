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
            "2026-12-22T10-01-00Z_b.wav",
            "2026-12-22T10-02-00Z_c.wav",
            "2026-12-22T10-03-00Z_d.wav",
        )
        names.forEach { File(dir, it).writeText("wav") }
        File(dir, "keep.tmp").writeText("ignored")

        CaptureService.enforcePendingClipLimit(dir, maxChunksToKeep = 2)

        val remainingWavs = dir.listFiles { f -> f.extension == "wav" }
            ?.map { it.name }
            ?.sorted()
        assertEquals(
            listOf("2026-12-22T10-02-00Z_c.wav", "2026-12-22T10-03-00Z_d.wav"),
            remainingWavs,
        )
        assertEquals(true, File(dir, "keep.tmp").exists())
    }
}
