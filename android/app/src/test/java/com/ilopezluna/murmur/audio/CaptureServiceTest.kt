package com.ilopezluna.murmur.audio

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.File
import java.util.concurrent.CountDownLatch
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit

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

    @Test
    fun enqueueClipEncodeRunsOffCallerThreadAndPreservesMetadataTimestamp() {
        val dir = tempFolder.newFolder("pending_clips")
        val blockEncoder = CountDownLatch(1)
        val savedLatch = CountDownLatch(1)
        val encoder = OpusEncoder(backend = { _, _, _, outFile ->
            blockEncoder.await(5, TimeUnit.SECONDS)
            outFile.writeBytes(byteArrayOf(0x4f, 0x67, 0x67, 0x53)) // "OggS"
            true
        })
        val executor = Executors.newSingleThreadExecutor()
        val capturedAtMs = 1_766_599_850_068L
        val metadata = ClipMetadata(
            capturedAtMs = capturedAtMs,
            durationMs = 1_000L,
            meanRms = 0.05,
            tzOffsetMinutes = 60,
        )

        try {
            // Must return immediately even while the encoder is blocked on blockEncoder.
            CaptureService.enqueueClipEncode(
                executor = executor,
                clipsDir = dir,
                samples = ShortArray(160) { 1000 },
                metadata = metadata,
                encoder = encoder,
                onSaved = { savedLatch.countDown() },
            )
            assertEquals(1L, savedLatch.count)

            blockEncoder.countDown()
            assertTrue("encoder should finish saving clip", savedLatch.await(5, TimeUnit.SECONDS))

            val clips = dir.listFiles { f -> OpusEncoder.isSupportedClipFile(f) }.orEmpty()
            assertEquals(1, clips.size)
            val savedMeta = ClipMetadata.readSidecar(clips[0])
            assertEquals(capturedAtMs, savedMeta?.capturedAtMs)
        } finally {
            blockEncoder.countDown()
            executor.shutdownNow()
        }
    }
}
