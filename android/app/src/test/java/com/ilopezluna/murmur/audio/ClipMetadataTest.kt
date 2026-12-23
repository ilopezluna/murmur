package com.ilopezluna.murmur.audio

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.File
import java.util.TimeZone

class ClipMetadataTest {
    @get:Rule
    val tempFolder = TemporaryFolder()

    @Test
    fun capturesFirstSampleTimestampDurationRmsAndTimezoneAndRoundTripsSidecar() {
        val dir = tempFolder.newFolder("meta")
        val clipFile = File(dir, "clip-1.opus")
        // 1 second of constant half-scale PCM16 (16384 -> normalized 0.5, RMS = 0.5).
        val samples = ShortArray(16_000) { 16_384 }
        val endMs = 1_780_300_010_000L
        val tz = TimeZone.getTimeZone("GMT+02:00")

        val meta = ClipMetadata.fromSamples(samples, sampleRate = 16_000, endEpochMs = endMs, timeZone = tz)
        assertEquals(endMs - 1_000L, meta.capturedAtMs)
        assertEquals(1_000L, meta.durationMs)
        assertTrue(kotlin.math.abs(meta.meanRms - 0.5) < 0.001)
        assertEquals(120, meta.tzOffsetMinutes)

        meta.writeSidecar(clipFile)
        val loaded = ClipMetadata.readSidecar(clipFile)
        assertNotNull(loaded)
        assertEquals(meta.capturedAtMs, loaded!!.capturedAtMs)
        assertEquals(meta.durationMs, loaded.durationMs)
        assertEquals(meta.tzOffsetMinutes, loaded.tzOffsetMinutes)
        assertTrue(kotlin.math.abs(loaded.meanRms - meta.meanRms) < 0.0001)

        ClipMetadata.deleteSidecar(clipFile)
        assertNull(ClipMetadata.readSidecar(clipFile))
    }
}
