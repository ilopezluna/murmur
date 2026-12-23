package com.ilopezluna.murmur.audio

import com.ilopezluna.murmur.network.MurmurApiClient
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.File
import kotlin.math.PI
import kotlin.math.sin

class OpusEncoderTest {
    @get:Rule
    val tempFolder = TemporaryFolder()

    private fun syntheticSpeechLikeSignal(durationSeconds: Int): ShortArray {
        val count = durationSeconds * OpusEncoder.SAMPLE_RATE
        return ShortArray(count) { i ->
            val t = i.toDouble() / OpusEncoder.SAMPLE_RATE
            val fundamental = sin(2.0 * PI * 180.0 * t)
            val formant = 0.5 * sin(2.0 * PI * 650.0 * t)
            val envelope = 0.5 + 0.5 * sin(2.0 * PI * 3.0 * t)
            ((fundamental + formant) * envelope * 8_000.0).toInt().toShort()
        }
    }

    @Test
    fun encodedOutputIsUnderFifteenPercentOfWavForTenSecondSignal() {
        val dir = tempFolder.newFolder("clips")
        val samples = syntheticSpeechLikeSignal(durationSeconds = 10)

        val wavRef = File(dir, "ref.wav")
        WavWriter.writePcm16(wavRef, samples)

        // Fake 32 kbps Ogg Opus backend (MediaCodec is unavailable on host JVM unit tests).
        val fakeBackend = OpusCodecBackend { pcm, sampleRate, bitrateBps, outFile ->
            val durationSecs = pcm.size.toDouble() / sampleRate
            val payloadBytes = (durationSecs * bitrateBps / 8.0).toInt()
            val header = "OggS".toByteArray(Charsets.US_ASCII)
            outFile.writeBytes(header + ByteArray(payloadBytes))
            true
        }

        val encoder = OpusEncoder(backend = fakeBackend)
        val encoded = encoder.writeClip(dir, "clip-10s", samples)

        assertEquals("opus", encoded.extension)
        assertTrue(encoded.length() > 0)
        val ratio = encoded.length().toDouble() / wavRef.length().toDouble()
        assertTrue("expected < 15% of WAV size, got ${ratio * 100}%", ratio < 0.15)
        assertEquals("audio/ogg", MurmurApiClient.clipContentType(encoded))
    }

    @Test
    fun fallsBackToWavWhenEncoderUnavailable() {
        val dir = tempFolder.newFolder("clips-fallback")
        val samples = syntheticSpeechLikeSignal(durationSeconds = 1)
        val unavailable = OpusCodecBackend { _, _, _, outFile ->
            // Simulate partial file written before encoder failure.
            outFile.writeBytes(byteArrayOf(1, 2, 3))
            false
        }

        val encoder = OpusEncoder(backend = unavailable)
        val written = encoder.writeClip(dir, "clip-fallback", samples)

        assertEquals("wav", written.extension)
        assertFalse(File(dir, "clip-fallback.opus").exists())
        val bytes = written.readBytes()
        assertEquals("RIFF", String(bytes, 0, 4, Charsets.US_ASCII))
        assertEquals("WAVE", String(bytes, 8, 4, Charsets.US_ASCII))
        assertEquals(44 + samples.size * 2, bytes.size)
        assertEquals("audio/wav", MurmurApiClient.clipContentType(written))
    }

    @Test
    fun pendingClipHelpersRecognizeOpusAndLegacyWav() {
        val dir = tempFolder.newFolder("mixed")
        val opus = File(dir, "a.opus").apply { writeBytes(byteArrayOf(1)) }
        val wav = File(dir, "b.wav").apply { writeBytes(byteArrayOf(1)) }
        val tmp = File(dir, "c.tmp").apply { writeBytes(byteArrayOf(1)) }

        assertTrue(OpusEncoder.isSupportedClipFile(opus))
        assertTrue(OpusEncoder.isSupportedClipFile(wav))
        assertFalse(OpusEncoder.isSupportedClipFile(tmp))
    }
}
