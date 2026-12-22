package com.ilopezluna.murmur.audio

import java.io.File
import java.io.FileOutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder

/**
 * Writes 16 kHz mono 16-bit PCM WAV files compatible with `murmur-server`.
 */
object WavWriter {
    const val SAMPLE_RATE = 16_000
    private const val CHANNELS: Short = 1
    private const val BITS_PER_SAMPLE: Short = 16

    fun writePcm16(outputFile: File, samples: ShortArray) {
        val dataSize = samples.size * 2
        val header = ByteBuffer.allocate(44).order(ByteOrder.LITTLE_ENDIAN).apply {
            put("RIFF".toByteArray(Charsets.US_ASCII))
            putInt(36 + dataSize)
            put("WAVE".toByteArray(Charsets.US_ASCII))
            put("fmt ".toByteArray(Charsets.US_ASCII))
            putInt(16) // PCM subchunk size
            putShort(1) // PCM format
            putShort(CHANNELS)
            putInt(SAMPLE_RATE)
            putInt(SAMPLE_RATE * CHANNELS * (BITS_PER_SAMPLE / 8))
            putShort((CHANNELS * (BITS_PER_SAMPLE / 8)).toShort())
            putShort(BITS_PER_SAMPLE)
            put("data".toByteArray(Charsets.US_ASCII))
            putInt(dataSize)
        }

        val pcmBytes = ByteBuffer.allocate(dataSize).order(ByteOrder.LITTLE_ENDIAN)
        for (sample in samples) {
            pcmBytes.putShort(sample)
        }

        FileOutputStream(outputFile).use { out ->
            out.write(header.array())
            out.write(pcmBytes.array())
        }
    }
}
