package com.ilopezluna.murmur.audio

import kotlin.math.sqrt

/**
 * Lightweight on-device RMS energy VAD so silence is never stored or uploaded.
 */
class EnergyVad(
    private val rmsThreshold: Float = 0.02f,
    private val minSpeechFrames: Int = 5,
    private val hangoverFrames: Int = 10,
    private val maxSpeechFrames: Int = 2_000,
) {
    init {
        require(maxSpeechFrames >= minSpeechFrames) {
            "maxSpeechFrames ($maxSpeechFrames) must be >= minSpeechFrames ($minSpeechFrames)"
        }
    }
    private val activeBuffer = ArrayList<Short>()
    private var inSpeech = false
    private var speechFrames = 0
    private var silenceFrames = 0

    /**
     * Feeds a 30 ms frame (480 samples at 16 kHz).
     * Returns a completed speech clip when a speaker pauses, or `null` otherwise.
     */
    fun feedFrame(frame: ShortArray): ShortArray? {
        if (frame.isEmpty()) return null

        var sumSquares = 0.0
        for (sample in frame) {
            val normalized = sample / 32768.0
            sumSquares += normalized * normalized
        }
        val rms = sqrt(sumSquares / frame.size).toFloat()

        if (rms >= rmsThreshold) {
            inSpeech = true
            speechFrames += 1
            silenceFrames = 0
            for (s in frame) activeBuffer.add(s)
            if (speechFrames >= maxSpeechFrames) {
                return flush()
            }
            return null
        }

        if (inSpeech) {
            silenceFrames += 1
            for (s in frame) activeBuffer.add(s)
            if (silenceFrames > hangoverFrames) {
                return flush()
            }
        }

        return null
    }

    /** Flushes any buffered speech clip when recording stops. */
    fun flush(): ShortArray? {
        val result = if (inSpeech && speechFrames >= minSpeechFrames) {
            activeBuffer.toShortArray()
        } else {
            null
        }
        activeBuffer.clear()
        inSpeech = false
        speechFrames = 0
        silenceFrames = 0
        return result
    }
}
