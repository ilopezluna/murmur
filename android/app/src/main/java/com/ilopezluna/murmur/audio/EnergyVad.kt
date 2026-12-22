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
    private var bufferedFrames = 0
    private var speechFrames = 0
    private var silenceFrames = 0
    private var continuationFromSplit = false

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
            appendFrame(frame)
            if (bufferedFrames >= maxSpeechFrames) {
                return splitAtLimit()
            }
            return null
        }

        if (inSpeech) {
            silenceFrames += 1
            appendFrame(frame)
            if (silenceFrames > hangoverFrames) {
                return flush()
            }
            if (bufferedFrames >= maxSpeechFrames) {
                return splitAtLimit()
            }
        }

        return null
    }

    /** Flushes any buffered speech clip when recording stops. */
    fun flush(): ShortArray? {
        val result = if (isAcceptedSpeech()) {
            activeBuffer.toShortArray()
        } else {
            null
        }
        resetState()
        return result
    }

    private fun appendFrame(frame: ShortArray) {
        for (s in frame) activeBuffer.add(s)
        bufferedFrames += 1
    }

    private fun isAcceptedSpeech(): Boolean =
        inSpeech && (speechFrames >= minSpeechFrames || (continuationFromSplit && speechFrames > 0))

    private fun splitAtLimit(): ShortArray? {
        if (!isAcceptedSpeech()) {
            resetState()
            return null
        }
        val clip = activeBuffer.toShortArray()
        activeBuffer.clear()
        bufferedFrames = 0
        speechFrames = 0
        silenceFrames = 0
        inSpeech = true
        continuationFromSplit = true
        return clip
    }

    private fun resetState() {
        activeBuffer.clear()
        inSpeech = false
        bufferedFrames = 0
        speechFrames = 0
        silenceFrames = 0
        continuationFromSplit = false
    }
}
