package com.ilopezluna.murmur.audio

/**
 * Classifies a single 16 kHz mono PCM frame as speech or non-speech.
 */
fun interface FrameSpeechDetector {
    fun isSpeech(frame: ShortArray): Boolean
}

/**
 * Buffers speech frames detected by a VAD (e.g., Silero VAD) with a generous pre-roll ring buffer
 * so utterance onsets are never clipped, a natural-pause hangover so sentences stay intact,
 * and a maximum duration cap to bound upload size.
 *
 * Defaults target 512-sample frames (32 ms at 16 kHz):
 * - [preRollFrames] = 20 (~640 ms)
 * - [minSpeechFrames] = 3 (~96 ms)
 * - [hangoverFrames] = 50 (~1.60 s)
 * - [maxSpeechFrames] = 1_875 (~60 s)
 */
class SpeechSegmenter(
    private val detector: FrameSpeechDetector,
    private val preRollFrames: Int = 20,
    private val minSpeechFrames: Int = 3,
    private val hangoverFrames: Int = 50,
    private val maxSpeechFrames: Int = 1_875,
) {
    init {
        require(preRollFrames >= 0) { "preRollFrames ($preRollFrames) must be >= 0" }
        require(minSpeechFrames >= 1) { "minSpeechFrames ($minSpeechFrames) must be >= 1" }
        require(hangoverFrames >= 0) { "hangoverFrames ($hangoverFrames) must be >= 0" }
        require(maxSpeechFrames >= minSpeechFrames) {
            "maxSpeechFrames ($maxSpeechFrames) must be >= minSpeechFrames ($minSpeechFrames)"
        }
    }

    private val preRollBuffer = ArrayDeque<ShortArray>(preRollFrames.coerceAtLeast(1))
    private val activeBuffer = ArrayList<Short>()
    private var inSpeech = false
    private var bufferedFrames = 0
    private var speechFrames = 0
    private var silenceFrames = 0
    private var continuationFromSplit = false

    /**
     * Feeds a PCM frame (e.g. 512 samples = 32 ms at 16 kHz).
     * Returns a completed speech clip when the speaker pauses or the max clip duration is reached.
     */
    fun feedFrame(frame: ShortArray): ShortArray? {
        if (frame.isEmpty()) return null

        if (detector.isSpeech(frame)) {
            if (!inSpeech) {
                inSpeech = true
                drainPreRollIntoActive()
            }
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
            return null
        }

        recordPreRoll(frame)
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

    private fun recordPreRoll(frame: ShortArray) {
        if (preRollFrames == 0) return
        if (preRollBuffer.size == preRollFrames) {
            preRollBuffer.removeFirst()
        }
        preRollBuffer.addLast(frame.copyOf())
    }

    private fun drainPreRollIntoActive() {
        while (preRollBuffer.isNotEmpty() && bufferedFrames < maxSpeechFrames - 1) {
            appendFrame(preRollBuffer.removeFirst())
        }
        preRollBuffer.clear()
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
        preRollBuffer.clear()
        inSpeech = false
        bufferedFrames = 0
        speechFrames = 0
        silenceFrames = 0
        continuationFromSplit = false
    }
}
