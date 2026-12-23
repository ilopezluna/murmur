package com.ilopezluna.murmur.audio

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Test

class SpeechSegmenterTest {
    private val frameSize = 512

    private fun frameOf(value: Short): ShortArray = ShortArray(frameSize) { value }

    private val nonZeroDetector = FrameSpeechDetector { frame -> frame.any { it != 0.toShort() } }

    @Test
    fun silenceNeverEmitsClipAndSpeechEmitsAfterHangover() {
        val segmenter = SpeechSegmenter(
            detector = nonZeroDetector,
            preRollFrames = 0,
            minSpeechFrames = 3,
            hangoverFrames = 2,
        )
        val silence = frameOf(0)
        val speech = frameOf(1000)

        assertNull(segmenter.feedFrame(silence))
        repeat(4) { assertNull(segmenter.feedFrame(speech)) }
        assertNull(segmenter.feedFrame(silence))
        assertNull(segmenter.feedFrame(silence))
        val clip = segmenter.feedFrame(silence)
        assertNotNull(clip)
        assertEquals(7 * frameSize, clip!!.size)
    }

    @Test
    fun preRollFramesArePrependedAndIsolatedFromCallerBufferReuse() {
        // Detector treats frames with first sample >= 100 as speech; pre-roll frames use small markers 1, 2, 3.
        val segmenter = SpeechSegmenter(
            detector = FrameSpeechDetector { it[0] >= 100 },
            preRollFrames = 2,
            minSpeechFrames = 2,
            hangoverFrames = 1,
        )

        // Reuse the same array across calls (just like AudioRecord.read).
        val reusable = ShortArray(frameSize)

        reusable.fill(1)
        assertNull(segmenter.feedFrame(reusable))
        reusable.fill(2)
        assertNull(segmenter.feedFrame(reusable))
        reusable.fill(3)
        assertNull(segmenter.feedFrame(reusable)) // evicts frame 1, keeps [2, 3]

        reusable.fill(100)
        assertNull(segmenter.feedFrame(reusable))
        reusable.fill(200)
        assertNull(segmenter.feedFrame(reusable))

        reusable.fill(0)
        assertNull(segmenter.feedFrame(reusable)) // silence 1 (<= hangover)
        val clip = segmenter.feedFrame(reusable) // silence 2 (> hangover) -> emits
        assertNotNull(clip)

        // Expect: pre-roll [2, 3] + speech [100, 200] + trailing silence [0, 0] = 6 frames.
        assertEquals(6 * frameSize, clip!!.size)
        assertArrayEquals(frameOf(2), clip.copyOfRange(0, frameSize))
        assertArrayEquals(frameOf(3), clip.copyOfRange(frameSize, 2 * frameSize))
        assertArrayEquals(frameOf(100), clip.copyOfRange(2 * frameSize, 3 * frameSize))
        assertArrayEquals(frameOf(200), clip.copyOfRange(3 * frameSize, 4 * frameSize))
    }

    @Test
    fun shortFalseTriggerBelowMinSpeechFramesIsDiscarded() {
        val segmenter = SpeechSegmenter(
            detector = nonZeroDetector,
            preRollFrames = 2,
            minSpeechFrames = 3,
            hangoverFrames = 1,
        )

        assertNull(segmenter.feedFrame(frameOf(0)))
        assertNull(segmenter.feedFrame(frameOf(500)))
        assertNull(segmenter.feedFrame(frameOf(500))) // only 2 speech frames (< 3)
        assertNull(segmenter.feedFrame(frameOf(0)))
        assertNull(segmenter.feedFrame(frameOf(0))) // exceeds hangover, discarded
    }

    @Test
    fun continuousSpeechSplitsAtMaxSpeechFrames() {
        val segmenter = SpeechSegmenter(
            detector = nonZeroDetector,
            preRollFrames = 0,
            minSpeechFrames = 3,
            hangoverFrames = 2,
            maxSpeechFrames = 5,
        )
        val speech = frameOf(1000)

        repeat(4) { assertNull(segmenter.feedFrame(speech)) }
        val firstClip = segmenter.feedFrame(speech)
        assertNotNull(firstClip)
        assertEquals(5 * frameSize, firstClip!!.size)

        repeat(4) { assertNull(segmenter.feedFrame(speech)) }
        val secondClip = segmenter.feedFrame(speech)
        assertNotNull(secondClip)
        assertEquals(5 * frameSize, secondClip!!.size)
    }

    @Test
    fun shortTailAfterForcedSplitIsPreserved() {
        val segmenter = SpeechSegmenter(
            detector = nonZeroDetector,
            preRollFrames = 0,
            minSpeechFrames = 3,
            hangoverFrames = 2,
            maxSpeechFrames = 5,
        )
        val speech = frameOf(1000)

        repeat(4) { assertNull(segmenter.feedFrame(speech)) }
        val firstClip = segmenter.feedFrame(speech)
        assertNotNull(firstClip)
        assertEquals(5 * frameSize, firstClip!!.size)

        // Only 1 more speech frame (< minSpeechFrames=3) before stopping.
        assertNull(segmenter.feedFrame(speech))
        val tailClip = segmenter.flush()
        assertNotNull(tailClip)
        assertEquals(1 * frameSize, tailClip!!.size)
    }

    @Test
    fun shortPausesCountTowardMaxClipLength() {
        val segmenter = SpeechSegmenter(
            detector = nonZeroDetector,
            preRollFrames = 0,
            minSpeechFrames = 2,
            hangoverFrames = 3,
            maxSpeechFrames = 6,
        )
        val speech = frameOf(1000)
        val silence = frameOf(0)

        // 1 speech + 2 silence + 1 speech + 1 silence = 5 buffered frames (no flush yet).
        assertNull(segmenter.feedFrame(speech))
        assertNull(segmenter.feedFrame(silence))
        assertNull(segmenter.feedFrame(silence))
        assertNull(segmenter.feedFrame(speech))
        assertNull(segmenter.feedFrame(silence))

        // 6th buffered frame (silence within hangover) triggers split at maxSpeechFrames.
        val clip = segmenter.feedFrame(silence)
        assertNotNull(clip)
        assertEquals(6 * frameSize, clip!!.size)
    }

    @Test
    fun preRollAndPausesCountTowardMaxClipLength() {
        val segmenter = SpeechSegmenter(
            detector = FrameSpeechDetector { it[0] >= 100 },
            preRollFrames = 2,
            minSpeechFrames = 2,
            hangoverFrames = 3,
            maxSpeechFrames = 6,
        )

        // 2 pre-roll frames buffered before speech begins.
        assertNull(segmenter.feedFrame(frameOf(1)))
        assertNull(segmenter.feedFrame(frameOf(2)))

        // 2 pre-roll + 2 speech + 1 silence = 5 buffered frames.
        assertNull(segmenter.feedFrame(frameOf(100)))
        assertNull(segmenter.feedFrame(frameOf(200)))
        assertNull(segmenter.feedFrame(frameOf(0)))

        // 6th buffered frame (silence within hangover) hits maxSpeechFrames = 6.
        val clip = segmenter.feedFrame(frameOf(0))
        assertNotNull(clip)
        assertEquals(6 * frameSize, clip!!.size)
        assertArrayEquals(frameOf(1), clip.copyOfRange(0, frameSize))
        assertArrayEquals(frameOf(2), clip.copyOfRange(frameSize, 2 * frameSize))
    }
}
