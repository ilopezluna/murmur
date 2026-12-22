package com.ilopezluna.murmur.audio

import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Test
import kotlin.math.PI
import kotlin.math.sin

class EnergyVadTest {
    @Test
    fun silenceNeverEmitsClipAndSpeechEmitsAfterPause() {
        val vad = EnergyVad(rmsThreshold = 0.02f, minSpeechFrames = 3, hangoverFrames = 2)
        val silence = ShortArray(480) { 0 }
        assertNull(vad.feedFrame(silence))

        val speech = ShortArray(480) { i ->
            (0.3 * Short.MAX_VALUE * sin(2.0 * PI * 440.0 * i / 16_000.0)).toInt().toShort()
        }
        repeat(4) { assertNull(vad.feedFrame(speech)) }
        assertNull(vad.feedFrame(silence))
        assertNull(vad.feedFrame(silence))
        assertNotNull(vad.feedFrame(silence))
    }

    @Test
    fun continuousSpeechSplitsAtMaxSpeechFrames() {
        val vad = EnergyVad(
            rmsThreshold = 0.02f,
            minSpeechFrames = 3,
            hangoverFrames = 2,
            maxSpeechFrames = 5,
        )
        val speech = ShortArray(480) { i ->
            (0.3 * Short.MAX_VALUE * sin(2.0 * PI * 440.0 * i / 16_000.0)).toInt().toShort()
        }

        repeat(4) { assertNull(vad.feedFrame(speech)) }
        val firstClip = vad.feedFrame(speech)
        assertNotNull(firstClip)
        org.junit.Assert.assertEquals(5 * 480, firstClip!!.size)

        // Subsequent speech starts a new clip cleanly.
        repeat(4) { assertNull(vad.feedFrame(speech)) }
        val secondClip = vad.feedFrame(speech)
        assertNotNull(secondClip)
        org.junit.Assert.assertEquals(5 * 480, secondClip!!.size)
    }

    @Test
    fun shortPausesCountTowardMaxClipLength() {
        val vad = EnergyVad(
            rmsThreshold = 0.02f,
            minSpeechFrames = 2,
            hangoverFrames = 3,
            maxSpeechFrames = 6,
        )
        val speech = ShortArray(480) { i ->
            (0.3 * Short.MAX_VALUE * sin(2.0 * PI * 440.0 * i / 16_000.0)).toInt().toShort()
        }
        val silence = ShortArray(480) { 0 }

        // 1 speech + 2 silence + 1 speech + 1 silence = 5 buffered frames (no flush yet)
        assertNull(vad.feedFrame(speech))
        assertNull(vad.feedFrame(silence))
        assertNull(vad.feedFrame(silence))
        assertNull(vad.feedFrame(speech))
        assertNull(vad.feedFrame(silence))

        // 6th buffered frame (even if silence within hangover) triggers split at maxSpeechFrames.
        val clip = vad.feedFrame(silence)
        assertNotNull(clip)
        org.junit.Assert.assertEquals(6 * 480, clip!!.size)
    }

    @Test
    fun shortTailAfterForcedSplitIsPreserved() {
        val vad = EnergyVad(
            rmsThreshold = 0.02f,
            minSpeechFrames = 3,
            hangoverFrames = 2,
            maxSpeechFrames = 5,
        )
        val speech = ShortArray(480) { i ->
            (0.3 * Short.MAX_VALUE * sin(2.0 * PI * 440.0 * i / 16_000.0)).toInt().toShort()
        }

        repeat(4) { assertNull(vad.feedFrame(speech)) }
        val firstClip = vad.feedFrame(speech)
        assertNotNull(firstClip)
        org.junit.Assert.assertEquals(5 * 480, firstClip!!.size)

        // Only 1 more speech frame (< minSpeechFrames=3) before stopping.
        assertNull(vad.feedFrame(speech))
        val tailClip = vad.flush()
        assertNotNull(tailClip)
        org.junit.Assert.assertEquals(1 * 480, tailClip!!.size)
    }
}
