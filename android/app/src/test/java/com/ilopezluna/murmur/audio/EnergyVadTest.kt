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
}
