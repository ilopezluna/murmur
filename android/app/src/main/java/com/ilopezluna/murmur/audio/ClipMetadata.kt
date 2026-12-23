package com.ilopezluna.murmur.audio

import java.io.File
import java.util.Locale
import java.util.TimeZone
import kotlin.math.sqrt

/**
 * Capture-time metadata persisted alongside a pending clip so upload time never
 * overwrites the actual recording timestamp or device timezone offset.
 */
data class ClipMetadata(
    val capturedAtMs: Long,
    val durationMs: Long,
    val meanRms: Double,
    val tzOffsetMinutes: Int,
) {
    fun toJson(): String =
        """{"captured_at_ms":$capturedAtMs,"duration_ms":$durationMs,"mean_rms":${String.format(Locale.US, "%.6f", meanRms)},"tz_offset_minutes":$tzOffsetMinutes}"""

    fun writeSidecar(clipFile: File) {
        val sidecar = sidecarFor(clipFile)
        val tmp = File(sidecar.parentFile, "${sidecar.name}.tmp")
        tmp.writeText(toJson(), Charsets.UTF_8)
        if (!tmp.renameTo(sidecar)) {
            tmp.delete()
            sidecar.writeText(toJson(), Charsets.UTF_8)
        }
    }

    companion object {
        fun fromSamples(
            samples: ShortArray,
            sampleRate: Int = WavWriter.SAMPLE_RATE,
            endEpochMs: Long = System.currentTimeMillis(),
            timeZone: TimeZone = TimeZone.getDefault(),
        ): ClipMetadata {
            val durationMs = if (sampleRate > 0) (samples.size * 1000L) / sampleRate else 0L
            val capturedAtMs = endEpochMs - durationMs
            val meanRms = computeMeanRms(samples)
            val tzOffsetMinutes = timeZone.getOffset(capturedAtMs) / 60_000
            return ClipMetadata(
                capturedAtMs = capturedAtMs,
                durationMs = durationMs,
                meanRms = meanRms,
                tzOffsetMinutes = tzOffsetMinutes,
            )
        }

        fun computeMeanRms(samples: ShortArray): Double {
            if (samples.isEmpty()) return 0.0
            var sumSq = 0.0
            for (s in samples) {
                val norm = s.toDouble() / 32768.0
                sumSq += norm * norm
            }
            return sqrt(sumSq / samples.size)
        }

        fun sidecarFor(clipFile: File): File =
            File(clipFile.parentFile, "${clipFile.nameWithoutExtension}.meta.json")

        fun readSidecar(clipFile: File): ClipMetadata? {
            val sidecar = sidecarFor(clipFile)
            if (!sidecar.isFile) return null
            return parseJson(runCatching { sidecar.readText(Charsets.UTF_8) }.getOrNull() ?: return null)
        }

        fun deleteSidecar(clipFile: File) {
            sidecarFor(clipFile).delete()
        }

        internal fun parseJson(raw: String): ClipMetadata? {
            val capturedAt = extractNumber(raw, "captured_at_ms")?.toLongOrNull() ?: return null
            val durationMs = extractNumber(raw, "duration_ms")?.toLongOrNull() ?: return null
            val meanRms = extractNumber(raw, "mean_rms")?.toDoubleOrNull() ?: return null
            val tzOffset = extractNumber(raw, "tz_offset_minutes")?.toIntOrNull() ?: return null
            return ClipMetadata(capturedAt, durationMs, meanRms, tzOffset)
        }

        private fun extractNumber(raw: String, key: String): String? {
            val regex = Regex(""""$key"\s*:\s*(-?[0-9]+(?:\.[0-9]+)?)""")
            return regex.find(raw)?.groupValues?.getOrNull(1)
        }
    }
}
