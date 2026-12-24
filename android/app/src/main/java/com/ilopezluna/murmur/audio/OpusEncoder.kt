package com.ilopezluna.murmur.audio

import android.media.MediaCodec
import android.media.MediaFormat
import android.media.MediaMuxer
import android.os.Build
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder

/**
 * Low-level Opus encoding backend, abstracted so JVM unit tests can inject a fake
 * when Android's native `MediaCodec` / `MediaMuxer` are unavailable.
 */
fun interface OpusCodecBackend {
    fun encodePcm16ToOggOpus(
        samples: ShortArray,
        sampleRate: Int,
        bitrateBps: Int,
        outputFile: File,
    ): Boolean
}

/**
 * Android 10+ (API 29+) `MediaCodec` (`audio/opus`) + `MediaMuxer` (`MUXER_OUTPUT_OGG`) backend.
 */
object AndroidMediaCodecOpusBackend : OpusCodecBackend {
    private const val TIMEOUT_US = 10_000L
    private const val MAX_INPUT_SIZE = 16_384

    override fun encodePcm16ToOggOpus(
        samples: ShortArray,
        sampleRate: Int,
        bitrateBps: Int,
        outputFile: File,
    ): Boolean {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.Q) return false
        if (samples.isEmpty()) return false

        val pcmBytes = ByteArray(samples.size * 2)
        ByteBuffer.wrap(pcmBytes).order(ByteOrder.LITTLE_ENDIAN).asShortBuffer().put(samples)

        var codec: MediaCodec? = null
        var muxer: MediaMuxer? = null
        var muxerStarted = false

        return try {
            val format = MediaFormat.createAudioFormat(
                MediaFormat.MIMETYPE_AUDIO_OPUS,
                sampleRate,
                OpusEncoder.CHANNEL_COUNT,
            ).apply {
                setInteger(MediaFormat.KEY_BIT_RATE, bitrateBps)
                setInteger(MediaFormat.KEY_MAX_INPUT_SIZE, MAX_INPUT_SIZE)
            }

            codec = MediaCodec.createEncoderByType(MediaFormat.MIMETYPE_AUDIO_OPUS)
            codec.configure(format, null, null, MediaCodec.CONFIGURE_FLAG_ENCODE)
            codec.start()

            muxer = MediaMuxer(outputFile.absolutePath, MediaMuxer.OutputFormat.MUXER_OUTPUT_OGG)
            var trackIndex = -1
            val bufferInfo = MediaCodec.BufferInfo()

            var inputOffset = 0
            var samplesFed = 0L
            var inputDone = false
            var outputDone = false

            while (!outputDone) {
                var fedInput = false
                if (!inputDone) {
                    // Non-blocking dequeue so full input buffers never stall draining Opus output frames.
                    val inIndex = codec.dequeueInputBuffer(0L)
                    if (inIndex >= 0) {
                        fedInput = true
                        val inBuf = codec.getInputBuffer(inIndex)
                        if (inBuf != null) {
                            inBuf.clear()
                            val remaining = pcmBytes.size - inputOffset
                            if (remaining <= 0) {
                                val ptsUs = (samplesFed * 1_000_000L) / sampleRate
                                codec.queueInputBuffer(
                                    inIndex,
                                    0,
                                    0,
                                    ptsUs,
                                    MediaCodec.BUFFER_FLAG_END_OF_STREAM,
                                )
                                inputDone = true
                            } else {
                                // Keep chunk aligned to 2-byte PCM16 sample boundaries.
                                val chunk = minOf(remaining, inBuf.capacity()) and 1.inv()
                                inBuf.put(pcmBytes, inputOffset, chunk)
                                val ptsUs = (samplesFed * 1_000_000L) / sampleRate
                                inputOffset += chunk
                                samplesFed += chunk / 2
                                val isLast = inputOffset >= pcmBytes.size
                                val flags = if (isLast) MediaCodec.BUFFER_FLAG_END_OF_STREAM else 0
                                codec.queueInputBuffer(inIndex, 0, chunk, ptsUs, flags)
                                if (isLast) inputDone = true
                            }
                        }
                    }
                }

                // Drain all ready output packets before looping back to feed more PCM.
                var outputTimeoutUs = if (fedInput) 0L else TIMEOUT_US
                while (!outputDone) {
                    val outIndex = codec.dequeueOutputBuffer(bufferInfo, outputTimeoutUs)
                    outputTimeoutUs = 0L
                    when {
                        outIndex == MediaCodec.INFO_TRY_AGAIN_LATER -> break
                        outIndex == MediaCodec.INFO_OUTPUT_FORMAT_CHANGED -> {
                            if (!muxerStarted) {
                                trackIndex = muxer.addTrack(codec.outputFormat)
                                muxer.start()
                                muxerStarted = true
                            }
                        }
                        outIndex >= 0 -> {
                            val outBuf = codec.getOutputBuffer(outIndex)
                            val isConfig = (bufferInfo.flags and MediaCodec.BUFFER_FLAG_CODEC_CONFIG) != 0
                            if (outBuf != null && !isConfig && bufferInfo.size > 0 && muxerStarted) {
                                outBuf.position(bufferInfo.offset)
                                outBuf.limit(bufferInfo.offset + bufferInfo.size)
                                muxer.writeSampleData(trackIndex, outBuf, bufferInfo)
                            }
                            val eos = (bufferInfo.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM) != 0
                            codec.releaseOutputBuffer(outIndex, false)
                            if (eos) outputDone = true
                        }
                        else -> break
                    }
                }
            }
            if (!muxerStarted) return false
            muxer.stop()
            muxerStarted = false
            outputFile.exists() && outputFile.length() > 0L
        } catch (_: Throwable) {
            false
        } finally {
            runCatching { codec?.stop() }
            runCatching { codec?.release() }
            if (muxerStarted) {
                runCatching { muxer?.stop() }
            }
            runCatching { muxer?.release() }
        }
    }
}

/**
 * Encodes 16 kHz mono PCM16 clips as 32 kbps Ogg Opus (`.opus`), falling back to WAV (`.wav`)
 * on API < 29 or when the platform Opus encoder is unavailable.
 */
class OpusEncoder(
    private val backend: OpusCodecBackend = AndroidMediaCodecOpusBackend,
    private val bitrateBps: Int = TARGET_BITRATE_BPS,
) {
    fun writeClip(clipsDir: File, clipId: String, samples: ShortArray): File {
        val opusTmp = File(clipsDir, "$clipId.opus.tmp")
        val opusFinal = File(clipsDir, "$clipId.opus")
        val encoded = runCatching {
            backend.encodePcm16ToOggOpus(samples, SAMPLE_RATE, bitrateBps, opusTmp)
        }.getOrDefault(false)

        if (encoded && opusTmp.exists() && opusTmp.length() > 0L && opusTmp.renameTo(opusFinal)) {
            return opusFinal
        }

        opusTmp.delete()
        val wavTmp = File(clipsDir, "$clipId.wav.tmp")
        val wavFinal = File(clipsDir, "$clipId.wav")
        WavWriter.writePcm16(wavTmp, samples)
        if (!wavTmp.renameTo(wavFinal)) {
            wavTmp.delete()
            WavWriter.writePcm16(wavFinal, samples)
        }
        return wavFinal
    }

    companion object {
        const val SAMPLE_RATE = WavWriter.SAMPLE_RATE
        const val CHANNEL_COUNT = 1
        const val TARGET_BITRATE_BPS = 32_000
        val SUPPORTED_EXTENSIONS: Set<String> = setOf("opus", "ogg", "m4a", "wav")

        fun isSupportedClipFile(file: File): Boolean =
            file.isFile && file.extension.lowercase() in SUPPORTED_EXTENSIONS
    }
}
