package com.ilopezluna.murmur.ui

import android.content.Context
import android.media.AudioAttributes
import android.media.MediaPlayer
import android.net.Uri

/**
 * Streaming audio player wrapping Android's `MediaPlayer` with Bearer auth headers.
 *
 * Streams directly from the server's HTTP Range endpoint without persisting audio files on-device.
 */
class ClipAudioPlayer {
    private var player: MediaPlayer? = null
    private var prepared = false

    val isPlaying: Boolean
        get() = prepared && runCatching { player?.isPlaying == true }.getOrDefault(false)

    val currentPositionMs: Int
        get() = if (prepared) runCatching { player?.currentPosition ?: 0 }.getOrDefault(0) else 0

    val durationMs: Int
        get() = if (prepared) runCatching { player?.duration ?: 0 }.getOrDefault(0) else 0

    fun playStream(
        context: Context,
        url: String,
        token: String,
        onPrepared: (durationMs: Int) -> Unit,
        onComplete: () -> Unit,
        onError: (String) -> Unit,
    ) {
        stop()
        val mp = MediaPlayer()
        player = mp
        try {
            mp.apply {
                setAudioAttributes(
                    AudioAttributes.Builder()
                        .setContentType(AudioAttributes.CONTENT_TYPE_SPEECH)
                        .setUsage(AudioAttributes.USAGE_MEDIA)
                        .build(),
                )
                setDataSource(
                    context.applicationContext,
                    Uri.parse(url),
                    mapOf("Authorization" to "Bearer ${token.trim()}"),
                )
                setOnPreparedListener { ready ->
                    if (player !== ready) return@setOnPreparedListener
                    prepared = true
                    ready.start()
                    onPrepared(ready.duration.coerceAtLeast(0))
                }
                setOnCompletionListener { done ->
                    if (player !== done) return@setOnCompletionListener
                    stop()
                    onComplete()
                }
                setOnErrorListener { failed, what, extra ->
                    if (player !== failed) return@setOnErrorListener true
                    stop()
                    onError("Playback error ($what/$extra)")
                    true
                }
                prepareAsync()
            }
        } catch (t: Throwable) {
            stop()
            onError(t.message ?: "Failed to stream clip")
        }
    }

    fun pause() {
        if (prepared) {
            runCatching { player?.pause() }
        }
    }

    fun resume() {
        if (prepared) {
            runCatching { player?.start() }
        }
    }

    fun seekTo(positionMs: Int) {
        if (prepared) {
            runCatching { player?.seekTo(positionMs.coerceAtLeast(0)) }
        }
    }

    fun stop() {
        prepared = false
        val mp = player
        player = null
        runCatching { mp?.stop() }
        runCatching { mp?.release() }
    }
}
