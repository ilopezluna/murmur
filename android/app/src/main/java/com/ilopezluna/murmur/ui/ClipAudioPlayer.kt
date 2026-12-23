package com.ilopezluna.murmur.ui

import android.media.MediaPlayer
import java.io.File

/**
 * Lightweight single-clip audio player wrapping Android's `MediaPlayer`.
 */
class ClipAudioPlayer {
    private var player: MediaPlayer? = null
    private var activeFile: File? = null

    fun play(file: File, onComplete: () -> Unit, onError: (String) -> Unit) {
        stop()
        val mp = MediaPlayer()
        player = mp
        activeFile = file
        try {
            mp.apply {
                setDataSource(file.absolutePath)
                setOnCompletionListener {
                    this@ClipAudioPlayer.stop()
                    onComplete()
                }
                setOnErrorListener { _, what, extra ->
                    this@ClipAudioPlayer.stop()
                    onError("Playback error ($what/$extra)")
                    true
                }
                prepare()
                start()
            }
        } catch (t: Throwable) {
            stop()
            onError(t.message ?: "Failed to play clip")
        }
    }

    fun stop() {
        runCatching { player?.stop() }
        runCatching { player?.release() }
        player = null
        activeFile?.delete()
        activeFile = null
    }
}
