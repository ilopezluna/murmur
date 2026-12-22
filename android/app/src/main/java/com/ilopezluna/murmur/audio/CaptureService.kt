package com.ilopezluna.murmur.audio

import android.Manifest
import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.media.AudioFormat
import android.media.AudioRecord
import android.media.MediaRecorder
import android.os.Build
import android.os.IBinder
import androidx.core.app.NotificationCompat
import androidx.core.content.ContextCompat
import com.ilopezluna.murmur.MainActivity
import com.ilopezluna.murmur.network.MurmurApiClient
import com.konovalov.vad.silero.VadSilero
import com.konovalov.vad.silero.config.FrameSize
import com.konovalov.vad.silero.config.Mode
import com.konovalov.vad.silero.config.SampleRate
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.launch
import java.io.File
import java.time.Instant
import java.util.UUID
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicLong

/**
 * User-togglable foreground service for always-on speech capture with local VAD.
 */
class CaptureService : Service() {
    private val running = AtomicBoolean(false)
    private var workerThread: Thread? = null
    private val syncScope = CoroutineScope(SupervisorJob() + Dispatchers.IO)
    private val apiClient = MurmurApiClient()
    private val syncInProgress = AtomicBoolean(false)
    private val syncRequestedAgain = AtomicBoolean(false)
    private val consecutiveSyncFailures = AtomicInteger(0)
    private val nextSyncAllowedAtMs = AtomicLong(0L)

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        if (intent?.action == ACTION_STOP) {
            stopSelf()
            return START_NOT_STICKY
        }

        if (ContextCompat.checkSelfPermission(this, Manifest.permission.RECORD_AUDIO)
            != PackageManager.PERMISSION_GRANTED
        ) {
            stopSelf()
            return START_NOT_STICKY
        }

        ensureNotificationChannel()
        startForeground(NOTIFICATION_ID, buildNotification())

        if (running.compareAndSet(false, true)) {
            isCapturing.set(true)
            refreshPendingCount(pendingClipsDir(this))
            workerThread = Thread(::captureLoop, "murmur-vad-capture").apply { start() }
        }

        return START_STICKY
    }

    override fun onDestroy() {
        running.set(false)
        isCapturing.set(false)
        workerThread?.interrupt()
        workerThread = null
        syncScope.cancel()
        super.onDestroy()
    }

    private fun captureLoop() {
        val frameSamples = FrameSize.FRAME_SIZE_512.value // 32 ms at 16 kHz (Silero VAD)
        val minBuffer = AudioRecord.getMinBufferSize(
            WavWriter.SAMPLE_RATE,
            AudioFormat.CHANNEL_IN_MONO,
            AudioFormat.ENCODING_PCM_16BIT,
        ).coerceAtLeast(frameSamples * 4)

        val recorder = AudioRecord(
            MediaRecorder.AudioSource.VOICE_RECOGNITION,
            WavWriter.SAMPLE_RATE,
            AudioFormat.CHANNEL_IN_MONO,
            AudioFormat.ENCODING_PCM_16BIT,
            minBuffer,
        )

        val sileroVad = VadSilero(
            context = this,
            sampleRate = SampleRate.SAMPLE_RATE_16K,
            frameSize = FrameSize.FRAME_SIZE_512,
            mode = Mode.NORMAL,
            silenceDurationMs = 0,
            speechDurationMs = 0,
        )
        val segmenter = SpeechSegmenter(detector = sileroVad::isSpeech)
        val frame = ShortArray(frameSamples)
        val clipsDir = pendingClipsDir(this).apply { mkdirs() }

        try {
            recorder.startRecording()
            while (running.get() && !Thread.currentThread().isInterrupted) {
                val read = recorder.read(frame, 0, frame.size)
                if (read == frame.size) {
                    segmenter.feedFrame(frame)?.let { clip -> saveClip(clipsDir, clip) }
                }
            }
            segmenter.flush()?.let { clip -> saveClip(clipsDir, clip) }
        } finally {
            runCatching { recorder.stop() }
            recorder.release()
            runCatching { sileroVad.close() }
        }
    }

    private fun saveClip(clipsDir: File, samples: ShortArray) {
        enforcePendingClipLimit(clipsDir, MAX_PENDING_CHUNKS - 1)
        val timestamp = Instant.now().toString().replace(":", "-")
        val file = File(clipsDir, "${timestamp}_${UUID.randomUUID()}.wav")
        WavWriter.writePcm16(file, samples)
        refreshPendingCount(clipsDir)
        triggerAutoSync(clipsDir)
    }

    private fun triggerAutoSync(clipsDir: File) {
        val now = System.currentTimeMillis()
        if (now < nextSyncAllowedAtMs.get()) return

        if (!syncInProgress.compareAndSet(false, true)) {
            syncRequestedAgain.set(true)
            return
        }

        syncScope.launch {
            try {
                do {
                    syncRequestedAgain.set(false)
                    val prefs = getSharedPreferences("murmur_prefs", 0)
                    val serverUrl = prefs.getString("server_url", "")?.trim().orEmpty()
                    val apiToken = prefs.getString("api_token", "")?.trim().orEmpty()
                    if (serverUrl.isEmpty() || apiToken.isEmpty()) break

                    val files = clipsDir.listFiles { f -> f.isFile && f.extension == "wav" }
                        ?.sortedBy { it.name }
                        ?: emptyList()
                    var failed = false
                    for (file in files) {
                        val result = apiClient.uploadClip(serverUrl, apiToken, file)
                        if (result.isSuccess) {
                            consecutiveSyncFailures.set(0)
                            nextSyncAllowedAtMs.set(0L)
                            refreshPendingCount(clipsDir)
                            syncEvents.value = syncEvents.value + 1
                        } else {
                            val failures = consecutiveSyncFailures.incrementAndGet()
                            nextSyncAllowedAtMs.set(
                                System.currentTimeMillis() + computeBackoffMs(failures),
                            )
                            failed = true
                            break
                        }
                    }
                    if (failed) break
                } while (syncRequestedAgain.get())
            } finally {
                syncInProgress.set(false)
                refreshPendingCount(clipsDir)
            }
        }
    }

    private fun ensureNotificationChannel() {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            val channel = NotificationChannel(
                CHANNEL_ID,
                "Always-on capture",
                NotificationManager.IMPORTANCE_LOW,
            )
            getSystemService(NotificationManager::class.java).createNotificationChannel(channel)
        }
    }

    private fun buildNotification(): Notification {
        val openIntent = PendingIntent.getActivity(
            this,
            0,
            Intent(this, MainActivity::class.java),
            PendingIntent.FLAG_IMMUTABLE,
        )
        val stopIntent = PendingIntent.getService(
            this,
            1,
            Intent(this, CaptureService::class.java).apply { action = ACTION_STOP },
            PendingIntent.FLAG_IMMUTABLE,
        )

        return NotificationCompat.Builder(this, CHANNEL_ID)
            .setContentTitle("murmur is listening")
            .setContentText("Local VAD active — silence is discarded")
            .setSmallIcon(android.R.drawable.ic_btn_speak_now)
            .setContentIntent(openIntent)
            .addAction(android.R.drawable.ic_media_pause, "Stop", stopIntent)
            .setOngoing(true)
            .build()
    }

    companion object {
        const val ACTION_STOP = "com.ilopezluna.murmur.action.STOP_CAPTURE"
        const val MAX_PENDING_CHUNKS = 200
        private const val CHANNEL_ID = "murmur_capture"
        private const val NOTIFICATION_ID = 1001
        val isCapturing = AtomicBoolean(false)
        val syncEvents = MutableStateFlow(0)
        val pendingClipCount = MutableStateFlow(0)

        fun pendingClipsDir(context: Context): File = File(context.filesDir, "pending_clips")

        internal fun refreshPendingCount(clipsDir: File) {
            val count = clipsDir.listFiles { f -> f.isFile && f.extension == "wav" }?.size ?: 0
            pendingClipCount.value = count
        }

        /** Exponential backoff (5 s -> 10 s -> 20 s -> 40 s -> 60 s cap) when server is unreachable. */
        internal fun computeBackoffMs(consecutiveFailures: Int): Long {
            if (consecutiveFailures <= 0) return 0L
            val shift = (consecutiveFailures - 1).coerceAtMost(4)
            return (5_000L shl shift).coerceAtMost(60_000L)
        }

        /**
         * Drops oldest `.wav` clips (sorted by ISO-8601 timestamp filename) so the
         * pending queue never exceeds [maxChunksToKeep] files.
         */
        internal fun enforcePendingClipLimit(clipsDir: File, maxChunksToKeep: Int) {
            val existing = clipsDir.listFiles { f -> f.isFile && f.extension == "wav" }
                ?.sortedBy { it.name }
                ?: return
            val excess = existing.size - maxChunksToKeep.coerceAtLeast(0)
            for (i in 0 until excess) {
                existing[i].delete()
            }
        }

        fun start(context: Context) {
            val intent = Intent(context, CaptureService::class.java)
            ContextCompat.startForegroundService(context, intent)
        }

        fun stop(context: Context) {
            context.stopService(Intent(context, CaptureService::class.java))
        }
    }
}
