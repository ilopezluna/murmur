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
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.launch
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import java.io.File
import java.time.Instant
import java.util.UUID
import java.util.concurrent.ArrayBlockingQueue
import java.util.concurrent.Executor
import java.util.concurrent.ThreadPoolExecutor
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger

/**
 * User-togglable foreground service for always-on speech capture with local VAD.
 */
class CaptureService : Service() {
    private val running = AtomicBoolean(false)
    private var workerThread: Thread? = null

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
        super.onDestroy()
    }

    private fun captureLoop() {
        val frameSamples = FrameSize.FRAME_SIZE_512.value // 32 ms at 16 kHz (Silero VAD)
        val minBuffer = AudioRecord.getMinBufferSize(
            WavWriter.SAMPLE_RATE,
            AudioFormat.CHANNEL_IN_MONO,
            AudioFormat.ENCODING_PCM_16BIT,
        ).coerceAtLeast(frameSamples * 16)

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

    private val clipEncoder = OpusEncoder()

    private fun saveClip(clipsDir: File, samples: ShortArray) {
        // Compute capture timestamp immediately on the audio thread before async encoding.
        val metadata = ClipMetadata.fromSamples(samples)
        val appContext = applicationContext
        enqueueClipEncode(encodeExecutor, clipsDir, samples, metadata, clipEncoder) {
            refreshPendingCount(clipsDir)
            requestAutoSync(appContext)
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
        private const val MAX_ENCODE_QUEUE = 16
        private const val CHANNEL_ID = "murmur_capture"
        private const val NOTIFICATION_ID = 1001
        val isCapturing = AtomicBoolean(false)
        val syncEvents = MutableStateFlow(0)
        val pendingClipCount = MutableStateFlow(0)

        // Single-threaded background encoder so Opus encoding never blocks AudioRecord.read(),
        // and final clips flushed during onDestroy() still finish encoding and uploading.
        private val encodeExecutor: Executor = ThreadPoolExecutor(
            1,
            1,
            0L,
            TimeUnit.MILLISECONDS,
            ArrayBlockingQueue(MAX_ENCODE_QUEUE),
            { runnable -> Thread(runnable, "murmur-clip-encoder") },
            ThreadPoolExecutor.DiscardOldestPolicy(),
        )

        internal fun enqueueClipEncode(
            executor: Executor,
            clipsDir: File,
            samples: ShortArray,
            metadata: ClipMetadata,
            encoder: OpusEncoder,
            onSaved: () -> Unit,
        ) {
            executor.execute {
                enforcePendingClipLimit(clipsDir, MAX_PENDING_CHUNKS - 1)
                val timestamp = Instant.ofEpochMilli(metadata.capturedAtMs).toString().replace(":", "-")
                val clipId = "${timestamp}_${UUID.randomUUID()}"
                // Write metadata sidecar before publishing the clip file so sync never reads a clip without its metadata.
                val placeholderFile = File(clipsDir, "$clipId.opus")
                metadata.writeSidecar(placeholderFile)
                encoder.writeClip(clipsDir, clipId, samples)
                onSaved()
            }
        }

        // Process-scoped sync coordinator so final clips flushed during onDestroy() still upload,
        // Channel.CONFLATED guarantees no clip signal is lost, and syncMutex prevents duplicate
        // uploads when manual Sync overlaps with automatic background uploads.
        private val syncScope = CoroutineScope(SupervisorJob() + Dispatchers.IO)
        private val syncSignals = Channel<Unit>(Channel.CONFLATED)
        private val syncWorkerStarted = AtomicBoolean(false)
        private val syncMutex = Mutex()
        private val consecutiveSyncFailures = AtomicInteger(0)
        private val autoSyncApiClient = MurmurApiClient()

        fun pendingClipsDir(context: Context): File = File(context.filesDir, "pending_clips")

        fun requestAutoSync(context: Context) {
            val appContext = context.applicationContext
            if (syncWorkerStarted.compareAndSet(false, true)) {
                syncScope.launch {
                    for (signal in syncSignals) {
                        drainWithBackoff(appContext)
                    }
                }
            }
            syncSignals.trySend(Unit)
        }

        suspend fun syncNow(
            context: Context,
            api: MurmurApiClient,
            serverUrl: String,
            apiToken: String,
        ): Result<Int> {
            val clipsDir = pendingClipsDir(context)
            return syncMutex.withLock {
                val result = api.syncPendingClips(serverUrl, apiToken, clipsDir)
                if (result.isSuccess) {
                    consecutiveSyncFailures.set(0)
                }
                refreshPendingCount(clipsDir)
                result
            }
        }

        private suspend fun drainWithBackoff(appContext: Context) {
            val clipsDir = pendingClipsDir(appContext)
            while (true) {
                val prefs = appContext.getSharedPreferences("murmur_prefs", 0)
                val serverUrl = prefs.getString("server_url", "")?.trim().orEmpty()
                val apiToken = prefs.getString("api_token", "")?.trim().orEmpty()
                if (serverUrl.isEmpty() || apiToken.isEmpty()) return

                var backoffMs = 0L
                val hasMoreWork = syncMutex.withLock {
                    val files = clipsDir.listFiles { f -> OpusEncoder.isSupportedClipFile(f) }
                        ?.sortedBy { it.name }
                        ?: emptyList()
                    if (files.isEmpty()) {
                        refreshPendingCount(clipsDir)
                        return@withLock false
                    }

                    for (file in files) {
                        val result = autoSyncApiClient.uploadClip(serverUrl, apiToken, file)
                        if (result.isSuccess) {
                            consecutiveSyncFailures.set(0)
                            refreshPendingCount(clipsDir)
                            syncEvents.value = syncEvents.value + 1
                        } else {
                            val failures = consecutiveSyncFailures.incrementAndGet()
                            backoffMs = computeBackoffMs(failures)
                            refreshPendingCount(clipsDir)
                            return@withLock true
                        }
                    }
                    refreshPendingCount(clipsDir)
                    false
                }

                if (!hasMoreWork) return
                if (backoffMs > 0L) {
                    delay(backoffMs)
                }
            }
        }

        internal fun refreshPendingCount(clipsDir: File) {
            val count = clipsDir.listFiles { f -> OpusEncoder.isSupportedClipFile(f) }?.size ?: 0
            pendingClipCount.value = count
        }

        /** Exponential backoff (5 s -> 10 s -> 20 s -> 40 s -> 60 s cap) when server is unreachable. */
        internal fun computeBackoffMs(consecutiveFailures: Int): Long {
            if (consecutiveFailures <= 0) return 0L
            val shift = (consecutiveFailures - 1).coerceAtMost(4)
            return (5_000L shl shift).coerceAtMost(60_000L)
        }

        /**
         * Drops oldest audio clips (sorted by ISO-8601 timestamp filename) so the
         * pending queue never exceeds [maxChunksToKeep] files.
         */
        internal fun enforcePendingClipLimit(clipsDir: File, maxChunksToKeep: Int) {
            val existing = clipsDir.listFiles { f -> OpusEncoder.isSupportedClipFile(f) }
                ?.sortedBy { it.name }
                ?: return
            val excess = existing.size - maxChunksToKeep.coerceAtLeast(0)
            for (i in 0 until excess) {
                ClipMetadata.deleteSidecar(existing[i])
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
