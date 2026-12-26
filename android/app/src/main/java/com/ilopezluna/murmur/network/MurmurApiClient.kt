package com.ilopezluna.murmur.network

import com.ilopezluna.murmur.audio.ClipMetadata
import com.ilopezluna.murmur.audio.OpusEncoder
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import okhttp3.MediaType.Companion.toMediaType
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.RequestBody.Companion.asRequestBody
import java.io.File
import java.util.concurrent.TimeUnit

/**
 * Minimal HTTP upload client for `murmur-server`.
 */
class MurmurApiClient(
    private val client: OkHttpClient = OkHttpClient.Builder()
        .connectTimeout(10, TimeUnit.SECONDS)
        .readTimeout(60, TimeUnit.SECONDS)
        .writeTimeout(60, TimeUnit.SECONDS)
        .build(),
) {
    private fun normalizeSecureBaseUrl(baseUrl: String): String {
        val trimmed = baseUrl.trim().trimEnd('/')
        val parsed = java.net.URI(trimmed)
        val isHttps = parsed.scheme.equals("https", ignoreCase = true)
        val isLoopback = parsed.scheme.equals("http", ignoreCase = true) &&
            (parsed.host == "127.0.0.1" || parsed.host == "localhost" || parsed.host == "10.0.2.2")
        require(isHttps || isLoopback) {
            "Use https:// (e.g. via Tailscale Serve) so the API token is never sent in cleartext"
        }
        return trimmed
    }

    suspend fun uploadClip(baseUrl: String, token: String, file: File): Result<Unit> =
        withContext(Dispatchers.IO) {
            runCatching {
                val safeBase = normalizeSecureBaseUrl(baseUrl)
                val clipId = file.nameWithoutExtension
                val mediaType = clipContentType(file).toMediaType()
                val metadata = ClipMetadata.readSidecar(file)
                val reqBuilder = Request.Builder()
                    .url("$safeBase/api/clips")
                    .header("Authorization", "Bearer ${token.trim()}")
                    .header("x-clip-id", clipId)
                if (metadata != null) {
                    reqBuilder
                        .header("x-captured-at-ms", metadata.capturedAtMs.toString())
                        .header("x-duration-ms", metadata.durationMs.toString())
                        .header("x-mean-rms", String.format(java.util.Locale.US, "%.6f", metadata.meanRms))
                        .header("x-tz-offset-minutes", metadata.tzOffsetMinutes.toString())
                }
                val request = reqBuilder
                    .post(file.asRequestBody(mediaType))
                    .build()

                client.newCall(request).execute().use { response ->
                    if (response.code == 409) {
                        // Clip was already ingested on the server; safe to delete locally.
                    } else {
                        check(response.isSuccessful) { "upload failed (${response.code})" }
                    }
                }
                ClipMetadata.deleteSidecar(file)
                file.delete()
                Unit
            }
        }

    suspend fun syncPendingClips(baseUrl: String, token: String, clipsDir: File): Result<Int> =
        withContext(Dispatchers.IO) {
            runCatching {
                val files = clipsDir.listFiles { f -> OpusEncoder.isSupportedClipFile(f) }
                    ?.sortedBy { it.name }
                    ?: emptyList()
                var uploaded = 0
                for (file in files) {
                    uploadClip(baseUrl, token, file).getOrThrow()
                    uploaded += 1
                }
                uploaded
            }
        }

    companion object {
        internal fun clipContentType(file: File): String = when (file.extension.lowercase()) {
            "opus", "ogg" -> "audio/ogg"
            "m4a", "mp4" -> "audio/mp4"
            else -> "audio/wav"
        }
    }
}
