package com.ilopezluna.murmur.network

import com.ilopezluna.murmur.audio.ClipMetadata
import com.ilopezluna.murmur.audio.OpusEncoder
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import okhttp3.HttpUrl.Companion.toHttpUrl
import okhttp3.MediaType.Companion.toMediaType
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.RequestBody.Companion.asRequestBody
import org.json.JSONArray
import java.io.File
import java.net.URLEncoder
import java.util.concurrent.TimeUnit

data class ClipDto(
    val id: String,
    val contentType: String,
    val sizeBytes: Long,
    val capturedAt: String,
    val uploadedAt: String,
    val durationMs: Long?,
    val meanRms: Double?,
    val status: String,
)

/**
 * HTTP client for `murmur-server`.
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

    fun clipAudioUrl(baseUrl: String, clipId: String): String {
        val safeBase = normalizeSecureBaseUrl(baseUrl)
        return buildClipAudioUrl(safeBase, clipId)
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

    suspend fun fetchClips(
        baseUrl: String,
        token: String,
        date: String,
        tzOffsetMinutes: Int,
    ): Result<List<ClipDto>> =
        withContext(Dispatchers.IO) {
            runCatching {
                val safeBase = normalizeSecureBaseUrl(baseUrl)
                val url = buildClipsUrl(safeBase, date, tzOffsetMinutes)
                val request = Request.Builder()
                    .url(url)
                    .header("Authorization", "Bearer ${token.trim()}")
                    .get()
                    .build()

                client.newCall(request).execute().use { response ->
                    check(response.isSuccessful) { "clips fetch failed (${response.code})" }
                    val array = JSONArray(response.body?.string().orEmpty())
                    List(array.length()) { idx ->
                        val item = array.getJSONObject(idx)
                        ClipDto(
                            id = item.getString("id"),
                            contentType = item.getString("content_type"),
                            sizeBytes = item.getLong("size_bytes"),
                            capturedAt = item.getString("captured_at"),
                            uploadedAt = item.getString("uploaded_at"),
                            durationMs = if (item.isNull("duration_ms")) null else item.getLong("duration_ms"),
                            meanRms = if (item.isNull("mean_rms")) null else item.getDouble("mean_rms"),
                            status = item.optString("status", "stored"),
                        )
                    }
                }
            }
        }

    suspend fun deleteClip(baseUrl: String, token: String, clipId: String): Result<Unit> =
        withContext(Dispatchers.IO) {
            runCatching {
                val safeBase = normalizeSecureBaseUrl(baseUrl)
                val request = Request.Builder()
                    .url(buildClipUrl(safeBase, clipId))
                    .header("Authorization", "Bearer ${token.trim()}")
                    .delete()
                    .build()

                client.newCall(request).execute().use { response ->
                    check(response.isSuccessful) { "delete failed (${response.code})" }
                }
            }
        }

    companion object {
        internal fun clipContentType(file: File): String = when (file.extension.lowercase()) {
            "opus", "ogg" -> "audio/ogg"
            "m4a", "mp4" -> "audio/mp4"
            else -> "audio/wav"
        }

        internal fun buildClipsUrl(
            baseUrl: String,
            date: String,
            tzOffsetMinutes: Int,
        ): String = "$baseUrl/api/clips".toHttpUrl().newBuilder()
            .addQueryParameter("date", date.trim())
            .addQueryParameter("tz_offset_minutes", tzOffsetMinutes.toString())
            .build()
            .toString()

        internal fun buildClipUrl(baseUrl: String, clipId: String): String {
            val encoded = URLEncoder.encode(clipId, "UTF-8").replace("+", "%20")
            return "$baseUrl/api/clips/$encoded"
        }

        internal fun buildClipAudioUrl(baseUrl: String, clipId: String): String =
            "${buildClipUrl(baseUrl, clipId)}/audio"
    }
}
