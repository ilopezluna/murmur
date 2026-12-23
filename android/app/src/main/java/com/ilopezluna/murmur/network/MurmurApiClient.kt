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
import okhttp3.RequestBody.Companion.toRequestBody
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.util.concurrent.TimeUnit

data class TimelineEntry(
    val id: Int,
    val clusterId: String,
    val speakerLabel: String,
    val suggestedName: String?,
    val text: String,
    val recordedAt: String,
)

data class ConversationParticipantDto(
    val clusterId: String,
    val speakerLabel: String,
)

data class ConversationSegmentDto(
    val id: Int,
    val clusterId: String,
    val speakerLabel: String,
    val suggestedName: String?,
    val text: String,
    val capturedAt: String,
    val durationMs: Long,
    val clipId: String?,
)

data class ConversationDto(
    val startedAt: String,
    val endedAt: String,
    val participants: List<ConversationParticipantDto>,
    val segments: List<ConversationSegmentDto>,
)

data class TimelinePage(
    val entries: List<TimelineEntry>,
    val page: Int,
    val hasNextPage: Boolean,
)

data class RetentionSettings(
    val enabled: Boolean,
    val maxAgeDays: Int,
)

/**
 * HTTP client for `murmur-server`.
 */
class MurmurApiClient(
    private val client: OkHttpClient = OkHttpClient.Builder()
        .connectTimeout(10, TimeUnit.SECONDS)
        .readTimeout(120, TimeUnit.SECONDS)
        .writeTimeout(60, TimeUnit.SECONDS)
        .build(),
) {
    private val jsonMediaType = "application/json; charset=utf-8".toMediaType()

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

    suspend fun fetchTimeline(
        baseUrl: String,
        token: String,
        speakerFilter: String? = null,
        limit: Int? = null,
        offset: Int? = null,
    ): Result<List<TimelineEntry>> =
        withContext(Dispatchers.IO) {
            runCatching {
                val safeBase = normalizeSecureBaseUrl(baseUrl)
                val url = buildTimelineUrl(safeBase, speakerFilter, limit, offset)
                val request = Request.Builder()
                    .url(url)
                    .header("Authorization", "Bearer ${token.trim()}")
                    .get()
                    .build()

                client.newCall(request).execute().use { response ->
                    check(response.isSuccessful) { "timeline fetch failed (${response.code})" }
                    val array = JSONArray(response.body?.string().orEmpty())
                    List(array.length()) { idx ->
                        val item = array.getJSONObject(idx)
                        TimelineEntry(
                            id = item.getInt("id"),
                            clusterId = item.getString("cluster_id"),
                            speakerLabel = item.getString("speaker_label"),
                            suggestedName = item.optString("suggested_name").takeIf { it.isNotBlank() && it != "null" },
                            text = item.getString("text"),
                            recordedAt = item.getString("recorded_at"),
                        )
                    }
                }
            }
        }

    suspend fun fetchTimelinePage(
        baseUrl: String,
        token: String,
        page: Int,
        pageSize: Int = DEFAULT_PAGE_SIZE,
        speakerFilter: String? = null,
    ): Result<TimelinePage> {
        val (safePage, safePageSize, limit, offset) = pageQueryParams(page, pageSize)
        return fetchTimeline(
            baseUrl = baseUrl,
            token = token,
            speakerFilter = speakerFilter,
            limit = limit,
            offset = offset,
        ).map { fetched ->
            sliceTimelinePage(fetched, safePage, safePageSize)
        }
    }

    suspend fun fetchConversations(
        baseUrl: String,
        token: String,
        date: String,
        tzOffsetMinutes: Int,
    ): Result<List<ConversationDto>> =
        withContext(Dispatchers.IO) {
            runCatching {
                val safeBase = normalizeSecureBaseUrl(baseUrl)
                val url = buildConversationsUrl(safeBase, date, tzOffsetMinutes)
                val request = Request.Builder()
                    .url(url)
                    .header("Authorization", "Bearer ${token.trim()}")
                    .get()
                    .build()

                client.newCall(request).execute().use { response ->
                    check(response.isSuccessful) { "conversations fetch failed (${response.code})" }
                    val array = JSONArray(response.body?.string().orEmpty())
                    List(array.length()) { idx ->
                        val item = array.getJSONObject(idx)
                        val partsJson = item.optJSONArray("participants") ?: JSONArray()
                        val participants = List(partsJson.length()) { pIdx ->
                            val p = partsJson.getJSONObject(pIdx)
                            ConversationParticipantDto(
                                clusterId = p.getString("cluster_id"),
                                speakerLabel = p.getString("speaker_label"),
                            )
                        }
                        val segsJson = item.optJSONArray("segments") ?: JSONArray()
                        val segments = List(segsJson.length()) { sIdx ->
                            val s = segsJson.getJSONObject(sIdx)
                            ConversationSegmentDto(
                                id = s.getInt("id"),
                                clusterId = s.getString("cluster_id"),
                                speakerLabel = s.getString("speaker_label"),
                                suggestedName = s.optString("suggested_name")
                                    .takeIf { it.isNotBlank() && it != "null" },
                                text = s.getString("text"),
                                capturedAt = s.getString("captured_at"),
                                durationMs = s.optLong("duration_ms", 0L),
                                clipId = s.optString("clip_id")
                                    .takeIf { it.isNotBlank() && it != "null" },
                            )
                        }
                        ConversationDto(
                            startedAt = item.getString("started_at"),
                            endedAt = item.getString("ended_at"),
                            participants = participants,
                            segments = segments,
                        )
                    }
                }
            }
        }

    suspend fun downloadClipAudio(
        baseUrl: String,
        token: String,
        clipId: String,
        cacheDir: File,
    ): Result<File> =
        withContext(Dispatchers.IO) {
            runCatching {
                val safeBase = normalizeSecureBaseUrl(baseUrl)
                val encodedClip = java.net.URLEncoder.encode(clipId, "UTF-8").replace("+", "%20")
                val request = Request.Builder()
                    .url("$safeBase/api/clips/$encodedClip/audio")
                    .header("Authorization", "Bearer ${token.trim()}")
                    .get()
                    .build()

                client.newCall(request).execute().use { response ->
                    check(response.isSuccessful) { "audio fetch failed (${response.code})" }
                    val contentType = response.header("Content-Type").orEmpty().lowercase()
                    val ext = when {
                        contentType.contains("ogg") || contentType.contains("opus") -> "opus"
                        contentType.contains("mp4") || contentType.contains("m4a") -> "m4a"
                        else -> "wav"
                    }
                    val safeName = clipId.replace(Regex("[^A-Za-z0-9._-]"), "_")
                    val outFile = File(cacheDir, "playback_$safeName.$ext")
                    val bytes = response.body?.bytes() ?: error("empty audio response")
                    outFile.writeBytes(bytes)
                    outFile
                }
            }
        }

    suspend fun labelSpeaker(baseUrl: String, token: String, clusterId: String, name: String): Result<Unit> =
        withContext(Dispatchers.IO) {
            runCatching {
                val safeBase = normalizeSecureBaseUrl(baseUrl)
                val body = JSONObject().put("name", name.trim()).toString().toRequestBody(jsonMediaType)
                val encodedCluster = java.net.URLEncoder.encode(clusterId, "UTF-8").replace("+", "%20")
                val request = Request.Builder()
                    .url("$safeBase/api/speakers/$encodedCluster/label")
                    .header("Authorization", "Bearer ${token.trim()}")
                    .post(body)
                    .build()

                client.newCall(request).execute().use { response ->
                    check(response.isSuccessful) { "label failed (${response.code})" }
                }
            }
        }

    suspend fun fetchRetention(baseUrl: String, token: String): Result<RetentionSettings> =
        withContext(Dispatchers.IO) {
            runCatching {
                val safeBase = normalizeSecureBaseUrl(baseUrl)
                val request = Request.Builder()
                    .url("$safeBase/api/settings/retention")
                    .header("Authorization", "Bearer ${token.trim()}")
                    .get()
                    .build()
                client.newCall(request).execute().use { response ->
                    check(response.isSuccessful) { "retention fetch failed (${response.code})" }
                    val obj = JSONObject(response.body?.string().orEmpty())
                    RetentionSettings(
                        enabled = obj.getBoolean("enabled"),
                        maxAgeDays = obj.getInt("max_age_days"),
                    )
                }
            }
        }

    suspend fun updateRetention(baseUrl: String, token: String, settings: RetentionSettings): Result<Unit> =
        withContext(Dispatchers.IO) {
            runCatching {
                val safeBase = normalizeSecureBaseUrl(baseUrl)
                val payload = JSONObject()
                    .put("enabled", settings.enabled)
                    .put("max_age_days", settings.maxAgeDays)
                    .toString()
                    .toRequestBody(jsonMediaType)
                val request = Request.Builder()
                    .url("$safeBase/api/settings/retention")
                    .header("Authorization", "Bearer ${token.trim()}")
                    .put(payload)
                    .build()
                client.newCall(request).execute().use { response ->
                    check(response.isSuccessful) { "retention update failed (${response.code})" }
                }
            }
        }

    companion object {
        const val DEFAULT_PAGE_SIZE = 20
        // Server caps GET /api/timeline at 200; requesting pageSize + 1 needs pageSize <= 199.
        const val MAX_PAGE_SIZE = 199

        internal fun clipContentType(file: File): String = when (file.extension.lowercase()) {
            "opus", "ogg" -> "audio/ogg"
            "m4a", "mp4" -> "audio/mp4"
            else -> "audio/wav"
        }

        internal data class PageQueryParams(
            val page: Int,
            val pageSize: Int,
            val limit: Int,
            val offset: Int,
        )

        internal fun pageQueryParams(page: Int, pageSize: Int): PageQueryParams {
            val safePage = page.coerceAtLeast(0)
            val safePageSize = pageSize.coerceIn(1, MAX_PAGE_SIZE)
            return PageQueryParams(
                page = safePage,
                pageSize = safePageSize,
                limit = safePageSize + 1,
                offset = safePage * safePageSize,
            )
        }

        internal fun buildConversationsUrl(
            baseUrl: String,
            date: String,
            tzOffsetMinutes: Int,
        ): String = "$baseUrl/api/conversations".toHttpUrl().newBuilder()
            .addQueryParameter("date", date.trim())
            .addQueryParameter("tz_offset_minutes", tzOffsetMinutes.toString())
            .build()
            .toString()

        internal fun buildTimelineUrl(
            baseUrl: String,
            speakerFilter: String? = null,
            limit: Int? = null,
            offset: Int? = null,
        ): String {
            val builder = "$baseUrl/api/timeline".toHttpUrl().newBuilder()
            if (!speakerFilter.isNullOrBlank()) {
                builder.addQueryParameter("speaker", speakerFilter.trim())
            }
            if (limit != null) {
                builder.addQueryParameter("limit", limit.toString())
            }
            if (offset != null && offset > 0) {
                builder.addQueryParameter("offset", offset.toString())
            }
            return builder.build().toString()
        }

        internal fun sliceTimelinePage(
            fetched: List<TimelineEntry>,
            page: Int,
            pageSize: Int,
        ): TimelinePage = TimelinePage(
            entries = fetched.take(pageSize),
            page = page,
            hasNextPage = fetched.size > pageSize,
        )
    }
}
