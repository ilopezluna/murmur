package com.ilopezluna.murmur.network

import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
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
    private val wavMediaType = "audio/wav".toMediaType()

    suspend fun syncPendingClips(baseUrl: String, clipsDir: File): Result<Int> =
        withContext(Dispatchers.IO) {
            runCatching {
                val files = clipsDir.listFiles { f -> f.extension == "wav" }
                    ?.sortedBy { it.name }
                    ?: emptyList()
                var uploaded = 0
                for (file in files) {
                    val clipId = file.nameWithoutExtension
                    val request = Request.Builder()
                        .url("${baseUrl.trimEnd('/')}/api/clips")
                        .header("x-clip-id", clipId)
                        .post(file.asRequestBody(wavMediaType))
                        .build()

                    client.newCall(request).execute().use { response ->
                        check(response.isSuccessful) { "upload failed (${response.code})" }
                    }
                    file.delete()
                    uploaded += 1
                }
                uploaded
            }
        }

    suspend fun fetchTimeline(baseUrl: String, speakerFilter: String? = null): Result<List<TimelineEntry>> =
        withContext(Dispatchers.IO) {
            runCatching {
                val suffix = if (speakerFilter.isNullOrBlank()) "" else "?speaker=${speakerFilter.trim()}"
                val request = Request.Builder()
                    .url("${baseUrl.trimEnd('/')}/api/timeline$suffix")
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

    suspend fun labelSpeaker(baseUrl: String, clusterId: String, name: String): Result<Unit> =
        withContext(Dispatchers.IO) {
            runCatching {
                val body = JSONObject().put("name", name.trim()).toString().toRequestBody(jsonMediaType)
                val encodedCluster = java.net.URLEncoder.encode(clusterId, "UTF-8").replace("+", "%20")
                val request = Request.Builder()
                    .url("${baseUrl.trimEnd('/')}/api/speakers/$encodedCluster/label")
                    .post(body)
                    .build()

                client.newCall(request).execute().use { response ->
                    check(response.isSuccessful) { "label failed (${response.code})" }
                }
            }
        }

    suspend fun fetchRetention(baseUrl: String): Result<RetentionSettings> =
        withContext(Dispatchers.IO) {
            runCatching {
                val request = Request.Builder()
                    .url("${baseUrl.trimEnd('/')}/api/settings/retention")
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

    suspend fun updateRetention(baseUrl: String, settings: RetentionSettings): Result<Unit> =
        withContext(Dispatchers.IO) {
            runCatching {
                val payload = JSONObject()
                    .put("enabled", settings.enabled)
                    .put("max_age_days", settings.maxAgeDays)
                    .toString()
                    .toRequestBody(jsonMediaType)
                val request = Request.Builder()
                    .url("${baseUrl.trimEnd('/')}/api/settings/retention")
                    .put(payload)
                    .build()
                client.newCall(request).execute().use { response ->
                    check(response.isSuccessful) { "retention update failed (${response.code})" }
                }
            }
        }
}
