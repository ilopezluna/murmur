//! HTTP API handlers, static web UI routes, and router for `murmur-server`.

use std::sync::{Arc, Mutex};

use axum::body::Bytes;
use axum::extract::{DefaultBodyLimit, Path, Query, Request, State};
use axum::http::{HeaderMap, HeaderValue, StatusCode, header};
use axum::middleware::{self, Next};
use axum::response::{Html, IntoResponse, Response};
use axum::routing::{delete, get, post, put};
use axum::{Json, Router};
use chrono::{DateTime, NaiveDate, Utc};
use murmur_core::clip::{
    AudioFormat, Clip, MAX_CLIP_DURATION_MS, local_day_bounds, parse_http_range, validate_clip_id,
};
use murmur_core::speaker::SpeakerError;
use serde::{Deserialize, Serialize};

use crate::db::{ClipWithParticipants, DbError, LabeledSpeaker, NewClip, SqliteStore};
use crate::processor::ProcessorHub;
use crate::storage::{AudioStore, StorageError};

/// Maximum payload accepted by `POST /api/clips` (64 MiB).
pub const MAX_CLIP_UPLOAD_BYTES: usize = 64 * 1024 * 1024;

const INDEX_HTML: &str = include_str!("../../../web/index.html");
const STYLE_CSS: &str = include_str!("../../../web/style.css");
const APP_JS: &str = include_str!("../../../web/app.js");

/// Shared authoritative application state.
pub struct AppState {
    pub store: Arc<Mutex<SqliteStore>>,
    pub audio_store: Arc<dyn AudioStore>,
    pub processors: ProcessorHub,
    pub api_token: String,
    pub match_threshold: f32,
    pub suggestion_threshold: f32,
}

#[derive(Serialize)]
struct HealthResponse {
    status: &'static str,
}

#[derive(Deserialize)]
pub struct ClipsQuery {
    pub date: String,
    #[serde(default)]
    pub tz_offset_minutes: i32,
}

#[derive(Deserialize)]
pub struct LabelRequest {
    pub name: String,
}

#[derive(Serialize)]
struct ErrorBody {
    error: String,
}

pub enum ApiError {
    BadRequest(String),
    Unauthorized(String),
    NotFound(String),
    Conflict(String),
    Internal(String),
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        let (status, msg) = match self {
            ApiError::BadRequest(m) => (StatusCode::BAD_REQUEST, m),
            ApiError::Unauthorized(m) => (StatusCode::UNAUTHORIZED, m),
            ApiError::NotFound(m) => (StatusCode::NOT_FOUND, m),
            ApiError::Conflict(m) => (StatusCode::CONFLICT, m),
            ApiError::Internal(m) => (StatusCode::INTERNAL_SERVER_ERROR, m),
        };
        (status, Json(ErrorBody { error: msg })).into_response()
    }
}

impl From<DbError> for ApiError {
    fn from(err: DbError) -> Self {
        match err {
            DbError::Speaker(SpeakerError::ClusterNotFound(id)) => {
                ApiError::NotFound(format!("speaker `{id}` not found"))
            }
            DbError::Speaker(SpeakerError::EmptyName) => {
                ApiError::BadRequest("speaker name cannot be empty".to_string())
            }
            DbError::ParticipantNotFound(pid, cid) => {
                ApiError::NotFound(format!("participant `{pid}` not found on clip `{cid}`"))
            }
            other => ApiError::Internal(other.to_string()),
        }
    }
}

pub fn router(state: Arc<AppState>) -> Router {
    let protected = Router::new()
        .route(
            "/api/clips",
            post(upload_clip)
                .layer(DefaultBodyLimit::max(MAX_CLIP_UPLOAD_BYTES))
                .get(list_clips),
        )
        .route("/api/clips/{clip_id}", delete(delete_clip))
        .route("/api/clips/{clip_id}/audio", get(get_clip_audio))
        .route(
            "/api/clips/{clip_id}/participants/{participant_id}",
            put(reassign_participant),
        )
        .route("/api/speakers", get(list_speakers))
        .route("/api/speakers/{speaker_id}/label", post(label_speaker))
        .layer(middleware::from_fn_with_state(
            state.clone(),
            require_bearer_token,
        ));

    Router::new()
        .route("/", get(serve_index))
        .route("/style.css", get(serve_css))
        .route("/app.js", get(serve_js))
        .route("/health", get(health))
        .merge(protected)
        .with_state(state)
}

async fn serve_index() -> Html<&'static str> {
    Html(INDEX_HTML)
}

async fn serve_css() -> impl IntoResponse {
    ([(header::CONTENT_TYPE, "text/css; charset=utf-8")], STYLE_CSS)
}

async fn serve_js() -> impl IntoResponse {
    (
        [(header::CONTENT_TYPE, "application/javascript; charset=utf-8")],
        APP_JS,
    )
}

async fn require_bearer_token(
    State(state): State<Arc<AppState>>,
    req: Request,
    next: Next,
) -> Result<Response, ApiError> {
    let provided = req
        .headers()
        .get(header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.strip_prefix("Bearer "));

    match provided {
        Some(token) if token == state.api_token => Ok(next.run(req).await),
        _ => Err(ApiError::Unauthorized(
            "missing or invalid bearer token".to_string(),
        )),
    }
}

async fn health() -> Json<HealthResponse> {
    Json(HealthResponse { status: "ok" })
}

async fn upload_clip(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    body: Bytes,
) -> Result<(StatusCode, Json<Clip>), ApiError> {
    if body.is_empty() {
        return Err(ApiError::BadRequest("empty audio payload".to_string()));
    }

    let content_type = headers
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok());
    let audio_format = AudioFormat::detect(content_type, &body).ok_or_else(|| {
        ApiError::BadRequest(
            "unsupported audio format (expected WAV, Ogg Opus, or M4A)".to_string(),
        )
    })?;

    let now = Utc::now();
    let clip_id = match headers.get("x-clip-id").and_then(|v| v.to_str().ok()) {
        Some(raw) => validate_clip_id(raw).map_err(|e| ApiError::BadRequest(e.to_string()))?,
        None => format!("clip-{}", now.timestamp_nanos_opt().unwrap_or(0)),
    };

    let captured_at = headers
        .get("x-captured-at-ms")
        .and_then(|v| v.to_str().ok())
        .and_then(|raw| raw.trim().parse::<i64>().ok())
        .and_then(DateTime::from_timestamp_millis)
        .or_else(|| {
            headers
                .get("x-recorded-at")
                .and_then(|v| v.to_str().ok())
                .and_then(|raw| DateTime::parse_from_rfc3339(raw).ok())
                .map(|dt| dt.with_timezone(&Utc))
        })
        .unwrap_or(now);

    let duration_ms = headers
        .get("x-duration-ms")
        .and_then(|v| v.to_str().ok())
        .and_then(|raw| raw.trim().parse::<i64>().ok())
        .filter(|&d| (0..=MAX_CLIP_DURATION_MS).contains(&d));
    let mean_rms = headers
        .get("x-mean-rms")
        .and_then(|v| v.to_str().ok())
        .and_then(|raw| raw.trim().parse::<f64>().ok())
        .filter(|v| v.is_finite() && *v >= 0.0);
    let tz_offset_minutes = headers
        .get("x-tz-offset-minutes")
        .and_then(|v| v.to_str().ok())
        .and_then(|raw| raw.trim().parse::<i32>().ok())
        .filter(|m| (-840..=840).contains(m));

    {
        let store = state
            .store
            .lock()
            .map_err(|_| ApiError::Internal("store lock poisoned".to_string()))?;
        if store.clip_exists(&clip_id)? {
            return Err(ApiError::Conflict(format!("clip `{clip_id}` already exists")));
        }
    }

    let size_bytes = body.len() as u64;
    let canonical_ct = audio_format.content_type().to_string();

    let audio_store = state.audio_store.clone();
    let cid = clip_id.clone();
    let payload = body.to_vec();
    let ct_for_put = canonical_ct.clone();
    let storage_key =
        tokio::task::spawn_blocking(move || audio_store.put(&cid, &payload, &ct_for_put))
            .await
            .map_err(|e| ApiError::Internal(format!("storage worker panicked: {e}")))?
            .map_err(|e| ApiError::Internal(format!("failed to persist clip: {e}")))?;

    let insert_result: Result<Clip, ApiError> = (|| {
        let store = state
            .store
            .lock()
            .map_err(|_| ApiError::Internal("store lock poisoned".to_string()))?;
        if store.clip_exists(&clip_id)? {
            return Err(ApiError::Conflict(format!("clip `{clip_id}` already exists")));
        }
        let clip = store.insert_clip(&NewClip {
            id: &clip_id,
            storage_key: &storage_key,
            content_type: &canonical_ct,
            size_bytes,
            captured_at,
            uploaded_at: now,
            duration_ms,
            mean_rms,
            tz_offset_minutes,
        })?;
        Ok(clip)
    })();

    let clip = match insert_result {
        Ok(clip) => clip,
        Err(err) => {
            if !matches!(err, ApiError::Conflict(_)) {
                let audio_store = state.audio_store.clone();
                let cid = clip_id.clone();
                let key = storage_key.clone();
                let _ =
                    tokio::task::spawn_blocking(move || audio_store.delete(&cid, Some(&key))).await;
            }
            return Err(err);
        }
    };

    state.processors.notify_all();

    eprintln!(
        "[api] POST /api/clips clip_id={} bytes={} content_type={}",
        clip.id, clip.size_bytes, clip.content_type
    );

    Ok((StatusCode::CREATED, Json(clip)))
}

async fn list_clips(
    State(state): State<Arc<AppState>>,
    Query(query): Query<ClipsQuery>,
) -> Result<Json<Vec<ClipWithParticipants>>, ApiError> {
    let date = NaiveDate::parse_from_str(query.date.trim(), "%Y-%m-%d")
        .map_err(|_| ApiError::BadRequest("date must be formatted as YYYY-MM-DD".to_string()))?;
    let (start_utc, end_utc) =
        local_day_bounds(date, query.tz_offset_minutes).ok_or_else(|| {
            ApiError::BadRequest("tz_offset_minutes must be between -840 and 840".to_string())
        })?;

    let store = state
        .store
        .lock()
        .map_err(|_| ApiError::Internal("store lock poisoned".to_string()))?;
    let clips = store.list_clips_with_participants_in_range(start_utc, end_utc)?;
    Ok(Json(clips))
}

async fn get_clip_audio(
    State(state): State<Arc<AppState>>,
    Path(raw_clip_id): Path<String>,
    headers: HeaderMap,
) -> Result<Response, ApiError> {
    let clip_id =
        validate_clip_id(&raw_clip_id).map_err(|e| ApiError::BadRequest(e.to_string()))?;
    let stored_clip = {
        let store = state
            .store
            .lock()
            .map_err(|_| ApiError::Internal("store lock poisoned".to_string()))?;
        store.get_clip(&clip_id)?
    };
    let Some(stored_clip) = stored_clip else {
        return Err(ApiError::NotFound(format!("clip `{clip_id}` not found")));
    };

    let audio_store = state.audio_store.clone();
    let cid = clip_id.clone();
    let key = stored_clip.storage_key;
    // shortcut: loads full clip bytes into memory before slicing Range; upgrade to streaming reads if clips grow beyond a few MiB.
    let stored = tokio::task::spawn_blocking(move || audio_store.get(&cid, Some(&key)))
        .await
        .map_err(|e| ApiError::Internal(format!("storage worker panicked: {e}")))?
        .map_err(|e| match e {
            StorageError::NotFound(_) => {
                ApiError::NotFound(format!("audio file for clip `{clip_id}` not found"))
            }
            StorageError::Backend(msg) => {
                ApiError::Internal(format!("failed to read clip audio: {msg}"))
            }
        })?;

    let total_len = stored.bytes.len() as u64;
    let content_type = HeaderValue::from_str(&stored.content_type)
        .unwrap_or_else(|_| HeaderValue::from_static("application/octet-stream"));

    if let Some(range_header) = headers.get(header::RANGE).and_then(|v| v.to_str().ok()) {
        match parse_http_range(range_header, total_len) {
            Ok(range) => {
                let slice = stored.bytes[range.start as usize..=range.end as usize].to_vec();
                let mut res = (StatusCode::PARTIAL_CONTENT, slice).into_response();
                let h = res.headers_mut();
                h.insert(header::CONTENT_TYPE, content_type);
                h.insert(header::ACCEPT_RANGES, HeaderValue::from_static("bytes"));
                h.insert(
                    header::CONTENT_LENGTH,
                    HeaderValue::from_str(&range.len().to_string()).unwrap(),
                );
                h.insert(
                    header::CONTENT_RANGE,
                    HeaderValue::from_str(&format!(
                        "bytes {}-{}/{total_len}",
                        range.start, range.end
                    ))
                    .unwrap(),
                );
                return Ok(res);
            }
            Err(_) => {
                let mut res = StatusCode::RANGE_NOT_SATISFIABLE.into_response();
                res.headers_mut().insert(
                    header::CONTENT_RANGE,
                    HeaderValue::from_str(&format!("bytes */{total_len}")).unwrap(),
                );
                return Ok(res);
            }
        }
    }

    let mut res = (StatusCode::OK, stored.bytes).into_response();
    let h = res.headers_mut();
    h.insert(header::CONTENT_TYPE, content_type);
    h.insert(header::ACCEPT_RANGES, HeaderValue::from_static("bytes"));
    h.insert(
        header::CONTENT_LENGTH,
        HeaderValue::from_str(&total_len.to_string()).unwrap(),
    );
    Ok(res)
}

async fn delete_clip(
    State(state): State<Arc<AppState>>,
    Path(raw_clip_id): Path<String>,
) -> Result<StatusCode, ApiError> {
    let clip_id =
        validate_clip_id(&raw_clip_id).map_err(|e| ApiError::BadRequest(e.to_string()))?;
    let stored_clip = {
        let store = state
            .store
            .lock()
            .map_err(|_| ApiError::Internal("store lock poisoned".to_string()))?;
        store.get_clip(&clip_id)?
    };
    let Some(stored_clip) = stored_clip else {
        return Err(ApiError::NotFound(format!("clip `{clip_id}` not found")));
    };

    let audio_store = state.audio_store.clone();
    let cid = clip_id.clone();
    let key = stored_clip.storage_key;
    tokio::task::spawn_blocking(move || audio_store.delete(&cid, Some(&key)))
        .await
        .map_err(|e| ApiError::Internal(format!("storage worker panicked: {e}")))?
        .map_err(|e| ApiError::Internal(format!("failed to delete clip audio: {e}")))?;

    let mut store = state
        .store
        .lock()
        .map_err(|_| ApiError::Internal("store lock poisoned".to_string()))?;
    store.delete_clip(&clip_id)?;

    eprintln!("[api] DELETE /api/clips/{clip_id}");
    Ok(StatusCode::NO_CONTENT)
}

async fn list_speakers(
    State(state): State<Arc<AppState>>,
) -> Result<Json<Vec<LabeledSpeaker>>, ApiError> {
    let store = state
        .store
        .lock()
        .map_err(|_| ApiError::Internal("store lock poisoned".to_string()))?;
    Ok(Json(store.list_labeled_speakers()?))
}

async fn label_speaker(
    State(state): State<Arc<AppState>>,
    Path(speaker_id): Path<String>,
    Json(req): Json<LabelRequest>,
) -> Result<StatusCode, ApiError> {
    let mut store = state
        .store
        .lock()
        .map_err(|_| ApiError::Internal("store lock poisoned".to_string()))?;
    store.label_speaker_cluster(
        &speaker_id,
        &req.name,
        state.match_threshold,
        state.suggestion_threshold,
    )?;
    Ok(StatusCode::NO_CONTENT)
}

async fn reassign_participant(
    State(state): State<Arc<AppState>>,
    Path((raw_clip_id, participant_id)): Path<(String, i64)>,
    Json(req): Json<LabelRequest>,
) -> Result<StatusCode, ApiError> {
    let clip_id =
        validate_clip_id(&raw_clip_id).map_err(|e| ApiError::BadRequest(e.to_string()))?;
    let mut store = state
        .store
        .lock()
        .map_err(|_| ApiError::Internal("store lock poisoned".to_string()))?;
    store.reassign_clip_participant(
        &clip_id,
        participant_id,
        &req.name,
        state.match_threshold,
        state.suggestion_threshold,
    )?;
    Ok(StatusCode::NO_CONTENT)
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use axum::body::Body;
    use axum::http::Request;
    use http_body_util::BodyExt;
    use murmur_core::speaker::{
        DEFAULT_MATCH_THRESHOLD, DEFAULT_SUGGESTION_THRESHOLD, DetectedVoice,
    };
    use tower::ServiceExt;

    use super::*;
    use crate::processor::{ClipContext, PostProcessor, run_one_job};
    use crate::speaker_id::{SpeakerIdProcessor, VoiceExtractor};
    use crate::storage::{LocalDiskStore, StoredAudio};

    const TEST_TOKEN: &str = "test-secret-token";

    fn fake_opus_bytes(tag: u8) -> Vec<u8> {
        let mut bytes = b"OggS".to_vec();
        bytes.extend_from_slice(&[tag; 96]);
        bytes
    }

    struct FakeVoiceExtractor;
    impl VoiceExtractor for FakeVoiceExtractor {
        fn extract_voices(&self, audio: &StoredAudio) -> Result<Vec<DetectedVoice>, String> {
            let tag = audio.bytes.get(4).copied().unwrap_or(1);
            let emb = match tag {
                1 => vec![1.0, 0.0, 0.0],
                2 => vec![0.96, 0.28, 0.0],
                _ => vec![0.0, 1.0, 0.0],
            };
            Ok(vec![DetectedVoice {
                start_secs: 0.0,
                end_secs: 2.0,
                embedding: emb,
            }])
        }
    }

    struct CountingProcessor {
        hits: Arc<AtomicUsize>,
    }
    impl PostProcessor for CountingProcessor {
        fn name(&self) -> &'static str {
            "counter"
        }
        fn process(&self, _ctx: &ClipContext, _store: &Mutex<SqliteStore>) -> Result<(), String> {
            self.hits.fetch_add(1, Ordering::SeqCst);
            Ok(())
        }
    }

    fn test_state(clips_dir: PathBuf) -> Arc<AppState> {
        Arc::new(AppState {
            store: Arc::new(Mutex::new(SqliteStore::open_in_memory().unwrap())),
            audio_store: Arc::new(LocalDiskStore::new(clips_dir)),
            processors: ProcessorHub::default(),
            api_token: TEST_TOKEN.to_string(),
            match_threshold: DEFAULT_MATCH_THRESHOLD,
            suggestion_threshold: DEFAULT_SUGGESTION_THRESHOLD,
        })
    }

    #[tokio::test]
    async fn web_ui_and_health_are_public_while_api_requires_bearer_token() {
        let dir = tempfile::tempdir().unwrap();
        let app = router(test_state(dir.path().join("clips")));

        let index = app
            .clone()
            .oneshot(Request::builder().uri("/").body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(index.status(), StatusCode::OK);

        let health = app
            .clone()
            .oneshot(Request::builder().uri("/health").body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(health.status(), StatusCode::OK);

        let api_res = app
            .oneshot(
                Request::builder()
                    .uri("/api/clips?date=2026-12-26")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(api_res.status(), StatusCode::UNAUTHORIZED);
    }

    #[tokio::test]
    async fn upload_postprocess_auto_label_reassign_and_idempotency() {
        let dir = tempfile::tempdir().unwrap();
        let state = test_state(dir.path().join("clips"));
        let app = router(state.clone());

        let captured_ms = 1_798_279_200_000_i64; // 2026-12-26T10:00:00Z
        let upload1 = Request::builder()
            .method("POST")
            .uri("/api/clips")
            .header("authorization", format!("Bearer {TEST_TOKEN}"))
            .header("content-type", "audio/ogg")
            .header("x-clip-id", "clip-1")
            .header("x-captured-at-ms", captured_ms.to_string())
            .header("x-duration-ms", "2000")
            .body(Body::from(fake_opus_bytes(1)))
            .unwrap();
        assert_eq!(
            app.clone().oneshot(upload1).await.unwrap().status(),
            StatusCode::CREATED
        );

        // Two independent processors run on the same clip.
        let speaker_proc = SpeakerIdProcessor::new(
            Arc::new(FakeVoiceExtractor),
            DEFAULT_MATCH_THRESHOLD,
            DEFAULT_SUGGESTION_THRESHOLD,
        );
        let counter_hits = Arc::new(AtomicUsize::new(0));
        let counter_proc = CountingProcessor {
            hits: counter_hits.clone(),
        };

        assert!(run_one_job(&speaker_proc, &state.store, state.audio_store.as_ref()));
        assert!(!run_one_job(&speaker_proc, &state.store, state.audio_store.as_ref()));
        assert!(run_one_job(&counter_proc, &state.store, state.audio_store.as_ref()));
        assert_eq!(counter_hits.load(Ordering::SeqCst), 1);

        // Re-running speaker_id directly on clip-1 is idempotent (still 1 participant, 1 sample).
        let stored_audio = state.audio_store.get("clip-1", None).unwrap();
        let stored_clip = state.store.lock().unwrap().get_clip("clip-1").unwrap().unwrap();
        speaker_proc
            .process(
                &ClipContext {
                    clip: stored_clip.clip,
                    audio: stored_audio,
                },
                &state.store,
            )
            .unwrap();

        // Label Unknown #1 as Alice retroactively.
        let label_req = Request::builder()
            .method("POST")
            .uri("/api/speakers/Unknown%20%231/label")
            .header("authorization", format!("Bearer {TEST_TOKEN}"))
            .header("content-type", "application/json")
            .body(Body::from(r#"{"name":"Alice"}"#))
            .unwrap();
        assert_eq!(
            app.clone().oneshot(label_req).await.unwrap().status(),
            StatusCode::NO_CONTENT
        );

        // Upload a second clip with a similar voice -> auto-labels as Alice!
        let upload2 = Request::builder()
            .method("POST")
            .uri("/api/clips")
            .header("authorization", format!("Bearer {TEST_TOKEN}"))
            .header("content-type", "audio/ogg")
            .header("x-clip-id", "clip-2")
            .header("x-captured-at-ms", (captured_ms + 5000).to_string())
            .body(Body::from(fake_opus_bytes(2)))
            .unwrap();
        assert_eq!(
            app.clone().oneshot(upload2).await.unwrap().status(),
            StatusCode::CREATED
        );
        assert!(run_one_job(&speaker_proc, &state.store, state.audio_store.as_ref()));

        // Verify GET /api/clips shows both clips labeled Alice.
        let list_req = Request::builder()
            .uri("/api/clips?date=2026-12-26&tz_offset_minutes=0")
            .header("authorization", format!("Bearer {TEST_TOKEN}"))
            .body(Body::empty())
            .unwrap();
        let list_res = app.clone().oneshot(list_req).await.unwrap();
        let body = list_res.into_body().collect().await.unwrap().to_bytes();
        let clips: Vec<ClipWithParticipants> = serde_json::from_slice(&body).unwrap();
        assert_eq!(clips.len(), 2);
        assert_eq!(clips[0].participants.len(), 1);
        assert_eq!(clips[0].participants[0].speaker_label, "Alice");
        assert_eq!(clips[1].participants[0].speaker_label, "Alice");

        // Reassign only clip-2's participant to Bob without affecting clip-1.
        let p2_id = clips[1].participants[0].id;
        let reassign_req = Request::builder()
            .method("PUT")
            .uri(format!("/api/clips/clip-2/participants/{p2_id}"))
            .header("authorization", format!("Bearer {TEST_TOKEN}"))
            .header("content-type", "application/json")
            .body(Body::from(r#"{"name":"Bob"}"#))
            .unwrap();
        assert_eq!(
            app.clone().oneshot(reassign_req).await.unwrap().status(),
            StatusCode::NO_CONTENT
        );

        // Verify GET /api/speakers lists Alice (1) and Bob (1).
        let sp_req = Request::builder()
            .uri("/api/speakers")
            .header("authorization", format!("Bearer {TEST_TOKEN}"))
            .body(Body::empty())
            .unwrap();
        let sp_body = app
            .oneshot(sp_req)
            .await
            .unwrap()
            .into_body()
            .collect()
            .await
            .unwrap()
            .to_bytes();
        let speakers: Vec<LabeledSpeaker> = serde_json::from_slice(&sp_body).unwrap();
        assert_eq!(speakers.len(), 2);
        assert_eq!(speakers[0].name, "Alice");
        assert_eq!(speakers[0].sample_count, 1);
        assert_eq!(speakers[1].name, "Bob");
        assert_eq!(speakers[1].sample_count, 1);
    }

    #[tokio::test]
    async fn labeling_a_speaker_automatically_rematches_existing_unknowns() {
        let dir = tempfile::tempdir().unwrap();
        let state = test_state(dir.path().join("clips"));
        let app = router(state.clone());

        let captured_ms = 1_798_279_200_000_i64;
        for (id, offset) in [("c1", 0), ("c2", 5000)] {
            let req = Request::builder()
                .method("POST")
                .uri("/api/clips")
                .header("authorization", format!("Bearer {TEST_TOKEN}"))
                .header("x-clip-id", id)
                .header("x-captured-at-ms", (captured_ms + offset).to_string())
                .body(Body::from(fake_opus_bytes(1)))
                .unwrap();
            assert_eq!(
                app.clone().oneshot(req).await.unwrap().status(),
                StatusCode::CREATED
            );
        }

        // Seed two separate unknown clusters with embeddings whose cosine similarity is ~0.60 (>= 0.55)
        // when matched against a labeled centroid, simulating an old Unknown created before labeling.
        {
            let mut store = state.store.lock().unwrap();
            store
                .replace_clip_participants(
                    "c1",
                    &[DetectedVoice {
                        start_secs: 0.0,
                        end_secs: 2.0,
                        embedding: vec![1.0, 0.0, 0.0],
                    }],
                    0.99, // force separate unknown cluster
                    0.40,
                )
                .unwrap();
            store
                .replace_clip_participants(
                    "c2",
                    &[DetectedVoice {
                        start_secs: 0.0,
                        end_secs: 2.0,
                        embedding: vec![0.8, 0.6, 0.0],
                    }],
                    0.99, // force Unknown #2
                    0.40,
                )
                .unwrap();
        }

        // Label Unknown #2 as Alice -> Unknown #1 (cos = 0.8 >= 0.55) should automatically become Alice!
        let label_req = Request::builder()
            .method("POST")
            .uri("/api/speakers/Unknown%20%232/label")
            .header("authorization", format!("Bearer {TEST_TOKEN}"))
            .header("content-type", "application/json")
            .body(Body::from(r#"{"name":"Alice"}"#))
            .unwrap();
        assert_eq!(
            app.clone().oneshot(label_req).await.unwrap().status(),
            StatusCode::NO_CONTENT
        );

        let list_req = Request::builder()
            .uri("/api/clips?date=2026-12-26&tz_offset_minutes=0")
            .header("authorization", format!("Bearer {TEST_TOKEN}"))
            .body(Body::empty())
            .unwrap();
        let body = app
            .oneshot(list_req)
            .await
            .unwrap()
            .into_body()
            .collect()
            .await
            .unwrap()
            .to_bytes();
        let clips: Vec<ClipWithParticipants> = serde_json::from_slice(&body).unwrap();
        assert_eq!(clips[0].participants[0].speaker_label, "Alice");
        assert_eq!(clips[1].participants[0].speaker_label, "Alice");
    }

    #[tokio::test]
    async fn range_streaming_and_delete_work_end_to_end() {
        let dir = tempfile::tempdir().unwrap();
        let clips_dir = dir.path().join("clips");
        let app = router(test_state(clips_dir.clone()));

        let payload = fake_opus_bytes(1);
        let upload = Request::builder()
            .method("POST")
            .uri("/api/clips")
            .header("authorization", format!("Bearer {TEST_TOKEN}"))
            .header("x-clip-id", "clip-range")
            .body(Body::from(payload.clone()))
            .unwrap();
        assert_eq!(
            app.clone().oneshot(upload).await.unwrap().status(),
            StatusCode::CREATED
        );

        let range_req = Request::builder()
            .uri("/api/clips/clip-range/audio")
            .header("authorization", format!("Bearer {TEST_TOKEN}"))
            .header(header::RANGE, "bytes=0-3")
            .body(Body::empty())
            .unwrap();
        let res = app.clone().oneshot(range_req).await.unwrap();
        assert_eq!(res.status(), StatusCode::PARTIAL_CONTENT);
        assert_eq!(
            res.into_body().collect().await.unwrap().to_bytes().as_ref(),
            b"OggS"
        );

        let del = Request::builder()
            .method("DELETE")
            .uri("/api/clips/clip-range")
            .header("authorization", format!("Bearer {TEST_TOKEN}"))
            .body(Body::empty())
            .unwrap();
        assert_eq!(
            app.oneshot(del).await.unwrap().status(),
            StatusCode::NO_CONTENT
        );
        assert!(!clips_dir.join("clip-range.opus").exists());
    }
}
