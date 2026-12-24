//! HTTP API handlers and router for `murmur-server`.

use std::sync::{Arc, Mutex};

use axum::body::Bytes;
use axum::extract::{DefaultBodyLimit, Path, Query, Request, State};
use axum::http::{HeaderMap, StatusCode, header};
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use chrono::{DateTime, NaiveDate, SecondsFormat, Utc};
use murmur_core::conversation::{
    Conversation, group_into_conversations_with_gap, local_day_bounds,
};
use murmur_core::language::{DEFAULT_LANG_HISTORY_SECS, PreviousLanguage};
use murmur_core::retention::{DEFAULT_RETENTION_DAYS, RetentionPolicy};
use murmur_core::speaker::{SpeakerError, SpeakerRegistry};
use serde::{Deserialize, Serialize};
use tokio::sync::Semaphore;

use crate::db::{ClipCaptureMetadata, DbError, SqliteStore, TimelineEntry};
use crate::engine::{AudioInfo, Engine, EngineInput, EngineOptions, EngineOutput, Turn};
use crate::pipeline::{AudioFormat, MAX_DECODED_SAMPLES, PipelineError, TARGET_SAMPLE_RATE};
use crate::storage::{AudioStore, StorageError};

const MAX_CLIP_DURATION_MS: i64 = (MAX_DECODED_SAMPLES as i64 * 1000) / TARGET_SAMPLE_RATE as i64;

/// Maximum WAV payload accepted by `POST /api/clips` (64 MiB, ~34 min at 16 kHz mono PCM16).
pub const MAX_CLIP_UPLOAD_BYTES: usize = 64 * 1024 * 1024;

/// Maximum page size accepted by `GET /api/timeline?limit=...`.
pub const MAX_TIMELINE_PAGE_LIMIT: usize = 200;

/// Shared authoritative application state.
pub struct AppState {
    pub store: Mutex<SqliteStore>,
    pub registry: Mutex<SpeakerRegistry>,
    pub engine: Arc<dyn Engine>,
    pub extraction_semaphore: Arc<Semaphore>,
    pub audio_store: Arc<dyn AudioStore>,
    pub api_token: String,
    pub conversation_gap_secs: i64,
    pub allowed_languages: Vec<String>,
    pub last_language: Mutex<Option<PreviousLanguage>>,
}

#[derive(Serialize)]
struct HealthResponse {
    status: &'static str,
    default_retention_days: i64,
}

#[derive(Deserialize)]
pub struct TimelineQuery {
    pub speaker: Option<String>,
    pub limit: Option<usize>,
    pub offset: Option<usize>,
}

#[derive(Deserialize)]
pub struct ConversationsQuery {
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
            DbError::Domain(SpeakerError::ClusterNotFound(id)) => {
                ApiError::NotFound(format!("cluster `{id}` not found"))
            }
            DbError::Domain(e @ SpeakerError::DimensionMismatch { .. }) => {
                ApiError::Internal(e.to_string())
            }
            DbError::Domain(e) => ApiError::BadRequest(e.to_string()),
            other => ApiError::Internal(other.to_string()),
        }
    }
}

impl From<PipelineError> for ApiError {
    fn from(err: PipelineError) -> Self {
        match err {
            PipelineError::Wav(_) | PipelineError::UnsupportedFormat(_) => {
                ApiError::BadRequest(err.to_string())
            }
            PipelineError::Db(db) => ApiError::from(db),
            other => ApiError::Internal(other.to_string()),
        }
    }
}

pub fn router(state: Arc<AppState>) -> Router {
    let protected = Router::new()
        .route(
            "/api/clips",
            post(upload_clip).layer(DefaultBodyLimit::max(MAX_CLIP_UPLOAD_BYTES)),
        )
        .route("/api/clips/{clip_id}/audio", get(get_clip_audio))
        .route("/api/timeline", get(get_timeline))
        .route("/api/conversations", get(get_conversations))
        .route("/api/speakers/{cluster_id}/label", post(label_speaker))
        .route(
            "/api/settings/retention",
            get(get_retention).put(update_retention),
        )
        .layer(middleware::from_fn_with_state(
            state.clone(),
            require_bearer_token,
        ));

    Router::new()
        .route("/health", get(health))
        .merge(protected)
        .with_state(state)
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
        _ => Err(ApiError::Unauthorized("missing or invalid bearer token".to_string())),
    }
}

async fn health() -> Json<HealthResponse> {
    Json(HealthResponse {
        status: "ok",
        default_retention_days: DEFAULT_RETENTION_DAYS,
    })
}

fn validate_clip_id(raw: &str) -> Result<String, ApiError> {
    let trimmed = raw.trim();
    if trimmed.is_empty()
        || trimmed.len() > 128
        || trimmed.contains("..")
        || trimmed.starts_with('.')
        || !trimmed
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_' || c == '.')
    {
        return Err(ApiError::BadRequest(
            "x-clip-id must be 1..=128 ASCII chars ([A-Za-z0-9._-]) without '..'".to_string(),
        ));
    }
    Ok(trimmed.to_string())
}

/// Computes the language hint for a clip from the previous clip's detected language.
pub fn compute_language_hint(
    last_language: Option<&PreviousLanguage>,
    clip_time: DateTime<Utc>,
    allowed_languages: &[String],
) -> Option<String> {
    last_language
        .filter(|prev| {
            let elapsed = clip_time - prev.at;
            elapsed >= chrono::Duration::zero()
                && elapsed <= chrono::Duration::seconds(DEFAULT_LANG_HISTORY_SECS)
                && allowed_languages.iter().any(|l| l == &prev.language)
        })
        .map(|prev| prev.language.clone())
}

/// Updates the rolling language history from the last turn carrying a detected language.
pub fn update_last_language(
    last_language: &mut Option<PreviousLanguage>,
    output: &EngineOutput,
    clip_time: DateTime<Utc>,
) {
    if let Some(lang) = output.turns.iter().rev().find_map(|t| t.language.clone()) {
        *last_language = Some(PreviousLanguage {
            language: lang,
            at: clip_time,
        });
    }
}

/// Fills missing duration/RMS fields on `capture_meta` from engine-computed audio metrics.
pub fn backfill_capture_meta(capture_meta: &mut ClipCaptureMetadata, audio: &AudioInfo) {
    if capture_meta.duration_ms.is_none() {
        let computed_ms = ((audio.duration_secs as f64) * 1000.0).round() as i64;
        capture_meta.duration_ms = Some(computed_ms.clamp(0, MAX_CLIP_DURATION_MS));
    }
    if capture_meta.mean_rms.is_none() {
        capture_meta.mean_rms = Some(audio.rms as f64);
    }
}

/// Splits engine turns into the parallel vectors expected by `SqliteStore` batch persistence.
#[allow(clippy::type_complexity)]
pub fn turns_to_batch(
    turns: Vec<Turn>,
) -> (
    Vec<(String, murmur_core::speaker::Embedding)>,
    Vec<(Option<f32>, Option<f32>)>,
    Vec<Option<String>>,
) {
    let mut items = Vec::with_capacity(turns.len());
    let mut offsets = Vec::with_capacity(turns.len());
    let mut languages = Vec::with_capacity(turns.len());
    for turn in turns {
        items.push((turn.text, turn.embedding));
        offsets.push((Some(turn.start_secs), Some(turn.end_secs)));
        languages.push(turn.language);
    }
    (items, offsets, languages)
}

async fn upload_clip(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    body: Bytes,
) -> Result<(StatusCode, Json<Vec<TimelineEntry>>), ApiError> {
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
        Some(raw) => validate_clip_id(raw)?,
        None => format!("clip-{}", now.timestamp_nanos_opt().unwrap_or(0)),
    };

    let recorded_at = headers
        .get("x-recorded-at")
        .and_then(|v| v.to_str().ok())
        .and_then(|raw| DateTime::parse_from_rfc3339(raw).ok())
        .map(|dt| dt.with_timezone(&Utc))
        .unwrap_or(now);

    let captured_at = headers
        .get("x-captured-at-ms")
        .and_then(|v| v.to_str().ok())
        .and_then(|raw| raw.trim().parse::<i64>().ok())
        .and_then(DateTime::from_timestamp_millis);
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

    let mut capture_meta = ClipCaptureMetadata {
        captured_at,
        duration_ms,
        mean_rms,
        tz_offset_minutes,
    };

    {
        let store = state
            .store
            .lock()
            .map_err(|_| ApiError::Internal("store lock poisoned".to_string()))?;
        if store.clip_exists(&clip_id)? {
            return Err(ApiError::Conflict(format!("clip `{clip_id}` already exists")));
        }
    }

    // Serialize heavy audio-engine extraction (1 at a time) without holding DB/registry locks.
    let _permit = state
        .extraction_semaphore
        .acquire()
        .await
        .map_err(|_| ApiError::Internal("extraction semaphore closed".to_string()))?;
    let engine = state.engine.clone();
    let clip_time = capture_meta.captured_at.unwrap_or(recorded_at);
    let language_hint = state
        .last_language
        .lock()
        .ok()
        .and_then(|g| compute_language_hint(g.as_ref(), clip_time, &state.allowed_languages));
    let engine_input = EngineInput {
        audio_bytes: body.to_vec(),
        content_type: content_type.map(ToString::to_string),
        options: EngineOptions {
            language_hint,
            allowed_languages: state.allowed_languages.clone(),
        },
    };
    let output = tokio::task::spawn_blocking(move || engine.process(engine_input))
        .await
        .map_err(|e| ApiError::Internal(format!("pipeline worker panicked: {e}")))??;

    if let Ok(mut guard) = state.last_language.lock() {
        update_last_language(&mut guard, &output, clip_time);
    }

    backfill_capture_meta(&mut capture_meta, &output.audio);

    if !output.is_speech || output.turns.is_empty() {
        eprintln!(
            "[api] POST /api/clips clip_id={clip_id} bytes={} segments=0 (discarded)",
            body.len()
        );
        return Ok((StatusCode::CREATED, Json(Vec::new())));
    }

    let (items, offsets, languages) = turns_to_batch(output.turns);

    // Persist the audio through the pluggable AudioStore before committing SQLite while
    // still holding `_permit` so two concurrent uploads with the same `clip_id` never race.
    let policy = {
        let store = state
            .store
            .lock()
            .map_err(|_| ApiError::Internal("store lock poisoned".to_string()))?;
        if store.clip_exists(&clip_id)? {
            return Err(ApiError::Conflict(format!("clip `{clip_id}` already exists")));
        }
        store.retention_policy()?
    };
    let keep_audio = !policy.should_delete_immediately();

    let stored_key = if keep_audio {
        let audio_store = state.audio_store.clone();
        let cid = clip_id.clone();
        let payload = body.to_vec();
        let ct = audio_format.content_type().to_string();
        let key = tokio::task::spawn_blocking(move || audio_store.put(&cid, &payload, &ct))
            .await
            .map_err(|e| ApiError::Internal(format!("storage worker panicked: {e}")))?
            .map_err(|e| ApiError::Internal(format!("failed to persist clip: {e}")))?;
        Some(key)
    } else {
        None
    };

    let commit_result: Result<Vec<TimelineEntry>, ApiError> = (|| {
        let mut store = state
            .store
            .lock()
            .map_err(|_| ApiError::Internal("store lock poisoned".to_string()))?;
        if store.clip_exists(&clip_id)? {
            return Err(ApiError::Conflict(format!("clip `{clip_id}` already exists")));
        }

        let mut registry = state
            .registry
            .lock()
            .map_err(|_| ApiError::Internal("registry lock poisoned".to_string()))?;

        let clip_tuple = stored_key.as_deref().map(|key| (clip_id.as_str(), key));
        let segments = store.record_clip_batch_full(
            &mut registry,
            Some(&clip_id),
            clip_tuple,
            &items,
            &offsets,
            &languages,
            recorded_at,
            &capture_meta,
        )?;

        let captured_at_str = capture_meta
            .captured_at
            .map(|dt| dt.to_rfc3339_opts(SecondsFormat::Millis, true));

        let entries: Vec<TimelineEntry> = segments
            .into_iter()
            .enumerate()
            .map(|(idx, seg)| {
                let (label, _) = registry
                    .segment_attribution(seg.id)
                    .unwrap_or((&seg.cluster_id, None));
                let (start_secs, end_secs) = offsets.get(idx).copied().unwrap_or((None, None));
                let language = languages.get(idx).cloned().flatten();
                TimelineEntry {
                    id: seg.id,
                    cluster_id: seg.cluster_id.clone(),
                    speaker_label: label.to_string(),
                    suggested_name: seg.suggested_name,
                    text: seg.text,
                    recorded_at: recorded_at.to_rfc3339_opts(SecondsFormat::Millis, true),
                    captured_at: captured_at_str.clone(),
                    clip_id: keep_audio.then(|| clip_id.clone()),
                    start_secs,
                    end_secs,
                    language,
                }
            })
            .collect();
        Ok(entries)
    })();

    let entries = match commit_result {
        Ok(entries) => entries,
        Err(err) => {
            if !matches!(err, ApiError::Conflict(_))
                && let Some(key) = stored_key
            {
                let audio_store = state.audio_store.clone();
                let cid = clip_id.clone();
                let _ =
                    tokio::task::spawn_blocking(move || audio_store.delete(&cid, Some(&key))).await;
            }
            return Err(err);
        }
    };
    drop(_permit);

    eprintln!(
        "[api] POST /api/clips clip_id={clip_id} bytes={} segments={} kept_audio={keep_audio}",
        body.len(),
        entries.len()
    );

    Ok((StatusCode::CREATED, Json(entries)))
}

async fn get_clip_audio(
    State(state): State<Arc<AppState>>,
    Path(raw_clip_id): Path<String>,
) -> Result<impl IntoResponse, ApiError> {
    let clip_id = validate_clip_id(&raw_clip_id)?;
    let path = {
        let store = state
            .store
            .lock()
            .map_err(|_| ApiError::Internal("store lock poisoned".to_string()))?;
        store.get_clip_path(&clip_id)?
    };
    let Some(file_path) = path else {
        return Err(ApiError::NotFound(format!("clip `{clip_id}` not found")));
    };

    let audio_store = state.audio_store.clone();
    let cid = clip_id.clone();
    let stored = tokio::task::spawn_blocking(move || audio_store.get(&cid, Some(&file_path)))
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

    Ok((
        StatusCode::OK,
        [(header::CONTENT_TYPE, stored.content_type)],
        stored.bytes,
    ))
}

async fn get_timeline(
    State(state): State<Arc<AppState>>,
    Query(query): Query<TimelineQuery>,
) -> Result<Json<Vec<TimelineEntry>>, ApiError> {
    let limit = match query.limit {
        Some(0) => {
            return Err(ApiError::BadRequest(format!(
                "limit must be between 1 and {MAX_TIMELINE_PAGE_LIMIT}"
            )));
        }
        Some(n) => Some(n.min(MAX_TIMELINE_PAGE_LIMIT)),
        None => None,
    };
    let offset = query.offset.unwrap_or(0);

    let store = state
        .store
        .lock()
        .map_err(|_| ApiError::Internal("store lock poisoned".to_string()))?;
    let entries = store.list_timeline_page(query.speaker.as_deref(), limit, offset)?;
    Ok(Json(entries))
}

async fn get_conversations(
    State(state): State<Arc<AppState>>,
    Query(query): Query<ConversationsQuery>,
) -> Result<Json<Vec<Conversation>>, ApiError> {
    let date = NaiveDate::parse_from_str(query.date.trim(), "%Y-%m-%d").map_err(|_| {
        ApiError::BadRequest("date must be formatted as YYYY-MM-DD".to_string())
    })?;
    let (start_utc, end_utc) =
        local_day_bounds(date, query.tz_offset_minutes).ok_or_else(|| {
            ApiError::BadRequest(
                "tz_offset_minutes must be between -840 and 840".to_string(),
            )
        })?;

    let segments = {
        let store = state
            .store
            .lock()
            .map_err(|_| ApiError::Internal("store lock poisoned".to_string()))?;
        store.list_segments_in_range(start_utc, end_utc)?
    };
    let conversations = group_into_conversations_with_gap(&segments, state.conversation_gap_secs);
    Ok(Json(conversations))
}

async fn label_speaker(
    State(state): State<Arc<AppState>>,
    Path(cluster_id): Path<String>,
    Json(req): Json<LabelRequest>,
) -> Result<StatusCode, ApiError> {
    let mut store = state
        .store
        .lock()
        .map_err(|_| ApiError::Internal("store lock poisoned".to_string()))?;
    let mut registry = state
        .registry
        .lock()
        .map_err(|_| ApiError::Internal("registry lock poisoned".to_string()))?;
    store.label_cluster(&mut registry, &cluster_id, req.name)?;
    Ok(StatusCode::NO_CONTENT)
}

async fn get_retention(
    State(state): State<Arc<AppState>>,
) -> Result<Json<RetentionPolicy>, ApiError> {
    let store = state
        .store
        .lock()
        .map_err(|_| ApiError::Internal("store lock poisoned".to_string()))?;
    Ok(Json(store.retention_policy()?))
}

async fn update_retention(
    State(state): State<Arc<AppState>>,
    Json(policy): Json<RetentionPolicy>,
) -> Result<Json<RetentionPolicy>, ApiError> {
    if policy.max_age_days <= 0 {
        return Err(ApiError::BadRequest(
            "max_age_days must be positive".to_string(),
        ));
    }
    let mut store = state
        .store
        .lock()
        .map_err(|_| ApiError::Internal("store lock poisoned".to_string()))?;
    store.set_retention_policy(&policy)?;
    Ok(Json(policy))
}

#[cfg(test)]
mod tests {
    use std::f32::consts::PI;
    use std::path::PathBuf;

    use axum::body::Body;
    use axum::http::Request;
    use http_body_util::BodyExt;
    use murmur_core::conversation::DEFAULT_CONVERSATION_GAP_SECS;
    use murmur_core::speaker::Embedding;
    use tower::ServiceExt;

    use super::*;
    use crate::engine::{
        AudioInfo, ENGINE_SCHEMA_VERSION, EngineOutput, FakeEngine, InProcessEngine, Turn,
    };
    use crate::pipeline::{
        DEFAULT_ALLOWED_LANGUAGES, SpeakerEmbedder, TARGET_SAMPLE_RATE, Transcriber, WholeClipVad,
    };

    const TEST_TOKEN: &str = "test-secret-token";

    struct TestTranscriber;
    impl Transcriber for TestTranscriber {
        fn transcribe(&self, _pcm_16khz: &[f32]) -> Result<String, PipelineError> {
            Ok("Hola des d'Android".to_string())
        }
    }

    struct TestEmbedder;
    impl SpeakerEmbedder for TestEmbedder {
        fn extract_embedding(&self, _pcm_16khz: &[f32]) -> Result<Embedding, PipelineError> {
            Ok(vec![1.0, 0.0, 0.0])
        }
    }

    fn make_wav_bytes_with_samples(sample_count: usize) -> Vec<u8> {
        let mut buf = std::io::Cursor::new(Vec::new());
        let spec = hound::WavSpec {
            channels: 1,
            sample_rate: TARGET_SAMPLE_RATE,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        };
        {
            let mut writer = hound::WavWriter::new(&mut buf, spec).unwrap();
            for i in 0..sample_count {
                let t = i as f32 / TARGET_SAMPLE_RATE as f32;
                let s = (0.25 * (2.0 * PI * 330.0 * t).sin() * i16::MAX as f32) as i16;
                writer.write_sample(s).unwrap();
            }
            writer.finalize().unwrap();
        }
        buf.into_inner()
    }

    fn make_wav_bytes() -> Vec<u8> {
        make_wav_bytes_with_samples(8_000)
    }

    fn test_state_with_engine(clips_dir: PathBuf, engine: Arc<dyn Engine>) -> Arc<AppState> {
        let store = SqliteStore::open_in_memory().unwrap();
        let registry = store.load_registry().unwrap();
        Arc::new(AppState {
            store: Mutex::new(store),
            registry: Mutex::new(registry),
            engine,
            extraction_semaphore: Arc::new(Semaphore::new(1)),
            audio_store: Arc::new(crate::storage::LocalDiskStore::new(clips_dir)),
            api_token: TEST_TOKEN.to_string(),
            conversation_gap_secs: DEFAULT_CONVERSATION_GAP_SECS,
            allowed_languages: DEFAULT_ALLOWED_LANGUAGES
                .iter()
                .map(|s| (*s).to_string())
                .collect(),
            last_language: Mutex::new(None),
        })
    }

    fn test_state(clips_dir: PathBuf) -> Arc<AppState> {
        test_state_with_engine(
            clips_dir,
            Arc::new(InProcessEngine::new(
                WholeClipVad::default(),
                TestTranscriber,
                TestEmbedder,
            )),
        )
    }

    #[tokio::test]
    async fn unauthenticated_api_requests_are_rejected() {
        let dir = tempfile::tempdir().unwrap();
        let app = router(test_state(dir.path().join("clips")));

        let res = app
            .clone()
            .oneshot(Request::builder().uri("/api/timeline").body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(res.status(), StatusCode::UNAUTHORIZED);

        let health_res = app
            .oneshot(Request::builder().uri("/health").body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(health_res.status(), StatusCode::OK);
    }

    #[tokio::test]
    async fn invalid_or_duplicate_uploads_never_leave_files_or_overwrite() {
        let dir = tempfile::tempdir().unwrap();
        let clips_dir = dir.path().join("clips");
        let app = router(test_state(clips_dir.clone()));

        // Invalid WAV is rejected and leaves no files in clips_dir.
        let bad_req = Request::builder()
            .method("POST")
            .uri("/api/clips")
            .header("authorization", format!("Bearer {TEST_TOKEN}"))
            .header("x-clip-id", "bad-clip")
            .body(Body::from(b"not-a-wav".to_vec()))
            .unwrap();
        let res = app.clone().oneshot(bad_req).await.unwrap();
        assert_eq!(res.status(), StatusCode::BAD_REQUEST);
        assert!(!clips_dir.join("bad-clip.wav").exists());

        // Valid upload with Android-style timestamped clip_id succeeds, then duplicate returns 409 Conflict.
        let ok_req = Request::builder()
            .method("POST")
            .uri("/api/clips")
            .header("authorization", format!("Bearer {TEST_TOKEN}"))
            .header("x-clip-id", "2026-12-22T10-50-00.123456Z_abc")
            .body(Body::from(make_wav_bytes()))
            .unwrap();
        let res = app.clone().oneshot(ok_req).await.unwrap();
        assert_eq!(res.status(), StatusCode::CREATED);

        let dup_req = Request::builder()
            .method("POST")
            .uri("/api/clips")
            .header("authorization", format!("Bearer {TEST_TOKEN}"))
            .header("x-clip-id", "2026-12-22T10-50-00.123456Z_abc")
            .body(Body::from(make_wav_bytes()))
            .unwrap();
        let res = app.clone().oneshot(dup_req).await.unwrap();
        assert_eq!(res.status(), StatusCode::CONFLICT);

        // Duplicate detection persists even when retention is disabled (no audio_clips row).
        let ret_req = Request::builder()
            .method("PUT")
            .uri("/api/settings/retention")
            .header("authorization", format!("Bearer {TEST_TOKEN}"))
            .header("content-type", "application/json")
            .body(Body::from(r#"{"enabled":false,"max_age_days":30}"#))
            .unwrap();
        assert_eq!(app.clone().oneshot(ret_req).await.unwrap().status(), StatusCode::OK);

        let no_ret_req = Request::builder()
            .method("POST")
            .uri("/api/clips")
            .header("authorization", format!("Bearer {TEST_TOKEN}"))
            .header("x-clip-id", "clip-no-ret")
            .body(Body::from(make_wav_bytes()))
            .unwrap();
        assert_eq!(app.clone().oneshot(no_ret_req).await.unwrap().status(), StatusCode::CREATED);

        let retry_no_ret = Request::builder()
            .method("POST")
            .uri("/api/clips")
            .header("authorization", format!("Bearer {TEST_TOKEN}"))
            .header("x-clip-id", "clip-no-ret")
            .body(Body::from(make_wav_bytes()))
            .unwrap();
        assert_eq!(app.oneshot(retry_no_ret).await.unwrap().status(), StatusCode::CONFLICT);
    }

    #[tokio::test]
    async fn upload_label_and_query_timeline_end_to_end() {
        let dir = tempfile::tempdir().unwrap();
        let app = router(test_state(dir.path().join("clips")));

        let upload_req = Request::builder()
            .method("POST")
            .uri("/api/clips")
            .header("authorization", format!("Bearer {TEST_TOKEN}"))
            .header("x-clip-id", "clip-abc")
            .body(Body::from(make_wav_bytes()))
            .unwrap();
        let res = app.clone().oneshot(upload_req).await.unwrap();
        assert_eq!(res.status(), StatusCode::CREATED);

        let label_req = Request::builder()
            .method("POST")
            .uri("/api/speakers/Unknown%20%231/label")
            .header("authorization", format!("Bearer {TEST_TOKEN}"))
            .header("content-type", "application/json")
            .body(Body::from(r#"{"name":"Alice"}"#))
            .unwrap();
        let res = app.clone().oneshot(label_req).await.unwrap();
        assert_eq!(res.status(), StatusCode::NO_CONTENT);

        let tl_req = Request::builder()
            .method("GET")
            .uri("/api/timeline?speaker=Alice")
            .header("authorization", format!("Bearer {TEST_TOKEN}"))
            .body(Body::empty())
            .unwrap();
        let res = app.oneshot(tl_req).await.unwrap();
        assert_eq!(res.status(), StatusCode::OK);
        let bytes = res.into_body().collect().await.unwrap().to_bytes();
        let entries: Vec<TimelineEntry> = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0].speaker_label, "Alice");
        assert_eq!(entries[0].text, "Hola des d'Android");
        assert_eq!(entries[0].clip_id.as_deref(), Some("clip-abc"));
    }

    #[tokio::test]
    async fn clip_audio_endpoint_serves_retained_wav_and_404s_unknown() {
        let dir = tempfile::tempdir().unwrap();
        let app = router(test_state(dir.path().join("clips")));
        let wav = make_wav_bytes();

        let upload_req = Request::builder()
            .method("POST")
            .uri("/api/clips")
            .header("authorization", format!("Bearer {TEST_TOKEN}"))
            .header("x-clip-id", "clip-audio-1")
            .body(Body::from(wav.clone()))
            .unwrap();
        assert_eq!(
            app.clone().oneshot(upload_req).await.unwrap().status(),
            StatusCode::CREATED
        );

        let fetch_req = Request::builder()
            .method("GET")
            .uri("/api/clips/clip-audio-1/audio")
            .header("authorization", format!("Bearer {TEST_TOKEN}"))
            .body(Body::empty())
            .unwrap();
        let res = app.clone().oneshot(fetch_req).await.unwrap();
        assert_eq!(res.status(), StatusCode::OK);
        assert_eq!(res.headers().get(header::CONTENT_TYPE).unwrap(), "audio/wav");
        let body = res.into_body().collect().await.unwrap().to_bytes();
        assert_eq!(body.as_ref(), wav.as_slice());

        let missing_req = Request::builder()
            .method("GET")
            .uri("/api/clips/does-not-exist/audio")
            .header("authorization", format!("Bearer {TEST_TOKEN}"))
            .body(Body::empty())
            .unwrap();
        assert_eq!(
            app.oneshot(missing_req).await.unwrap().status(),
            StatusCode::NOT_FOUND
        );
    }

    #[tokio::test]
    async fn upload_clip_accepts_payloads_larger_than_default_2mib_limit() {
        let dir = tempfile::tempdir().unwrap();
        let app = router(test_state(dir.path().join("clips")));

        // 1,100,000 PCM16 samples ~= 2.2 MB, exceeding Axum's default 2 MiB body limit.
        let large_wav = make_wav_bytes_with_samples(1_100_000);
        assert!(large_wav.len() > 2 * 1024 * 1024);

        let upload_req = Request::builder()
            .method("POST")
            .uri("/api/clips")
            .header("authorization", format!("Bearer {TEST_TOKEN}"))
            .header("x-clip-id", "large-clip")
            .body(Body::from(large_wav))
            .unwrap();
        let res = app.oneshot(upload_req).await.unwrap();
        assert_eq!(res.status(), StatusCode::CREATED);
    }

    #[tokio::test]
    async fn timeline_endpoint_supports_newest_first_pagination() {
        let dir = tempfile::tempdir().unwrap();
        let state = test_state(dir.path().join("clips"));
        {
            let mut store = state.store.lock().unwrap();
            let mut registry = state.registry.lock().unwrap();
            let base = Utc::now() - chrono::Duration::minutes(5);
            for (idx, text) in ["Older", "Middle", "Newest"].into_iter().enumerate() {
                store
                    .record_segment(
                        &mut registry,
                        text,
                        vec![1.0, 0.0, 0.0],
                        None,
                        base + chrono::Duration::minutes(idx as i64),
                    )
                    .unwrap();
            }
        }
        let app = router(state);

        let page1_req = Request::builder()
            .uri("/api/timeline?limit=2&offset=0")
            .header("authorization", format!("Bearer {TEST_TOKEN}"))
            .body(Body::empty())
            .unwrap();
        let page1_res = app.clone().oneshot(page1_req).await.unwrap();
        assert_eq!(page1_res.status(), StatusCode::OK);
        let page1: Vec<TimelineEntry> =
            serde_json::from_slice(&page1_res.into_body().collect().await.unwrap().to_bytes())
                .unwrap();
        assert_eq!(
            page1.iter().map(|e| e.text.as_str()).collect::<Vec<_>>(),
            vec!["Newest", "Middle"]
        );

        let page2_req = Request::builder()
            .uri("/api/timeline?limit=2&offset=2")
            .header("authorization", format!("Bearer {TEST_TOKEN}"))
            .body(Body::empty())
            .unwrap();
        let page2_res = app.clone().oneshot(page2_req).await.unwrap();
        assert_eq!(page2_res.status(), StatusCode::OK);
        let page2: Vec<TimelineEntry> =
            serde_json::from_slice(&page2_res.into_body().collect().await.unwrap().to_bytes())
                .unwrap();
        assert_eq!(
            page2.iter().map(|e| e.text.as_str()).collect::<Vec<_>>(),
            vec!["Older"]
        );

        let zero_limit_req = Request::builder()
            .uri("/api/timeline?limit=0")
            .header("authorization", format!("Bearer {TEST_TOKEN}"))
            .body(Body::empty())
            .unwrap();
        assert_eq!(
            app.oneshot(zero_limit_req).await.unwrap().status(),
            StatusCode::BAD_REQUEST
        );
    }

    #[tokio::test]
    async fn upload_and_fetch_compressed_m4a_preserves_bytes_and_content_type() {
        let dir = tempfile::tempdir().unwrap();
        let clips_dir = dir.path().join("clips");
        let app = router(test_state(clips_dir.clone()));

        let fixture_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/tone_1s.m4a");
        let m4a_bytes = std::fs::read(&fixture_path).unwrap();

        let upload_req = Request::builder()
            .method("POST")
            .uri("/api/clips")
            .header("authorization", format!("Bearer {TEST_TOKEN}"))
            .header("x-clip-id", "clip-m4a-1")
            .header(header::CONTENT_TYPE, "audio/mp4")
            .body(Body::from(m4a_bytes.clone()))
            .unwrap();
        let res = app.clone().oneshot(upload_req).await.unwrap();
        assert_eq!(res.status(), StatusCode::CREATED);
        assert!(clips_dir.join("clip-m4a-1.m4a").exists());

        let fetch_req = Request::builder()
            .method("GET")
            .uri("/api/clips/clip-m4a-1/audio")
            .header("authorization", format!("Bearer {TEST_TOKEN}"))
            .body(Body::empty())
            .unwrap();
        let res = app.oneshot(fetch_req).await.unwrap();
        assert_eq!(res.status(), StatusCode::OK);
        assert_eq!(res.headers().get(header::CONTENT_TYPE).unwrap(), "audio/mp4");
        let body = res.into_body().collect().await.unwrap().to_bytes();
        assert_eq!(body.as_ref(), m4a_bytes.as_slice());
    }

    #[tokio::test]
    async fn conversations_endpoint_groups_clips_for_local_day_and_timeline_orders_by_captured_at() {
        let dir = tempfile::tempdir().unwrap();
        let app = router(test_state(dir.path().join("clips")));

        // Upload two clips 30s apart (same conversation) and a third 3 minutes later (new conversation),
        // uploaded out of order to verify ordering by x-captured-at-ms rather than ingestion time.
        let t1 = DateTime::parse_from_rfc3339("2026-06-01T10:00:00Z")
            .unwrap()
            .timestamp_millis();
        let t2 = DateTime::parse_from_rfc3339("2026-06-01T10:00:40Z")
            .unwrap()
            .timestamp_millis();
        let t3 = DateTime::parse_from_rfc3339("2026-06-01T10:05:00Z")
            .unwrap()
            .timestamp_millis();

        for (id, ts_ms) in [("c-2", t2), ("c-3", t3), ("c-1", t1)] {
            let req = Request::builder()
                .method("POST")
                .uri("/api/clips")
                .header("authorization", format!("Bearer {TEST_TOKEN}"))
                .header("x-clip-id", id)
                .header("x-captured-at-ms", ts_ms.to_string())
                .header("x-duration-ms", "10000")
                .header("x-mean-rms", "0.18")
                .header("x-tz-offset-minutes", "120")
                .body(Body::from(make_wav_bytes()))
                .unwrap();
            assert_eq!(
                app.clone().oneshot(req).await.unwrap().status(),
                StatusCode::CREATED
            );
        }

        // Timeline must order newest-first by captured_at: c-3, c-2, c-1.
        let tl_req = Request::builder()
            .uri("/api/timeline")
            .header("authorization", format!("Bearer {TEST_TOKEN}"))
            .body(Body::empty())
            .unwrap();
        let tl_res = app.clone().oneshot(tl_req).await.unwrap();
        assert_eq!(tl_res.status(), StatusCode::OK);
        let entries: Vec<TimelineEntry> =
            serde_json::from_slice(&tl_res.into_body().collect().await.unwrap().to_bytes())
                .unwrap();
        let clip_ids: Vec<_> = entries.iter().filter_map(|e| e.clip_id.as_deref()).collect();
        assert_eq!(clip_ids, vec!["c-3", "c-2", "c-1"]);
        assert!(entries[0].captured_at.is_some());

        // Conversations endpoint returns 2 conversations for 2026-06-01 (UTC+2).
        let conv_req = Request::builder()
            .uri("/api/conversations?date=2026-06-01&tz_offset_minutes=120")
            .header("authorization", format!("Bearer {TEST_TOKEN}"))
            .body(Body::empty())
            .unwrap();
        let conv_res = app.clone().oneshot(conv_req).await.unwrap();
        assert_eq!(conv_res.status(), StatusCode::OK);
        let convs: Vec<Conversation> =
            serde_json::from_slice(&conv_res.into_body().collect().await.unwrap().to_bytes())
                .unwrap();
        assert_eq!(convs.len(), 2);
        assert_eq!(convs[0].segments.len(), 2);
        assert_eq!(convs[1].segments.len(), 1);

        // Invalid date returns 400.
        let bad_req = Request::builder()
            .uri("/api/conversations?date=not-a-date")
            .header("authorization", format!("Bearer {TEST_TOKEN}"))
            .body(Body::empty())
            .unwrap();
        assert_eq!(
            app.oneshot(bad_req).await.unwrap().status(),
            StatusCode::BAD_REQUEST
        );
    }

    #[tokio::test]
    async fn diarized_upload_persists_distinct_clusters_offsets_and_chronological_order() {
        use crate::pipeline::{Diarizer, SpeakerTurn};

        struct TwoTurnDiarizer;
        impl Diarizer for TwoTurnDiarizer {
            fn diarize(&self, _pcm_16khz: &[f32]) -> Result<Vec<SpeakerTurn>, PipelineError> {
                Ok(vec![
                    SpeakerTurn {
                        start_secs: 0.0,
                        end_secs: 1.0,
                        local_label: "SPEAKER_00".into(),
                    },
                    SpeakerTurn {
                        start_secs: 1.0,
                        end_secs: 2.0,
                        local_label: "SPEAKER_01".into(),
                    },
                ])
            }
        }

        struct HalfClipEmbedder;
        impl SpeakerEmbedder for HalfClipEmbedder {
            fn extract_embedding(&self, pcm_16khz: &[f32]) -> Result<Embedding, PipelineError> {
                let mean = pcm_16khz.iter().copied().sum::<f32>() / pcm_16khz.len().max(1) as f32;
                if mean >= 0.0 {
                    Ok(vec![1.0, 0.0, 0.0])
                } else {
                    Ok(vec![0.0, 1.0, 0.0])
                }
            }
        }

        let dir = tempfile::tempdir().unwrap();
        let state = test_state_with_engine(
            dir.path().join("clips"),
            Arc::new(
                InProcessEngine::new(WholeClipVad::default(), TestTranscriber, HalfClipEmbedder)
                    .with_diarizer(Arc::new(TwoTurnDiarizer)),
            ),
        );
        let app = router(state);

        // 2s WAV: first 1s positive, second 1s negative so HalfClipEmbedder produces orthogonal vectors.
        let mut buf = std::io::Cursor::new(Vec::new());
        let spec = hound::WavSpec {
            channels: 1,
            sample_rate: TARGET_SAMPLE_RATE,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        };
        {
            let mut writer = hound::WavWriter::new(&mut buf, spec).unwrap();
            for _ in 0..TARGET_SAMPLE_RATE {
                writer.write_sample(6000_i16).unwrap();
            }
            for _ in 0..TARGET_SAMPLE_RATE {
                writer.write_sample(-6000_i16).unwrap();
            }
            writer.finalize().unwrap();
        }

        let upload_req = Request::builder()
            .method("POST")
            .uri("/api/clips")
            .header("authorization", format!("Bearer {TEST_TOKEN}"))
            .header("x-clip-id", "diarized-clip-1")
            .body(Body::from(buf.into_inner()))
            .unwrap();
        let res = app.clone().oneshot(upload_req).await.unwrap();
        assert_eq!(res.status(), StatusCode::CREATED);

        let tl_req = Request::builder()
            .uri("/api/timeline")
            .header("authorization", format!("Bearer {TEST_TOKEN}"))
            .body(Body::empty())
            .unwrap();
        let tl_res = app.oneshot(tl_req).await.unwrap();
        assert_eq!(tl_res.status(), StatusCode::OK);
        let entries: Vec<TimelineEntry> =
            serde_json::from_slice(&tl_res.into_body().collect().await.unwrap().to_bytes())
                .unwrap();
        assert_eq!(entries.len(), 2);
        assert_ne!(entries[0].cluster_id, entries[1].cluster_id);
        assert_eq!(entries[0].start_secs, Some(0.0));
        assert_eq!(entries[0].end_secs, Some(1.0));
        assert_eq!(entries[1].start_secs, Some(1.0));
        assert_eq!(entries[1].end_secs, Some(2.0));
    }

    #[tokio::test]
    async fn pluggable_in_memory_audio_store_handles_upload_fetch_and_retention_delete() {
        use std::collections::HashMap;
        use crate::storage::StoredAudio;

        #[derive(Default)]
        struct InMemoryAudioStore {
            objects: Mutex<HashMap<String, StoredAudio>>,
        }

        impl AudioStore for InMemoryAudioStore {
            fn put(
                &self,
                clip_id: &str,
                bytes: &[u8],
                content_type: &str,
            ) -> Result<String, StorageError> {
                let key = format!("mem://{clip_id}");
                self.objects.lock().unwrap().insert(
                    key.clone(),
                    StoredAudio {
                        bytes: bytes.to_vec(),
                        content_type: content_type.to_string(),
                    },
                );
                Ok(key)
            }

            fn get(
                &self,
                clip_id: &str,
                stored_key: Option<&str>,
            ) -> Result<StoredAudio, StorageError> {
                let key = stored_key
                    .map(ToString::to_string)
                    .unwrap_or_else(|| format!("mem://{clip_id}"));
                self.objects
                    .lock()
                    .unwrap()
                    .get(&key)
                    .cloned()
                    .ok_or_else(|| StorageError::NotFound(clip_id.to_string()))
            }

            fn delete(
                &self,
                clip_id: &str,
                stored_key: Option<&str>,
            ) -> Result<(), StorageError> {
                let key = stored_key
                    .map(ToString::to_string)
                    .unwrap_or_else(|| format!("mem://{clip_id}"));
                self.objects.lock().unwrap().remove(&key);
                Ok(())
            }
        }

        let dir = tempfile::tempdir().unwrap();
        let clips_dir = dir.path().join("clips");
        let mem_store = Arc::new(InMemoryAudioStore::default());
        let db = SqliteStore::open_in_memory().unwrap();
        let registry = db.load_registry().unwrap();
        let state = Arc::new(AppState {
            store: Mutex::new(db),
            registry: Mutex::new(registry),
            engine: Arc::new(InProcessEngine::new(
                WholeClipVad::default(),
                TestTranscriber,
                TestEmbedder,
            )),
            extraction_semaphore: Arc::new(Semaphore::new(1)),
            audio_store: mem_store.clone(),
            api_token: TEST_TOKEN.to_string(),
            conversation_gap_secs: DEFAULT_CONVERSATION_GAP_SECS,
            allowed_languages: DEFAULT_ALLOWED_LANGUAGES
                .iter()
                .map(|s| (*s).to_string())
                .collect(),
            last_language: Mutex::new(None),
        });
        let app = router(state.clone());

        let wav = make_wav_bytes();
        let upload_req = Request::builder()
            .method("POST")
            .uri("/api/clips")
            .header("authorization", format!("Bearer {TEST_TOKEN}"))
            .header("x-clip-id", "mem-clip-1")
            .body(Body::from(wav.clone()))
            .unwrap();
        assert_eq!(
            app.clone().oneshot(upload_req).await.unwrap().status(),
            StatusCode::CREATED
        );
        // Stored in memory backend, NOT persisted on local disk.
        assert!(!clips_dir.join("mem-clip-1.wav").exists());
        assert_eq!(mem_store.objects.lock().unwrap().len(), 1);

        let fetch_req = Request::builder()
            .uri("/api/clips/mem-clip-1/audio")
            .header("authorization", format!("Bearer {TEST_TOKEN}"))
            .body(Body::empty())
            .unwrap();
        let res = app.oneshot(fetch_req).await.unwrap();
        assert_eq!(res.status(), StatusCode::OK);
        assert_eq!(res.headers().get(header::CONTENT_TYPE).unwrap(), "audio/wav");
        assert_eq!(
            res.into_body().collect().await.unwrap().to_bytes().as_ref(),
            wav.as_slice()
        );

        // Retention cleanup deletes through AudioStore.
        let deleted = state
            .store
            .lock()
            .unwrap()
            .run_retention_cleanup_with_store(
                Utc::now() + chrono::Duration::days(31),
                mem_store.as_ref(),
            )
            .unwrap();
        assert_eq!(deleted, 1);
        assert!(mem_store.objects.lock().unwrap().is_empty());
    }

    #[tokio::test]
    async fn fake_engine_ingestion_stores_segments_and_metadata() {
        let dir = tempfile::tempdir().unwrap();
        let fake = Arc::new(FakeEngine::new(EngineOutput {
            schema_version: ENGINE_SCHEMA_VERSION,
            audio: AudioInfo {
                duration_secs: 1.5,
                rms: 0.2,
                peak: 0.6,
            },
            is_speech: true,
            turns: vec![Turn {
                start_secs: 0.0,
                end_secs: 1.5,
                speaker_local: "SPEAKER_00".to_string(),
                text: "Synthetic turn stored via engine boundary.".to_string(),
                language: Some("ca".to_string()),
                language_probability: Some(0.875),
                embedding: vec![1.0, 0.0, 0.0],
            }],
        }));
        let app = router(test_state_with_engine(dir.path().join("clips"), fake));

        let req = Request::builder()
            .method("POST")
            .uri("/api/clips")
            .header("authorization", format!("Bearer {TEST_TOKEN}"))
            .header("x-clip-id", "fake-clip-1")
            .body(Body::from(make_wav_bytes()))
            .unwrap();
        let res = app.clone().oneshot(req).await.unwrap();
        assert_eq!(res.status(), StatusCode::CREATED);
        let created: Vec<TimelineEntry> =
            serde_json::from_slice(&res.into_body().collect().await.unwrap().to_bytes()).unwrap();
        assert_eq!(created.len(), 1);
        assert_eq!(created[0].text, "Synthetic turn stored via engine boundary.");
        assert_eq!(created[0].language.as_deref(), Some("ca"));
        assert_eq!(created[0].start_secs, Some(0.0));
        assert_eq!(created[0].end_secs, Some(1.5));
        assert_eq!(created[0].clip_id.as_deref(), Some("fake-clip-1"));

        let tl_req = Request::builder()
            .uri("/api/timeline")
            .header("authorization", format!("Bearer {TEST_TOKEN}"))
            .body(Body::empty())
            .unwrap();
        let tl_res = app.oneshot(tl_req).await.unwrap();
        assert_eq!(tl_res.status(), StatusCode::OK);
        let entries: Vec<TimelineEntry> =
            serde_json::from_slice(&tl_res.into_body().collect().await.unwrap().to_bytes())
                .unwrap();
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0].text, "Synthetic turn stored via engine boundary.");
        assert_eq!(entries[0].language.as_deref(), Some("ca"));
    }

    #[tokio::test]
    async fn fake_engine_non_speech_stores_nothing_and_returns_empty_created() {
        let dir = tempfile::tempdir().unwrap();
        let clips_dir = dir.path().join("clips");
        let fake = Arc::new(FakeEngine::new(EngineOutput {
            schema_version: ENGINE_SCHEMA_VERSION,
            audio: AudioInfo {
                duration_secs: 0.5,
                rms: 0.0001,
                peak: 0.001,
            },
            is_speech: false,
            turns: vec![],
        }));
        let state = test_state_with_engine(clips_dir.clone(), fake);
        let app = router(state.clone());

        let req = Request::builder()
            .method("POST")
            .uri("/api/clips")
            .header("authorization", format!("Bearer {TEST_TOKEN}"))
            .header("x-clip-id", "fake-silent-1")
            .body(Body::from(make_wav_bytes()))
            .unwrap();
        let res = app.clone().oneshot(req).await.unwrap();
        assert_eq!(res.status(), StatusCode::CREATED);
        let created: Vec<TimelineEntry> =
            serde_json::from_slice(&res.into_body().collect().await.unwrap().to_bytes()).unwrap();
        assert!(created.is_empty());
        assert!(!clips_dir.join("fake-silent-1.wav").exists());
        assert!(state.store.lock().unwrap().list_clips().unwrap().is_empty());
        assert!(
            state
                .store
                .lock()
                .unwrap()
                .list_timeline(None)
                .unwrap()
                .is_empty()
        );
    }

    #[tokio::test]
    async fn fake_engine_two_turns_with_different_embeddings_create_two_clusters() {
        let dir = tempfile::tempdir().unwrap();
        let fake = Arc::new(FakeEngine::new(EngineOutput {
            schema_version: ENGINE_SCHEMA_VERSION,
            audio: AudioInfo {
                duration_secs: 2.0,
                rms: 0.2,
                peak: 0.5,
            },
            is_speech: true,
            turns: vec![
                Turn {
                    start_secs: 0.0,
                    end_secs: 1.0,
                    speaker_local: "SPEAKER_00".to_string(),
                    text: "First speaker synthetic turn.".to_string(),
                    language: Some("en".to_string()),
                    language_probability: Some(0.875),
                    embedding: vec![1.0, 0.0, 0.0],
                },
                Turn {
                    start_secs: 1.0,
                    end_secs: 2.0,
                    speaker_local: "SPEAKER_01".to_string(),
                    text: "Second speaker synthetic turn.".to_string(),
                    language: Some("en".to_string()),
                    language_probability: Some(0.875),
                    embedding: vec![0.0, 1.0, 0.0],
                },
            ],
        }));
        let app = router(test_state_with_engine(dir.path().join("clips"), fake));

        let req = Request::builder()
            .method("POST")
            .uri("/api/clips")
            .header("authorization", format!("Bearer {TEST_TOKEN}"))
            .header("x-clip-id", "fake-two-turns")
            .body(Body::from(make_wav_bytes()))
            .unwrap();
        let res = app.clone().oneshot(req).await.unwrap();
        assert_eq!(res.status(), StatusCode::CREATED);
        let created: Vec<TimelineEntry> =
            serde_json::from_slice(&res.into_body().collect().await.unwrap().to_bytes()).unwrap();
        assert_eq!(created.len(), 2);
        assert_ne!(created[0].cluster_id, created[1].cluster_id);
        assert_eq!(created[0].text, "First speaker synthetic turn.");
        assert_eq!(created[1].text, "Second speaker synthetic turn.");
    }

    #[tokio::test]
    async fn server_passes_recent_language_as_language_hint_to_engine() {
        let dir = tempfile::tempdir().unwrap();
        let fake = Arc::new(FakeEngine::new(EngineOutput {
            schema_version: ENGINE_SCHEMA_VERSION,
            audio: AudioInfo {
                duration_secs: 4.0,
                rms: 0.2,
                peak: 0.5,
            },
            is_speech: true,
            turns: vec![Turn {
                start_secs: 0.0,
                end_secs: 4.0,
                speaker_local: "SPEAKER_00".to_string(),
                text: "Synthetic Spanish sentence.".to_string(),
                language: Some("es".to_string()),
                language_probability: Some(0.875),
                embedding: vec![1.0, 0.0, 0.0],
            }],
        }));
        let app = router(test_state_with_engine(
            dir.path().join("clips"),
            fake.clone(),
        ));

        let t1 = DateTime::parse_from_rfc3339("2026-06-01T10:00:00Z")
            .unwrap()
            .timestamp_millis();
        let t2 = DateTime::parse_from_rfc3339("2026-06-01T10:00:30Z")
            .unwrap()
            .timestamp_millis();

        let req1 = Request::builder()
            .method("POST")
            .uri("/api/clips")
            .header("authorization", format!("Bearer {TEST_TOKEN}"))
            .header("x-clip-id", "lang-clip-1")
            .header("x-captured-at-ms", t1.to_string())
            .body(Body::from(make_wav_bytes()))
            .unwrap();
        assert_eq!(
            app.clone().oneshot(req1).await.unwrap().status(),
            StatusCode::CREATED
        );
        assert_eq!(fake.last_options().unwrap().language_hint, None);

        let req2 = Request::builder()
            .method("POST")
            .uri("/api/clips")
            .header("authorization", format!("Bearer {TEST_TOKEN}"))
            .header("x-clip-id", "lang-clip-2")
            .header("x-captured-at-ms", t2.to_string())
            .body(Body::from(make_wav_bytes()))
            .unwrap();
        assert_eq!(
            app.oneshot(req2).await.unwrap().status(),
            StatusCode::CREATED
        );
        assert_eq!(
            fake.last_options().unwrap().language_hint.as_deref(),
            Some("es")
        );
    }

    #[tokio::test]
    async fn fake_engine_embedding_dimension_mismatch_returns_500_and_stores_nothing() {
        let dir = tempfile::tempdir().unwrap();
        let clips_dir = dir.path().join("clips");
        let fake = Arc::new(FakeEngine::new(EngineOutput {
            schema_version: ENGINE_SCHEMA_VERSION,
            audio: AudioInfo {
                duration_secs: 1.0,
                rms: 0.2,
                peak: 0.5,
            },
            is_speech: true,
            turns: vec![Turn {
                start_secs: 0.0,
                end_secs: 1.0,
                speaker_local: "SPEAKER_00".to_string(),
                text: "Mismatched dimension synthetic turn.".to_string(),
                language: Some("en".to_string()),
                language_probability: Some(0.9),
                embedding: vec![0.2, 0.2, 0.2, 0.2, 0.2],
            }],
        }));
        let state = test_state_with_engine(clips_dir.clone(), fake);
        {
            let mut store = state.store.lock().unwrap();
            let mut registry = state.registry.lock().unwrap();
            store
                .record_segment(
                    &mut registry,
                    "Existing stored turn.",
                    vec![1.0, 0.0, 0.0],
                    None,
                    Utc::now(),
                )
                .unwrap();
        }
        let app = router(state.clone());

        let req = Request::builder()
            .method("POST")
            .uri("/api/clips")
            .header("authorization", format!("Bearer {TEST_TOKEN}"))
            .header("x-clip-id", "dim-mismatch-clip")
            .body(Body::from(make_wav_bytes()))
            .unwrap();
        let res = app.oneshot(req).await.unwrap();
        assert_eq!(res.status(), StatusCode::INTERNAL_SERVER_ERROR);

        let body_bytes = res.into_body().collect().await.unwrap().to_bytes();
        let body_json: serde_json::Value = serde_json::from_slice(&body_bytes).unwrap();
        let err_msg = body_json["error"].as_str().unwrap();
        assert!(
            err_msg.contains("embedding dimension 5 does not match stored dimension 3"),
            "unexpected error message: {err_msg}"
        );

        assert!(!clips_dir.join("dim-mismatch-clip.wav").exists());
        assert!(state.store.lock().unwrap().list_clips().unwrap().is_empty());
        assert_eq!(
            state.store.lock().unwrap().list_timeline(None).unwrap().len(),
            1
        );
        assert_eq!(state.registry.lock().unwrap().clusters().len(), 1);
    }
}
