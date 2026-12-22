//! HTTP API handlers and router for `murmur-server`.

use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use axum::body::Bytes;
use axum::extract::{Path, Query, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use chrono::{DateTime, Utc};
use murmur_core::retention::{DEFAULT_RETENTION_DAYS, RetentionPolicy};
use murmur_core::speaker::{SpeakerError, SpeakerRegistry};
use serde::{Deserialize, Serialize};

use crate::db::{DbError, SqliteStore, TimelineEntry};
use crate::pipeline::{PipelineError, PipelineProcessor, SpeakerEmbedder, Transcriber, VoiceActivityDetector};

/// Shared authoritative application state.
pub struct AppState<V, T, E> {
    pub store: Mutex<SqliteStore>,
    pub registry: Mutex<SpeakerRegistry>,
    pub processor: PipelineProcessor<V, T, E>,
    pub clips_dir: PathBuf,
}

#[derive(Serialize)]
struct HealthResponse {
    status: &'static str,
    default_retention_days: i64,
}

#[derive(Deserialize)]
pub struct TimelineQuery {
    pub speaker: Option<String>,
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
    NotFound(String),
    Internal(String),
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        let (status, msg) = match self {
            ApiError::BadRequest(m) => (StatusCode::BAD_REQUEST, m),
            ApiError::NotFound(m) => (StatusCode::NOT_FOUND, m),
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

pub fn router<V, T, E>(state: Arc<AppState<V, T, E>>) -> Router
where
    V: VoiceActivityDetector + 'static,
    T: Transcriber + 'static,
    E: SpeakerEmbedder + 'static,
{
    Router::new()
        .route("/health", get(health))
        .route("/api/clips", post(upload_clip::<V, T, E>))
        .route("/api/timeline", get(get_timeline::<V, T, E>))
        .route("/api/speakers/{cluster_id}/label", post(label_speaker::<V, T, E>))
        .route(
            "/api/settings/retention",
            get(get_retention::<V, T, E>).put(update_retention::<V, T, E>),
        )
        .with_state(state)
}

async fn health() -> Json<HealthResponse> {
    Json(HealthResponse {
        status: "ok",
        default_retention_days: DEFAULT_RETENTION_DAYS,
    })
}

async fn upload_clip<V, T, E>(
    State(state): State<Arc<AppState<V, T, E>>>,
    headers: HeaderMap,
    body: Bytes,
) -> Result<(StatusCode, Json<Vec<TimelineEntry>>), ApiError>
where
    V: VoiceActivityDetector,
    T: Transcriber,
    E: SpeakerEmbedder,
{
    if body.is_empty() {
        return Err(ApiError::BadRequest("empty audio payload".to_string()));
    }

    let now = Utc::now();
    let clip_id = headers
        .get("x-clip-id")
        .and_then(|v| v.to_str().ok())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToString::to_string)
        .unwrap_or_else(|| format!("clip-{}", now.timestamp_nanos_opt().unwrap_or(0)));

    let recorded_at = headers
        .get("x-recorded-at")
        .and_then(|v| v.to_str().ok())
        .and_then(|raw| DateTime::parse_from_rfc3339(raw).ok())
        .map(|dt| dt.with_timezone(&Utc))
        .unwrap_or(now);

    std::fs::create_dir_all(&state.clips_dir)
        .map_err(|e| ApiError::Internal(e.to_string()))?;
    let safe_id: String = clip_id
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() || c == '-' || c == '_' { c } else { '_' })
        .collect();
    let wav_path = state.clips_dir.join(format!("{safe_id}.wav"));
    std::fs::write(&wav_path, &body).map_err(|e| ApiError::Internal(e.to_string()))?;

    let mut store = state
        .store
        .lock()
        .map_err(|_| ApiError::Internal("store lock poisoned".to_string()))?;
    let mut registry = state
        .registry
        .lock()
        .map_err(|_| ApiError::Internal("registry lock poisoned".to_string()))?;

    let segments = state
        .processor
        .process_wav_clip(&mut store, &mut registry, &safe_id, &wav_path, recorded_at)?;

    let entries = segments
        .into_iter()
        .map(|seg| {
            let (label, _) = registry
                .segment_attribution(seg.id)
                .unwrap_or((&seg.cluster_id, None));
            TimelineEntry {
                id: seg.id,
                cluster_id: seg.cluster_id.clone(),
                speaker_label: label.to_string(),
                suggested_name: seg.suggested_name,
                text: seg.text,
                recorded_at: recorded_at.to_rfc3339(),
            }
        })
        .collect();

    Ok((StatusCode::CREATED, Json(entries)))
}

async fn get_timeline<V, T, E>(
    State(state): State<Arc<AppState<V, T, E>>>,
    Query(query): Query<TimelineQuery>,
) -> Result<Json<Vec<TimelineEntry>>, ApiError> {
    let store = state
        .store
        .lock()
        .map_err(|_| ApiError::Internal("store lock poisoned".to_string()))?;
    let entries = store.list_timeline(query.speaker.as_deref())?;
    Ok(Json(entries))
}

async fn label_speaker<V, T, E>(
    State(state): State<Arc<AppState<V, T, E>>>,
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

async fn get_retention<V, T, E>(
    State(state): State<Arc<AppState<V, T, E>>>,
) -> Result<Json<RetentionPolicy>, ApiError> {
    let store = state
        .store
        .lock()
        .map_err(|_| ApiError::Internal("store lock poisoned".to_string()))?;
    Ok(Json(store.retention_policy()?))
}

async fn update_retention<V, T, E>(
    State(state): State<Arc<AppState<V, T, E>>>,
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

    use axum::body::Body;
    use axum::http::Request;
    use http_body_util::BodyExt;
    use murmur_core::speaker::Embedding;
    use tower::ServiceExt;

    use super::*;
    use crate::pipeline::{EnergyVad, TARGET_SAMPLE_RATE};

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

    fn make_wav_bytes() -> Vec<u8> {
        let mut buf = std::io::Cursor::new(Vec::new());
        let spec = hound::WavSpec {
            channels: 1,
            sample_rate: TARGET_SAMPLE_RATE,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        };
        {
            let mut writer = hound::WavWriter::new(&mut buf, spec).unwrap();
            for i in 0..8_000 {
                let t = i as f32 / TARGET_SAMPLE_RATE as f32;
                let s = (0.25 * (2.0 * PI * 330.0 * t).sin() * i16::MAX as f32) as i16;
                writer.write_sample(s).unwrap();
            }
            writer.finalize().unwrap();
        }
        buf.into_inner()
    }

    #[tokio::test]
    async fn upload_label_and_query_timeline_end_to_end() {
        let dir = tempfile::tempdir().unwrap();
        let store = SqliteStore::open_in_memory().unwrap();
        let registry = store.load_registry().unwrap();
        let state = Arc::new(AppState {
            store: Mutex::new(store),
            registry: Mutex::new(registry),
            processor: PipelineProcessor::new(EnergyVad::default(), TestTranscriber, TestEmbedder),
            clips_dir: dir.path().join("clips"),
        });
        let app = router(state);

        // 1. Upload a clip -> Unknown #1
        let upload_req = Request::builder()
            .method("POST")
            .uri("/api/clips")
            .header("x-clip-id", "clip-abc")
            .body(Body::from(make_wav_bytes()))
            .unwrap();
        let res = app.clone().oneshot(upload_req).await.unwrap();
        assert_eq!(res.status(), StatusCode::CREATED);

        // 2. Label Unknown #1 -> Daniela
        let label_req = Request::builder()
            .method("POST")
            .uri("/api/speakers/Unknown%20%231/label")
            .header("content-type", "application/json")
            .body(Body::from(r#"{"name":"Daniela"}"#))
            .unwrap();
        let res = app.clone().oneshot(label_req).await.unwrap();
        assert_eq!(res.status(), StatusCode::NO_CONTENT);

        // 3. Query timeline filtered by Daniela
        let tl_req = Request::builder()
            .method("GET")
            .uri("/api/timeline?speaker=Daniela")
            .body(Body::empty())
            .unwrap();
        let res = app.oneshot(tl_req).await.unwrap();
        assert_eq!(res.status(), StatusCode::OK);
        let bytes = res.into_body().collect().await.unwrap().to_bytes();
        let entries: Vec<TimelineEntry> = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0].speaker_label, "Daniela");
        assert_eq!(entries[0].text, "Hola des d'Android");
    }
}
