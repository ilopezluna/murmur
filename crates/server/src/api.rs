//! HTTP API handlers and router for `murmur-server`.

use std::sync::{Arc, Mutex};

use axum::body::Bytes;
use axum::extract::{DefaultBodyLimit, Path, Query, Request, State};
use axum::http::{HeaderMap, HeaderValue, StatusCode, header};
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Response};
use axum::routing::{delete, get, post};
use axum::{Json, Router};
use chrono::{DateTime, NaiveDate, Utc};
use murmur_core::clip::{
    AudioFormat, Clip, MAX_CLIP_DURATION_MS, local_day_bounds, parse_http_range, validate_clip_id,
};
use serde::{Deserialize, Serialize};

use crate::db::{DbError, NewClip, SqliteStore};
use crate::storage::{AudioStore, StorageError};

/// Maximum payload accepted by `POST /api/clips` (64 MiB).
pub const MAX_CLIP_UPLOAD_BYTES: usize = 64 * 1024 * 1024;

/// Shared authoritative application state.
pub struct AppState {
    pub store: Mutex<SqliteStore>,
    pub audio_store: Arc<dyn AudioStore>,
    pub api_token: String,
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
        ApiError::Internal(err.to_string())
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
    let storage_key = tokio::task::spawn_blocking(move || audio_store.put(&cid, &payload, &ct_for_put))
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
                let _ = tokio::task::spawn_blocking(move || audio_store.delete(&cid, Some(&key))).await;
            }
            return Err(err);
        }
    };

    eprintln!(
        "[api] POST /api/clips clip_id={} bytes={} content_type={}",
        clip.id, clip.size_bytes, clip.content_type
    );

    Ok((StatusCode::CREATED, Json(clip)))
}

async fn list_clips(
    State(state): State<Arc<AppState>>,
    Query(query): Query<ClipsQuery>,
) -> Result<Json<Vec<Clip>>, ApiError> {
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
    let clips = store.list_clips_in_range(start_utc, end_utc)?;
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

    let store = state
        .store
        .lock()
        .map_err(|_| ApiError::Internal("store lock poisoned".to_string()))?;
    store.delete_clip(&clip_id)?;

    eprintln!("[api] DELETE /api/clips/{clip_id}");
    Ok(StatusCode::NO_CONTENT)
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use axum::body::Body;
    use axum::http::Request;
    use http_body_util::BodyExt;
    use tower::ServiceExt;

    use super::*;
    use crate::storage::LocalDiskStore;

    const TEST_TOKEN: &str = "test-secret-token";

    fn fake_opus_bytes() -> Vec<u8> {
        let mut bytes = b"OggS".to_vec();
        bytes.extend_from_slice(&[1u8; 96]);
        bytes
    }

    fn test_state(clips_dir: PathBuf) -> Arc<AppState> {
        Arc::new(AppState {
            store: Mutex::new(SqliteStore::open_in_memory().unwrap()),
            audio_store: Arc::new(LocalDiskStore::new(clips_dir)),
            api_token: TEST_TOKEN.to_string(),
        })
    }

    #[tokio::test]
    async fn unauthenticated_requests_are_rejected_while_health_is_public() {
        let dir = tempfile::tempdir().unwrap();
        let app = router(test_state(dir.path().join("clips")));

        let res = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/api/clips?date=2026-12-26")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(res.status(), StatusCode::UNAUTHORIZED);

        let health = app
            .oneshot(Request::builder().uri("/health").body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(health.status(), StatusCode::OK);
    }

    #[tokio::test]
    async fn upload_list_stream_range_and_delete_clip_end_to_end() {
        let dir = tempfile::tempdir().unwrap();
        let clips_dir = dir.path().join("clips");
        let app = router(test_state(clips_dir.clone()));

        let payload = fake_opus_bytes();
        // 2026-12-26T10:00:00Z = 1798279200000 ms
        let captured_ms = 1_798_279_200_000_i64;

        let upload = Request::builder()
            .method("POST")
            .uri("/api/clips")
            .header("authorization", format!("Bearer {TEST_TOKEN}"))
            .header("content-type", "audio/ogg")
            .header("x-clip-id", "clip-001")
            .header("x-captured-at-ms", captured_ms.to_string())
            .header("x-duration-ms", "4200")
            .header("x-mean-rms", "0.082")
            .header("x-tz-offset-minutes", "60")
            .body(Body::from(payload.clone()))
            .unwrap();
        let res = app.clone().oneshot(upload).await.unwrap();
        assert_eq!(res.status(), StatusCode::CREATED);
        let body = res.into_body().collect().await.unwrap().to_bytes();
        let created: Clip = serde_json::from_slice(&body).unwrap();
        assert_eq!(created.id, "clip-001");
        assert_eq!(created.content_type, "audio/ogg");
        assert_eq!(created.size_bytes, payload.len() as u64);
        assert_eq!(created.duration_ms, Some(4200));

        // Duplicate upload returns 409 Conflict without overwriting.
        let dup = Request::builder()
            .method("POST")
            .uri("/api/clips")
            .header("authorization", format!("Bearer {TEST_TOKEN}"))
            .header("x-clip-id", "clip-001")
            .body(Body::from(payload.clone()))
            .unwrap();
        assert_eq!(
            app.clone().oneshot(dup).await.unwrap().status(),
            StatusCode::CONFLICT
        );

        // List clips for the day returns the uploaded clip.
        let list = Request::builder()
            .uri("/api/clips?date=2026-12-26&tz_offset_minutes=60")
            .header("authorization", format!("Bearer {TEST_TOKEN}"))
            .body(Body::empty())
            .unwrap();
        let list_res = app.clone().oneshot(list).await.unwrap();
        assert_eq!(list_res.status(), StatusCode::OK);
        let list_bytes = list_res.into_body().collect().await.unwrap().to_bytes();
        let clips: Vec<Clip> = serde_json::from_slice(&list_bytes).unwrap();
        assert_eq!(clips.len(), 1);
        assert_eq!(clips[0].id, "clip-001");

        // Full audio download includes Accept-Ranges: bytes.
        let full_req = Request::builder()
            .uri("/api/clips/clip-001/audio")
            .header("authorization", format!("Bearer {TEST_TOKEN}"))
            .body(Body::empty())
            .unwrap();
        let full_res = app.clone().oneshot(full_req).await.unwrap();
        assert_eq!(full_res.status(), StatusCode::OK);
        assert_eq!(full_res.headers().get(header::ACCEPT_RANGES).unwrap(), "bytes");
        let full_bytes = full_res.into_body().collect().await.unwrap().to_bytes();
        assert_eq!(full_bytes.as_ref(), payload.as_slice());

        // HTTP Range request returns 206 Partial Content.
        let range_req = Request::builder()
            .uri("/api/clips/clip-001/audio")
            .header("authorization", format!("Bearer {TEST_TOKEN}"))
            .header(header::RANGE, "bytes=0-3")
            .body(Body::empty())
            .unwrap();
        let range_res = app.clone().oneshot(range_req).await.unwrap();
        assert_eq!(range_res.status(), StatusCode::PARTIAL_CONTENT);
        assert_eq!(
            range_res.headers().get(header::CONTENT_RANGE).unwrap(),
            &format!("bytes 0-3/{}", payload.len())
        );
        let range_bytes = range_res.into_body().collect().await.unwrap().to_bytes();
        assert_eq!(range_bytes.as_ref(), b"OggS");

        // Unsatisfiable range returns 416.
        let bad_range = Request::builder()
            .uri("/api/clips/clip-001/audio")
            .header("authorization", format!("Bearer {TEST_TOKEN}"))
            .header(header::RANGE, "bytes=9999-10000")
            .body(Body::empty())
            .unwrap();
        let bad_res = app.clone().oneshot(bad_range).await.unwrap();
        assert_eq!(bad_res.status(), StatusCode::RANGE_NOT_SATISFIABLE);

        // Manual delete removes DB row and stored file.
        let del_req = Request::builder()
            .method("DELETE")
            .uri("/api/clips/clip-001")
            .header("authorization", format!("Bearer {TEST_TOKEN}"))
            .body(Body::empty())
            .unwrap();
        assert_eq!(
            app.clone().oneshot(del_req).await.unwrap().status(),
            StatusCode::NO_CONTENT
        );
        assert!(!clips_dir.join("clip-001.opus").exists());

        let after_del = Request::builder()
            .uri("/api/clips/clip-001/audio")
            .header("authorization", format!("Bearer {TEST_TOKEN}"))
            .body(Body::empty())
            .unwrap();
        assert_eq!(
            app.oneshot(after_del).await.unwrap().status(),
            StatusCode::NOT_FOUND
        );
    }

    #[tokio::test]
    async fn invalid_format_upload_is_rejected_and_leaves_no_file() {
        let dir = tempfile::tempdir().unwrap();
        let clips_dir = dir.path().join("clips");
        let app = router(test_state(clips_dir.clone()));

        let bad = Request::builder()
            .method("POST")
            .uri("/api/clips")
            .header("authorization", format!("Bearer {TEST_TOKEN}"))
            .header("x-clip-id", "bad-clip")
            .body(Body::from(b"not-audio".to_vec()))
            .unwrap();
        assert_eq!(
            app.oneshot(bad).await.unwrap().status(),
            StatusCode::BAD_REQUEST
        );
        assert!(!clips_dir.exists());
    }
}
