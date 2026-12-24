//! Shared environment-based configuration for `murmur-server` and `murmur-reprocess`.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use crate::engine::{Engine, HttpEngine};
use crate::pipeline::parse_allowed_languages;
use crate::storage::{AudioStore, LocalDiskStore, S3Store};

pub const DEFAULT_SERVER_PORT: u16 = 8787;

/// Calibrated default cosine-similarity thresholds for WeSpeaker embeddings (pyannote ResNet34-LM).
pub const DEFAULT_SPEAKER_MATCH_THRESHOLD: f32 = 0.55;
pub const DEFAULT_SPEAKER_SUGGESTION_THRESHOLD: f32 = 0.40;

pub fn resolve_engine_url(raw: Option<&str>) -> Result<String, String> {
    raw.map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToString::to_string)
        .ok_or_else(|| {
            "MURMUR_ENGINE_URL is required (e.g. http://127.0.0.1:8090). Start the Python engine with `uvicorn server:app --app-dir engine --host 127.0.0.1 --port 8090`.".to_string()
        })
}

pub fn resolve_port(raw: Option<&str>) -> Result<u16, String> {
    match raw.map(str::trim).filter(|s| !s.is_empty()) {
        None => Ok(DEFAULT_SERVER_PORT),
        Some(val) => val
            .parse::<u16>()
            .ok()
            .filter(|&p| p > 0)
            .ok_or_else(|| format!("invalid MURMUR_PORT value: `{val}` (expected 1..=65535)")),
    }
}

pub fn resolve_db_path(data_dir: &Path, raw_override: Option<&str>) -> PathBuf {
    match raw_override.map(str::trim).filter(|s| !s.is_empty()) {
        Some(path) => PathBuf::from(path),
        None => data_dir.join("murmur.db"),
    }
}

pub fn env_f32(name: &str) -> Option<f32> {
    std::env::var(name)
        .ok()
        .and_then(|s| s.trim().parse::<f32>().ok())
        .filter(|v| v.is_finite())
}

pub fn read_only_audio_from_env() -> bool {
    matches!(
        std::env::var("MURMUR_READ_ONLY_AUDIO").as_deref(),
        Ok("1") | Ok("true") | Ok("TRUE")
    )
}

pub fn data_dir_from_env() -> PathBuf {
    PathBuf::from(std::env::var("MURMUR_DATA_DIR").unwrap_or_else(|_| "data".into()))
}

pub fn allowed_languages_from_env() -> Vec<String> {
    parse_allowed_languages(
        &std::env::var("MURMUR_WHISPER_LANGUAGES").unwrap_or_else(|_| "ca,es,en".into()),
    )
}

pub fn speaker_thresholds_from_env() -> (f32, f32) {
    let match_threshold =
        env_f32("MURMUR_SPEAKER_MATCH_THRESHOLD").unwrap_or(DEFAULT_SPEAKER_MATCH_THRESHOLD);
    let suggestion_threshold = env_f32("MURMUR_SPEAKER_SUGGESTION_THRESHOLD")
        .unwrap_or(DEFAULT_SPEAKER_SUGGESTION_THRESHOLD);
    assert!(
        (0.0..=1.0).contains(&match_threshold)
            && (0.0..=1.0).contains(&suggestion_threshold)
            && suggestion_threshold <= match_threshold,
        "invalid speaker thresholds: match={match_threshold}, suggestion={suggestion_threshold} (expected 0.0 <= suggestion <= match <= 1.0)"
    );
    (match_threshold, suggestion_threshold)
}

/// Builds the stateless HTTP audio processing engine from `MURMUR_ENGINE_URL`.
///
/// Must be called outside a Tokio runtime so `reqwest::blocking::Client` never panics on drop.
pub fn build_engine_from_env(_allowed_languages: &[String]) -> Result<Arc<dyn Engine>, String> {
    let url = resolve_engine_url(std::env::var("MURMUR_ENGINE_URL").ok().as_deref())?;
    eprintln!("[startup] using audio engine at {url}");
    let engine = HttpEngine::new(&url).map_err(|e| format!("invalid MURMUR_ENGINE_URL: {e}"))?;
    Ok(Arc::new(engine))
}

/// Builds the configured `AudioStore` (`S3Store` if `MURMUR_S3_BUCKET` is set, else `LocalDiskStore`).
pub fn build_audio_store_from_env(
    data_dir: &Path,
    rt_handle: tokio::runtime::Handle,
) -> Result<Arc<dyn AudioStore>, String> {
    let clips_dir = data_dir.join("clips");
    let s3_bucket = std::env::var("MURMUR_S3_BUCKET")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());
    match s3_bucket {
        Some(bucket) => {
            let endpoint = std::env::var("MURMUR_S3_ENDPOINT")
                .ok()
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty());
            let region = std::env::var("MURMUR_S3_REGION")
                .ok()
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| "us-east-1".to_string());
            let prefix = std::env::var("MURMUR_S3_PREFIX").unwrap_or_else(|_| "clips".to_string());
            eprintln!("[startup] using S3 audio storage bucket={bucket} region={region}");
            Ok(Arc::new(
                S3Store::from_env(
                    &bucket,
                    endpoint.as_deref(),
                    &region,
                    &prefix,
                    clips_dir,
                    rt_handle,
                )
                .map_err(|e| format!("failed to configure S3 audio storage: {e}"))?,
            ))
        }
        None => Ok(Arc::new(LocalDiskStore::new(clips_dir))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolve_engine_url_errors_when_missing_or_blank() {
        for raw in [None, Some(""), Some("   ")] {
            let err = resolve_engine_url(raw).unwrap_err();
            assert!(
                err.contains("MURMUR_ENGINE_URL") && err.contains("required"),
                "expected required env var message, got: {err}"
            );
        }
        assert_eq!(
            resolve_engine_url(Some(" http://127.0.0.1:8090 ")).unwrap(),
            "http://127.0.0.1:8090"
        );
    }

    #[test]
    fn resolve_port_defaults_and_validates() {
        assert_eq!(resolve_port(None).unwrap(), DEFAULT_SERVER_PORT);
        assert_eq!(resolve_port(Some("")).unwrap(), DEFAULT_SERVER_PORT);
        assert_eq!(resolve_port(Some(" 8789 ")).unwrap(), 8789);
        assert!(resolve_port(Some("0")).is_err());
        assert!(resolve_port(Some("not-a-port")).is_err());
    }

    #[test]
    fn resolve_db_path_uses_override_or_data_dir_default() {
        let dir = Path::new("/tmp/murmur-data");
        assert_eq!(
            resolve_db_path(dir, None),
            PathBuf::from("/tmp/murmur-data/murmur.db")
        );
        assert_eq!(
            resolve_db_path(dir, Some("  ")),
            PathBuf::from("/tmp/murmur-data/murmur.db")
        );
        assert_eq!(
            resolve_db_path(dir, Some("/tmp/copy.db")),
            PathBuf::from("/tmp/copy.db")
        );
    }
}
