//! Environment-based configuration for `murmur-server`.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use murmur_core::speaker::{DEFAULT_MATCH_THRESHOLD, DEFAULT_SUGGESTION_THRESHOLD};

use crate::storage::{AudioStore, LocalDiskStore, S3Store};

pub const DEFAULT_SERVER_PORT: u16 = 8787;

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

pub fn data_dir_from_env() -> PathBuf {
    PathBuf::from(std::env::var("MURMUR_DATA_DIR").unwrap_or_else(|_| "data".into()))
}

pub fn speaker_model_path_from_env() -> Option<PathBuf> {
    if let Ok(raw) = std::env::var("MURMUR_SPEAKER_MODEL") {
        let trimmed = raw.trim();
        if !trimmed.is_empty() {
            return Some(PathBuf::from(trimmed));
        }
    }
    let default_path = PathBuf::from("models/wespeaker_en_voxceleb_CAM++.onnx");
    default_path.is_file().then_some(default_path)
}

pub fn speaker_thresholds_from_env() -> (f32, f32) {
    let parse_f32 = |name: &str| {
        std::env::var(name)
            .ok()
            .and_then(|s| s.trim().parse::<f32>().ok())
            .filter(|v| v.is_finite())
    };
    let match_threshold =
        parse_f32("MURMUR_SPEAKER_MATCH_THRESHOLD").unwrap_or(DEFAULT_MATCH_THRESHOLD);
    let suggestion_threshold =
        parse_f32("MURMUR_SPEAKER_SUGGESTION_THRESHOLD").unwrap_or(DEFAULT_SUGGESTION_THRESHOLD);
    assert!(
        (0.0..=1.0).contains(&match_threshold)
            && (0.0..=1.0).contains(&suggestion_threshold)
            && suggestion_threshold <= match_threshold,
        "invalid speaker thresholds: match={match_threshold}, suggestion={suggestion_threshold}"
    );
    (match_threshold, suggestion_threshold)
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
