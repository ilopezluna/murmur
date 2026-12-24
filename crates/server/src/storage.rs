//! Pluggable audio clip storage backends (`LocalDiskStore` by default, optional `S3Store`).

use std::path::{Path, PathBuf};
use std::sync::Arc;

use s3::creds::Credentials;
use s3::{Bucket, Region};
use thiserror::Error;

use crate::pipeline::AudioFormat;

#[derive(Debug, Error)]
pub enum StorageError {
    #[error("audio clip not found: {0}")]
    NotFound(String),
    #[error("storage backend error: {0}")]
    Backend(String),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StoredAudio {
    pub bytes: Vec<u8>,
    pub content_type: String,
}

/// Abstraction for persisting, retrieving, and deleting raw retained audio clips.
pub trait AudioStore: Send + Sync {
    /// Persists clip audio bytes and returns the opaque key stored in `audio_clips.file_path`.
    fn put(&self, clip_id: &str, bytes: &[u8], content_type: &str) -> Result<String, StorageError>;

    /// Reads stored clip bytes and content type.
    fn get(&self, clip_id: &str, stored_key: Option<&str>) -> Result<StoredAudio, StorageError>;

    /// Deletes a stored clip (idempotent: missing objects succeed).
    fn delete(&self, clip_id: &str, stored_key: Option<&str>) -> Result<(), StorageError>;
}

fn extension_for_content_type(content_type: &str) -> &'static str {
    let mime = content_type
        .split(';')
        .next()
        .unwrap_or("")
        .trim()
        .to_ascii_lowercase();
    match mime.as_str() {
        "audio/ogg" | "audio/opus" | "application/ogg" => "opus",
        "audio/mp4" | "audio/m4a" | "audio/x-m4a" | "audio/aac" => "m4a",
        _ => "wav",
    }
}

/// Default local filesystem storage under `clips_dir`.
#[derive(Debug, Clone)]
pub struct LocalDiskStore {
    clips_dir: PathBuf,
}

impl LocalDiskStore {
    pub fn new(clips_dir: impl Into<PathBuf>) -> Self {
        Self {
            clips_dir: clips_dir.into(),
        }
    }

    fn resolve_path(&self, clip_id: &str, stored_key: Option<&str>) -> Option<PathBuf> {
        if let Some(key) = stored_key
            && !key.trim().is_empty()
        {
            return Some(PathBuf::from(key));
        }
        for ext in ["opus", "m4a", "wav"] {
            let candidate = self.clips_dir.join(format!("{clip_id}.{ext}"));
            if candidate.exists() {
                return Some(candidate);
            }
        }
        None
    }
}

impl AudioStore for LocalDiskStore {
    fn put(&self, clip_id: &str, bytes: &[u8], content_type: &str) -> Result<String, StorageError> {
        std::fs::create_dir_all(&self.clips_dir)
            .map_err(|e| StorageError::Backend(e.to_string()))?;
        let ext = extension_for_content_type(content_type);
        let final_path = self.clips_dir.join(format!("{clip_id}.{ext}"));
        let tmp_file = tempfile::Builder::new()
            .prefix("store-")
            .suffix(&format!(".{ext}"))
            .tempfile_in(&self.clips_dir)
            .map_err(|e| StorageError::Backend(e.to_string()))?;
        std::fs::write(tmp_file.path(), bytes)
            .map_err(|e| StorageError::Backend(e.to_string()))?;
        tmp_file
            .persist(&final_path)
            .map_err(|e| StorageError::Backend(e.error.to_string()))?;
        Ok(final_path.to_string_lossy().into_owned())
    }

    fn get(&self, clip_id: &str, stored_key: Option<&str>) -> Result<StoredAudio, StorageError> {
        let Some(path) = self.resolve_path(clip_id, stored_key) else {
            return Err(StorageError::NotFound(clip_id.to_string()));
        };
        let bytes = std::fs::read(&path).map_err(|e| {
            if e.kind() == std::io::ErrorKind::NotFound {
                StorageError::NotFound(clip_id.to_string())
            } else {
                StorageError::Backend(e.to_string())
            }
        })?;
        let content_type = AudioFormat::from_path(&path).content_type().to_string();
        Ok(StoredAudio {
            bytes,
            content_type,
        })
    }

    fn delete(&self, clip_id: &str, stored_key: Option<&str>) -> Result<(), StorageError> {
        let Some(path) = self.resolve_path(clip_id, stored_key) else {
            return Ok(());
        };
        match std::fs::remove_file(&path) {
            Ok(()) => Ok(()),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
            Err(e) => Err(StorageError::Backend(e.to_string())),
        }
    }
}

/// S3-compatible object storage (AWS S3, Cloudflare R2, MinIO) via `rust-s3`.
///
/// S3 object keys are stored with an `s3://` prefix so legacy local disk paths saved
/// before enabling S3 continue to read and expire via `LocalDiskStore`.
pub struct S3Store {
    bucket: Box<Bucket>,
    prefix: String,
    local_fallback: LocalDiskStore,
    rt: tokio::runtime::Handle,
}

impl S3Store {
    const KEY_SCHEME: &'static str = "s3://";

    /// Builds an `S3Store` from environment variables (`AWS_ACCESS_KEY_ID` / `AWS_SECRET_ACCESS_KEY`).
    pub fn from_env(
        bucket_name: &str,
        endpoint: Option<&str>,
        region_name: &str,
        prefix: &str,
        local_clips_dir: PathBuf,
        rt: tokio::runtime::Handle,
    ) -> Result<Self, StorageError> {
        let region = match endpoint.map(str::trim).filter(|s| !s.is_empty()) {
            Some(ep) => Region::Custom {
                region: region_name.to_string(),
                endpoint: ep.to_string(),
            },
            None => region_name
                .parse::<Region>()
                .map_err(|e| StorageError::Backend(format!("invalid S3 region: {e}")))?,
        };
        let credentials = Credentials::from_env()
            .map_err(|e| StorageError::Backend(format!("failed to load AWS credentials from env: {e}")))?;
        let mut bucket = Bucket::new(bucket_name, region, credentials)
            .map_err(|e| StorageError::Backend(format!("failed to create S3 bucket client: {e}")))?;
        if endpoint.is_some() {
            bucket = bucket.with_path_style();
        }
        Ok(Self {
            bucket,
            prefix: prefix.trim_matches('/').to_string(),
            local_fallback: LocalDiskStore::new(local_clips_dir),
            rt,
        })
    }

    fn object_key(&self, clip_id: &str, ext: &str) -> String {
        if self.prefix.is_empty() {
            format!("{clip_id}.{ext}")
        } else {
            format!("{}/{clip_id}.{ext}", self.prefix)
        }
    }
}

impl AudioStore for S3Store {
    fn put(&self, clip_id: &str, bytes: &[u8], content_type: &str) -> Result<String, StorageError> {
        let ext = extension_for_content_type(content_type);
        let key = self.object_key(clip_id, ext);
        let resp = self
            .rt
            .block_on(self.bucket.put_object_with_content_type(&key, bytes, content_type))
            .map_err(|e| StorageError::Backend(format!("S3 put failed: {e}")))?;
        if !(200..300).contains(&resp.status_code()) {
            return Err(StorageError::Backend(format!(
                "S3 put returned HTTP {}",
                resp.status_code()
            )));
        }
        Ok(format!("{}{key}", Self::KEY_SCHEME))
    }

    fn get(&self, clip_id: &str, stored_key: Option<&str>) -> Result<StoredAudio, StorageError> {
        let key = match stored_key.map(str::trim).filter(|s| !s.is_empty()) {
            Some(raw) => match raw.strip_prefix(Self::KEY_SCHEME) {
                Some(s3_key) => s3_key.to_string(),
                None => return self.local_fallback.get(clip_id, Some(raw)),
            },
            None => self.object_key(clip_id, "opus"),
        };
        let resp = self
            .rt
            .block_on(self.bucket.get_object(&key))
            .map_err(|e| StorageError::Backend(format!("S3 get failed: {e}")))?;
        if resp.status_code() == 404 {
            return Err(StorageError::NotFound(clip_id.to_string()));
        }
        if !(200..300).contains(&resp.status_code()) {
            return Err(StorageError::Backend(format!(
                "S3 get returned HTTP {}",
                resp.status_code()
            )));
        }
        let content_type = AudioFormat::from_path(Path::new(&key))
            .content_type()
            .to_string();
        Ok(StoredAudio {
            bytes: resp.to_vec(),
            content_type,
        })
    }

    fn delete(&self, clip_id: &str, stored_key: Option<&str>) -> Result<(), StorageError> {
        let key = match stored_key.map(str::trim).filter(|s| !s.is_empty()) {
            Some(raw) => match raw.strip_prefix(Self::KEY_SCHEME) {
                Some(s3_key) => s3_key.to_string(),
                None => return self.local_fallback.delete(clip_id, Some(raw)),
            },
            None => self.object_key(clip_id, "opus"),
        };
        let resp = self
            .rt
            .block_on(self.bucket.delete_object(&key))
            .map_err(|e| StorageError::Backend(format!("S3 delete failed: {e}")))?;
        if resp.status_code() == 404 || (200..300).contains(&resp.status_code()) {
            Ok(())
        } else {
            Err(StorageError::Backend(format!(
                "S3 delete returned HTTP {}",
                resp.status_code()
            )))
        }
    }
}

/// Read-only wrapper around an [`AudioStore`] that allows reads (`get`) and rejects `put`/`delete`.
pub struct ReadOnlyAudioStore {
    inner: Arc<dyn AudioStore>,
}

impl ReadOnlyAudioStore {
    pub fn new(inner: Arc<dyn AudioStore>) -> Self {
        Self { inner }
    }
}

impl AudioStore for ReadOnlyAudioStore {
    fn put(&self, _clip_id: &str, _bytes: &[u8], _content_type: &str) -> Result<String, StorageError> {
        Err(StorageError::Backend(
            "audio store is read-only (MURMUR_READ_ONLY_AUDIO)".to_string(),
        ))
    }

    fn get(&self, clip_id: &str, stored_key: Option<&str>) -> Result<StoredAudio, StorageError> {
        self.inner.get(clip_id, stored_key)
    }

    fn delete(&self, _clip_id: &str, _stored_key: Option<&str>) -> Result<(), StorageError> {
        Err(StorageError::Backend(
            "audio store is read-only (MURMUR_READ_ONLY_AUDIO)".to_string(),
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn local_disk_store_put_get_and_idempotent_delete() {
        let dir = tempfile::tempdir().unwrap();
        let store = LocalDiskStore::new(dir.path());

        let key = store.put("clip-1", b"OggS-fake", "audio/ogg").unwrap();
        assert!(Path::new(&key).exists());
        assert!(key.ends_with(".opus"));

        let loaded = store.get("clip-1", Some(&key)).unwrap();
        assert_eq!(loaded.bytes, b"OggS-fake");
        assert_eq!(loaded.content_type, "audio/ogg");

        store.delete("clip-1", Some(&key)).unwrap();
        assert!(!Path::new(&key).exists());
        // Deleting again is idempotent.
        store.delete("clip-1", Some(&key)).unwrap();

        let err = store.get("clip-1", Some(&key)).unwrap_err();
        assert!(matches!(err, StorageError::NotFound(_)));
    }

    #[test]
    fn read_only_audio_store_allows_get_and_rejects_put_and_delete() {
        let dir = tempfile::tempdir().unwrap();
        let disk = Arc::new(LocalDiskStore::new(dir.path()));
        let key = disk.put("clip-ro", b"wav-bytes", "audio/wav").unwrap();

        let ro = ReadOnlyAudioStore::new(disk);
        let loaded = ro.get("clip-ro", Some(&key)).unwrap();
        assert_eq!(loaded.bytes, b"wav-bytes");

        assert!(matches!(
            ro.put("clip-new", b"bytes", "audio/wav"),
            Err(StorageError::Backend(_))
        ));
        assert!(matches!(
            ro.delete("clip-ro", Some(&key)),
            Err(StorageError::Backend(_))
        ));
        assert!(Path::new(&key).exists());
    }
}
