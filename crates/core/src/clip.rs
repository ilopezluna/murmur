//! Core audio clip types, validation, format detection, day bounds, and HTTP byte-range parsing.

use std::path::Path;

use chrono::{DateTime, Duration, FixedOffset, NaiveDate, TimeZone, Utc};
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Maximum clip duration accepted in metadata (36 minutes, matching 64 MiB WAV cap).
pub const MAX_CLIP_DURATION_MS: i64 = 36 * 60 * 1000;

#[derive(Debug, Error, PartialEq, Eq)]
pub enum ClipError {
    #[error("clip id must be 1..=128 ASCII chars ([A-Za-z0-9._-]) without '..'")]
    InvalidClipId,
}

#[derive(Debug, Error, PartialEq, Eq)]
pub enum RangeError {
    #[error("invalid or unsatisfiable byte range")]
    Unsatisfiable,
}

/// Supported uploaded and stored audio container formats.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum AudioFormat {
    Wav,
    OggOpus,
    M4a,
}

impl AudioFormat {
    pub fn extension(self) -> &'static str {
        match self {
            Self::Wav => "wav",
            Self::OggOpus => "opus",
            Self::M4a => "m4a",
        }
    }

    pub fn content_type(self) -> &'static str {
        match self {
            Self::Wav => "audio/wav",
            Self::OggOpus => "audio/ogg",
            Self::M4a => "audio/mp4",
        }
    }

    pub fn detect_magic(bytes: &[u8]) -> Option<Self> {
        if bytes.len() >= 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WAVE" {
            return Some(Self::Wav);
        }
        if bytes.starts_with(b"OggS") {
            return Some(Self::OggOpus);
        }
        if bytes.len() >= 8 && &bytes[4..8] == b"ftyp" {
            return Some(Self::M4a);
        }
        None
    }

    pub fn detect(content_type: Option<&str>, bytes: &[u8]) -> Option<Self> {
        if let Some(fmt) = Self::detect_magic(bytes) {
            return Some(fmt);
        }
        let mime = content_type?
            .split(';')
            .next()?
            .trim()
            .to_ascii_lowercase();
        match mime.as_str() {
            "audio/wav" | "audio/x-wav" | "audio/wave" => Some(Self::Wav),
            "audio/ogg" | "audio/opus" | "application/ogg" => Some(Self::OggOpus),
            "audio/mp4" | "audio/m4a" | "audio/x-m4a" | "audio/aac" => Some(Self::M4a),
            _ => None,
        }
    }

    pub fn from_path(path: &Path) -> Self {
        match path
            .extension()
            .and_then(|e| e.to_str())
            .map(|e| e.to_ascii_lowercase())
            .as_deref()
        {
            Some("opus" | "ogg") => Self::OggOpus,
            Some("m4a" | "mp4") => Self::M4a,
            _ => Self::Wav,
        }
    }
}

/// Validates a client-supplied clip identifier for safe use as a DB primary key and storage filename.
pub fn validate_clip_id(raw: &str) -> Result<String, ClipError> {
    let trimmed = raw.trim();
    if trimmed.is_empty()
        || trimmed.len() > 128
        || trimmed.contains("..")
        || trimmed.starts_with('.')
        || !trimmed
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_' || c == '.')
    {
        return Err(ClipError::InvalidClipId);
    }
    Ok(trimmed.to_string())
}

/// Computes the half-open UTC interval `[start, end)` for a local calendar day at `tz_offset_minutes`.
pub fn local_day_bounds(
    date: NaiveDate,
    tz_offset_minutes: i32,
) -> Option<(DateTime<Utc>, DateTime<Utc>)> {
    if !(-840..=840).contains(&tz_offset_minutes) {
        return None;
    }
    let offset = FixedOffset::east_opt(tz_offset_minutes * 60)?;
    let start_naive = date.and_hms_opt(0, 0, 0)?;
    let start_local = offset.from_local_datetime(&start_naive).single()?;
    let start_utc = start_local.with_timezone(&Utc);
    let end_utc = start_utc + Duration::days(1);
    Some((start_utc, end_utc))
}

/// Inclusive byte range `[start, end]` for HTTP 206 Partial Content responses.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ByteRange {
    pub start: u64,
    pub end: u64,
}

impl ByteRange {
    pub fn len(self) -> u64 {
        self.end - self.start + 1
    }

    pub fn is_empty(self) -> bool {
        false
    }
}

/// Parses a single RFC 9110 `Range: bytes=...` header against `total_len`.
///
/// Multi-range headers (containing `,`) are rejected as unsatisfiable to keep audio streaming simple.
pub fn parse_http_range(header: &str, total_len: u64) -> Result<ByteRange, RangeError> {
    if total_len == 0 {
        return Err(RangeError::Unsatisfiable);
    }
    let spec = header
        .trim()
        .strip_prefix("bytes=")
        .ok_or(RangeError::Unsatisfiable)?
        .trim();
    if spec.contains(',') {
        return Err(RangeError::Unsatisfiable);
    }
    let (start_str, end_str) = spec.split_once('-').ok_or(RangeError::Unsatisfiable)?;
    let start_str = start_str.trim();
    let end_str = end_str.trim();

    if start_str.is_empty() {
        let suffix: u64 = end_str.parse().map_err(|_| RangeError::Unsatisfiable)?;
        if suffix == 0 {
            return Err(RangeError::Unsatisfiable);
        }
        let start = total_len.saturating_sub(suffix);
        Ok(ByteRange {
            start,
            end: total_len - 1,
        })
    } else {
        let start: u64 = start_str.parse().map_err(|_| RangeError::Unsatisfiable)?;
        if start >= total_len {
            return Err(RangeError::Unsatisfiable);
        }
        let end = if end_str.is_empty() {
            total_len - 1
        } else {
            let parsed_end: u64 = end_str.parse().map_err(|_| RangeError::Unsatisfiable)?;
            if parsed_end < start {
                return Err(RangeError::Unsatisfiable);
            }
            parsed_end.min(total_len - 1)
        };
        Ok(ByteRange { start, end })
    }
}

/// Processing lifecycle status of a stored audio clip (extensible for future async workers).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ClipStatus {
    Stored,
}

impl ClipStatus {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Stored => "stored",
        }
    }

    pub fn from_db(_raw: &str) -> Self {
        Self::Stored
    }
}

/// Metadata record for a persisted audio clip.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Clip {
    pub id: String,
    pub content_type: String,
    pub size_bytes: u64,
    pub captured_at: String,
    pub uploaded_at: String,
    pub duration_ms: Option<i64>,
    pub mean_rms: Option<f64>,
    pub tz_offset_minutes: Option<i32>,
    pub status: ClipStatus,
}
