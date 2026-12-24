//! Shared audio format detection, language allow-list parsing, and pipeline error types.

use std::path::Path;

use thiserror::Error;

use crate::db::DbError;

/// Expected sample rate (Hz) for audio processing models.
pub const TARGET_SAMPLE_RATE: u32 = 16_000;

/// Maximum decoded audio duration accepted from uploads (36 minutes at 16 kHz,
/// matching the 64 MiB WAV upload cap).
pub const MAX_DECODED_SAMPLES: usize = (TARGET_SAMPLE_RATE as usize) * 36 * 60;

/// Default language allow-list (primary language first).
pub const DEFAULT_ALLOWED_LANGUAGES: &[&str] = &["ca", "es", "en"];

#[derive(Debug, Error)]
pub enum PipelineError {
    #[error("audio I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("unsupported audio format: {0}")]
    UnsupportedFormat(String),
    #[error("audio engine failed: {0}")]
    Engine(String),
    #[error("embedding extraction failed: {0}")]
    Embedding(String),
    #[error("database error: {0}")]
    Db(#[from] DbError),
}

/// Supported uploaded/retained clip container formats.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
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

/// Parses a comma-separated list of ISO-639-1 language codes, falling back to `["ca", "es", "en"]`.
pub fn parse_allowed_languages(raw: &str) -> Vec<String> {
    let mut langs = Vec::new();
    for part in raw.split(',') {
        let code = part.trim().to_ascii_lowercase();
        if !code.is_empty() && !langs.contains(&code) {
            langs.push(code);
        }
    }
    if langs.is_empty() {
        DEFAULT_ALLOWED_LANGUAGES
            .iter()
            .map(|s| (*s).to_string())
            .collect()
    } else {
        langs
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn audio_format_detects_magic_and_mime_fallback() {
        assert_eq!(
            AudioFormat::detect(None, b"RIFF\x00\x00\x00\x00WAVEfmt "),
            Some(AudioFormat::Wav)
        );
        assert_eq!(
            AudioFormat::detect(None, b"OggS\x00\x02"),
            Some(AudioFormat::OggOpus)
        );
        assert_eq!(
            AudioFormat::detect(None, b"\x00\x00\x00\x20ftypM4A "),
            Some(AudioFormat::M4a)
        );
        assert_eq!(
            AudioFormat::detect(Some("audio/ogg; codecs=opus"), b"unknown"),
            Some(AudioFormat::OggOpus)
        );
        assert_eq!(AudioFormat::detect(None, b"garbage"), None);
    }

    #[test]
    fn parse_allowed_languages_deduplicates_and_falls_back() {
        assert_eq!(
            parse_allowed_languages(" CA, es , ca "),
            vec!["ca".to_string(), "es".to_string()]
        );
        assert_eq!(
            parse_allowed_languages(" , "),
            vec!["ca".to_string(), "es".to_string(), "en".to_string()]
        );
    }
}
