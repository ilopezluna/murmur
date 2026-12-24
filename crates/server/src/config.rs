//! Shared environment-based configuration for `murmur-server` and `murmur-reprocess`.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use chrono::Utc;
use murmur_core::language::{DEFAULT_LANG_MIN_PROB, DEFAULT_LANG_MIN_SECS};

use crate::embedder::{
    ONNX_DEFAULT_MATCH_THRESHOLD, ONNX_DEFAULT_SUGGESTION_THRESHOLD, OnnxSpeakerEmbedder,
};
use crate::engine::{Engine, InProcessEngine};
use crate::pipeline::{
    Diarizer, HttpAsrTranscriber, HttpDiarizer, NoopDiarizer, PipelineError, Transcriber,
    TranscriptionResult, WhisperCliTranscriber, WhisperServerTranscriber, WholeClipVad,
    parse_allowed_languages,
};
use crate::storage::{AudioStore, LocalDiskStore, S3Store};

pub const DEFAULT_SERVER_PORT: u16 = 8787;

const SPEAKER_MODEL_DOWNLOAD_URL: &str = "https://huggingface.co/Wespeaker/wespeaker-voxceleb-campplus/resolve/main/voxceleb_CAM%2B%2B.onnx";

/// Selects between the local Python ASR sidecar, persistent `whisper-server`, and per-clip `whisper-cli`.
enum ServerTranscriber {
    AsrSidecar(HttpAsrTranscriber),
    Cli(WhisperCliTranscriber),
    Http(WhisperServerTranscriber),
}

impl Transcriber for ServerTranscriber {
    fn transcribe(&self, pcm_16khz: &[f32]) -> Result<String, PipelineError> {
        match self {
            ServerTranscriber::AsrSidecar(asr) => asr.transcribe(pcm_16khz),
            ServerTranscriber::Cli(cli) => cli.transcribe(pcm_16khz),
            ServerTranscriber::Http(http) => http.transcribe(pcm_16khz),
        }
    }

    fn transcribe_with_language(
        &self,
        pcm_16khz: &[f32],
    ) -> Result<(String, Option<String>), PipelineError> {
        match self {
            ServerTranscriber::AsrSidecar(asr) => asr.transcribe_with_language(pcm_16khz),
            ServerTranscriber::Cli(cli) => cli.transcribe_with_language(pcm_16khz),
            ServerTranscriber::Http(http) => http.transcribe_with_language(pcm_16khz),
        }
    }

    fn transcribe_with_language_at(
        &self,
        pcm_16khz: &[f32],
        clip_time: chrono::DateTime<Utc>,
    ) -> Result<(String, Option<String>), PipelineError> {
        match self {
            ServerTranscriber::AsrSidecar(asr) => {
                asr.transcribe_with_language_at(pcm_16khz, clip_time)
            }
            ServerTranscriber::Cli(cli) => cli.transcribe_with_language_at(pcm_16khz, clip_time),
            ServerTranscriber::Http(http) => http.transcribe_with_language_at(pcm_16khz, clip_time),
        }
    }

    fn transcribe_with_hint(
        &self,
        pcm_16khz: &[f32],
        language_hint: Option<&str>,
        allowed_languages: &[String],
    ) -> Result<TranscriptionResult, PipelineError> {
        match self {
            ServerTranscriber::AsrSidecar(asr) => {
                asr.transcribe_with_hint(pcm_16khz, language_hint, allowed_languages)
            }
            ServerTranscriber::Cli(cli) => {
                cli.transcribe_with_hint(pcm_16khz, language_hint, allowed_languages)
            }
            ServerTranscriber::Http(http) => {
                http.transcribe_with_hint(pcm_16khz, language_hint, allowed_languages)
            }
        }
    }
}

pub fn resolve_speaker_model_path(raw: Option<&str>) -> Result<PathBuf, String> {
    let path = raw
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(PathBuf::from)
        .ok_or_else(|| {
            format!(
                "MURMUR_SPEAKER_MODEL is required. Download wespeaker_en_voxceleb_CAM++.onnx from {SPEAKER_MODEL_DOWNLOAD_URL} and set MURMUR_SPEAKER_MODEL to its path."
            )
        })?;

    if !path.is_file() {
        return Err(format!(
            "MURMUR_SPEAKER_MODEL path does not exist (or is not a file): {}",
            path.display()
        ));
    }

    Ok(path)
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
        env_f32("MURMUR_SPEAKER_MATCH_THRESHOLD").unwrap_or(ONNX_DEFAULT_MATCH_THRESHOLD);
    let suggestion_threshold =
        env_f32("MURMUR_SPEAKER_SUGGESTION_THRESHOLD").unwrap_or(ONNX_DEFAULT_SUGGESTION_THRESHOLD);
    assert!(
        (0.0..=1.0).contains(&match_threshold)
            && (0.0..=1.0).contains(&suggestion_threshold)
            && suggestion_threshold <= match_threshold,
        "invalid speaker thresholds: match={match_threshold}, suggestion={suggestion_threshold} (expected 0.0 <= suggestion <= match <= 1.0)"
    );
    (match_threshold, suggestion_threshold)
}

/// Builds the stateless audio processing engine from the standard `MURMUR_*` env vars.
///
/// Must be called outside a Tokio runtime so `reqwest::blocking::Client` never panics on drop.
pub fn build_engine_from_env(allowed_languages: &[String]) -> Result<Arc<dyn Engine>, String> {
    let model_path = PathBuf::from(
        std::env::var("MURMUR_WHISPER_MODEL")
            .unwrap_or_else(|_| "models/ggml-large-v3-turbo.bin".into()),
    );
    let vad_model_path = std::env::var("MURMUR_VAD_MODEL")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .map(PathBuf::from);
    let initial_prompt = std::env::var("MURMUR_WHISPER_PROMPT")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());
    let asr_url = std::env::var("MURMUR_ASR_URL")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());
    let whisper_server_url = std::env::var("MURMUR_WHISPER_SERVER_URL")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());

    let lang_min_secs = env_f32("MURMUR_LANG_MIN_SECS").unwrap_or(DEFAULT_LANG_MIN_SECS);
    let lang_min_prob = env_f32("MURMUR_LANG_MIN_PROB").unwrap_or(DEFAULT_LANG_MIN_PROB);

    // Priority: MURMUR_ASR_URL (Python sidecar) > MURMUR_WHISPER_SERVER_URL > whisper-cli.
    let transcriber = match (asr_url, whisper_server_url) {
        (Some(url), _) => ServerTranscriber::AsrSidecar(
            HttpAsrTranscriber::new(url)
                .map_err(|e| format!("invalid MURMUR_ASR_URL: {e}"))?
                .with_allowed_languages(allowed_languages.to_vec())
                .with_initial_prompt(initial_prompt)
                .with_language_thresholds(lang_min_secs, lang_min_prob),
        ),
        (None, Some(url)) => ServerTranscriber::Http(
            WhisperServerTranscriber::new(url)
                .map_err(|e| format!("invalid MURMUR_WHISPER_SERVER_URL: {e}"))?
                .with_allowed_languages(allowed_languages.to_vec())
                .with_initial_prompt(initial_prompt),
        ),
        (None, None) => ServerTranscriber::Cli(
            WhisperCliTranscriber::new(model_path)
                .with_vad_model(vad_model_path)
                .with_allowed_languages(allowed_languages.to_vec())
                .with_initial_prompt(initial_prompt),
        ),
    };

    let speaker_model_path =
        resolve_speaker_model_path(std::env::var("MURMUR_SPEAKER_MODEL").ok().as_deref())?;

    eprintln!(
        "[startup] loading ONNX speaker model from {}",
        speaker_model_path.display()
    );
    let embedder = OnnxSpeakerEmbedder::from_file(&speaker_model_path)
        .map_err(|e| format!("failed to load MURMUR_SPEAKER_MODEL: {e}"))?;

    let diarize_url = std::env::var("MURMUR_DIARIZE_URL")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());
    let diarizer: Arc<dyn Diarizer> = match diarize_url {
        Some(url) => Arc::new(
            HttpDiarizer::new(url).map_err(|e| format!("invalid MURMUR_DIARIZE_URL: {e}"))?,
        ),
        None => Arc::new(NoopDiarizer),
    };

    Ok(Arc::new(
        InProcessEngine::new(WholeClipVad::default(), transcriber, embedder)
            .with_diarizer(diarizer),
    ))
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
    fn resolve_speaker_model_path_errors_when_missing_or_blank() {
        for raw in [None, Some(""), Some("   ")] {
            let err = resolve_speaker_model_path(raw).unwrap_err();
            assert!(
                err.contains("MURMUR_SPEAKER_MODEL") && err.contains("required"),
                "expected required env var message, got: {err}"
            );
            assert!(
                err.contains("huggingface.co/Wespeaker/wespeaker-voxceleb-campplus"),
                "expected download URL in message, got: {err}"
            );
        }
    }

    #[test]
    fn resolve_speaker_model_path_errors_when_file_missing() {
        let dir = tempfile::tempdir().unwrap();
        let missing = dir.path().join("does-not-exist.onnx");
        let err = resolve_speaker_model_path(missing.to_str()).unwrap_err();
        assert!(
            err.contains("does not exist") && err.contains("does-not-exist.onnx"),
            "expected missing file message, got: {err}"
        );
    }

    #[test]
    fn resolve_speaker_model_path_accepts_existing_file() {
        let file = tempfile::NamedTempFile::new().unwrap();
        let path = resolve_speaker_model_path(file.path().to_str()).unwrap();
        assert_eq!(path, file.path());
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
