//! Authoritative HTTP server for `murmur`.

pub mod api;
pub mod db;
pub mod embedder;
pub mod engine;
pub mod fbank;
pub mod pipeline;
pub mod storage;

use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use chrono::Utc;
use murmur_core::conversation::DEFAULT_CONVERSATION_GAP_SECS;
use murmur_core::language::{DEFAULT_LANG_MIN_PROB, DEFAULT_LANG_MIN_SECS};
use murmur_core::speaker::{DEFAULT_MATCH_THRESHOLD, DEFAULT_SUGGESTION_THRESHOLD, Embedding};
use tokio::sync::Semaphore;

use crate::api::AppState;
use crate::db::SqliteStore;
use crate::embedder::{
    ONNX_DEFAULT_MATCH_THRESHOLD, ONNX_DEFAULT_SUGGESTION_THRESHOLD, OnnxSpeakerEmbedder,
};
use crate::engine::InProcessEngine;
use crate::pipeline::{
    Diarizer, HttpAsrTranscriber, HttpDiarizer, NoopDiarizer, PipelineError, SpeakerEmbedder,
    Transcriber, TranscriptionResult, WhisperCliTranscriber, WhisperServerTranscriber,
    WholeClipVad, parse_allowed_languages,
};
use crate::storage::{AudioStore, LocalDiskStore, S3Store};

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

/// Placeholder deterministic embedder until an ONNX Wespeaker model is configured.
struct FallbackEmbedder;

impl SpeakerEmbedder for FallbackEmbedder {
    fn extract_embedding(&self, pcm_16khz: &[f32]) -> Result<Embedding, PipelineError> {
        let rms = (pcm_16khz.iter().map(|s| s * s).sum::<f32>() / pcm_16khz.len().max(1) as f32)
            .sqrt();
        Ok(vec![rms, 1.0 - rms.min(1.0), 0.1])
    }
}

/// Selects between a real ONNX WeSpeaker model and the placeholder fallback embedder.
enum ServerEmbedder {
    Onnx(OnnxSpeakerEmbedder),
    Fallback(FallbackEmbedder),
}

impl SpeakerEmbedder for ServerEmbedder {
    fn extract_embedding(&self, pcm_16khz: &[f32]) -> Result<Embedding, PipelineError> {
        match self {
            ServerEmbedder::Onnx(onnx) => onnx.extract_embedding(pcm_16khz),
            ServerEmbedder::Fallback(fb) => fb.extract_embedding(pcm_16khz),
        }
    }
}

fn env_f32(name: &str) -> Option<f32> {
    std::env::var(name)
        .ok()
        .and_then(|s| s.trim().parse::<f32>().ok())
        .filter(|v| v.is_finite())
}

fn main() {
    let data_dir = PathBuf::from(std::env::var("MURMUR_DATA_DIR").unwrap_or_else(|_| "data".into()));
    std::fs::create_dir_all(&data_dir).expect("failed to create data directory");

    let api_token = std::env::var("MURMUR_API_TOKEN")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .expect("MURMUR_API_TOKEN must be set before starting murmur-server");

    let model_path = PathBuf::from(
        std::env::var("MURMUR_WHISPER_MODEL").unwrap_or_else(|_| "models/ggml-large-v3-turbo.bin".into()),
    );
    let vad_model_path = std::env::var("MURMUR_VAD_MODEL")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .map(PathBuf::from);
    let allowed_languages = parse_allowed_languages(
        &std::env::var("MURMUR_WHISPER_LANGUAGES").unwrap_or_else(|_| "ca,es,en".into()),
    );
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

    // Build transcriber (including reqwest::blocking::Client) outside the Tokio runtime so
    // its internal runtime never panics on construction or drop.
    // Priority: MURMUR_ASR_URL (Python sidecar) > MURMUR_WHISPER_SERVER_URL > whisper-cli.
    let transcriber = match (asr_url, whisper_server_url) {
        (Some(url), _) => ServerTranscriber::AsrSidecar(
            HttpAsrTranscriber::new(url)
                .expect("invalid MURMUR_ASR_URL")
                .with_allowed_languages(allowed_languages.clone())
                .with_initial_prompt(initial_prompt)
                .with_language_thresholds(lang_min_secs, lang_min_prob),
        ),
        (None, Some(url)) => ServerTranscriber::Http(
            WhisperServerTranscriber::new(url)
                .expect("invalid MURMUR_WHISPER_SERVER_URL")
                .with_allowed_languages(allowed_languages.clone())
                .with_initial_prompt(initial_prompt),
        ),
        (None, None) => ServerTranscriber::Cli(
            WhisperCliTranscriber::new(model_path)
                .with_vad_model(vad_model_path)
                .with_allowed_languages(allowed_languages.clone())
                .with_initial_prompt(initial_prompt),
        ),
    };

    let speaker_model_path = std::env::var("MURMUR_SPEAKER_MODEL")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .map(PathBuf::from);

    let (embedder, default_match, default_suggest) = match speaker_model_path {
        Some(path) => {
            eprintln!("[startup] loading ONNX speaker model from {}", path.display());
            let onnx = OnnxSpeakerEmbedder::from_file(&path)
                .expect("failed to load MURMUR_SPEAKER_MODEL");
            (
                ServerEmbedder::Onnx(onnx),
                ONNX_DEFAULT_MATCH_THRESHOLD,
                ONNX_DEFAULT_SUGGESTION_THRESHOLD,
            )
        }
        None => {
            eprintln!(
                "[startup] warning: MURMUR_SPEAKER_MODEL not set; using placeholder FallbackEmbedder (all speakers will collapse into one cluster)"
            );
            (
                ServerEmbedder::Fallback(FallbackEmbedder),
                DEFAULT_MATCH_THRESHOLD,
                DEFAULT_SUGGESTION_THRESHOLD,
            )
        }
    };

    let match_threshold = env_f32("MURMUR_SPEAKER_MATCH_THRESHOLD").unwrap_or(default_match);
    let suggestion_threshold =
        env_f32("MURMUR_SPEAKER_SUGGESTION_THRESHOLD").unwrap_or(default_suggest);
    assert!(
        (0.0..=1.0).contains(&match_threshold)
            && (0.0..=1.0).contains(&suggestion_threshold)
            && suggestion_threshold <= match_threshold,
        "invalid speaker thresholds: match={match_threshold}, suggestion={suggestion_threshold} (expected 0.0 <= suggestion <= match <= 1.0)"
    );
    eprintln!(
        "[startup] speaker thresholds: match={match_threshold:.2} suggestion={suggestion_threshold:.2}"
    );

    let runtime = tokio::runtime::Runtime::new().expect("failed to create tokio runtime");

    let clips_dir = data_dir.join("clips");
    let s3_bucket = std::env::var("MURMUR_S3_BUCKET")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());
    let audio_store: Arc<dyn AudioStore> = match s3_bucket {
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
            Arc::new(
                S3Store::from_env(
                    &bucket,
                    endpoint.as_deref(),
                    &region,
                    &prefix,
                    clips_dir.clone(),
                    runtime.handle().clone(),
                )
                .expect("failed to configure S3 audio storage"),
            )
        }
        None => Arc::new(LocalDiskStore::new(clips_dir.clone())),
    };

    let mut store = SqliteStore::open(data_dir.join("murmur.db")).expect("failed to open sqlite db");
    if let Err(err) = store.run_retention_cleanup_with_store(Utc::now(), audio_store.as_ref()) {
        eprintln!("warning: startup retention cleanup failed: {err}");
    }
    let registry = store
        .load_registry_with_thresholds(match_threshold, suggestion_threshold)
        .expect("failed to load registry");

    let conversation_gap_secs = std::env::var("MURMUR_CONVERSATION_GAP_SECS")
        .ok()
        .and_then(|s| s.trim().parse::<i64>().ok())
        .filter(|&v| v >= 0)
        .unwrap_or(DEFAULT_CONVERSATION_GAP_SECS);

    let diarize_url = std::env::var("MURMUR_DIARIZE_URL")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());
    let diarizer: Arc<dyn Diarizer> = match diarize_url {
        Some(url) => Arc::new(HttpDiarizer::new(url).expect("invalid MURMUR_DIARIZE_URL")),
        None => Arc::new(NoopDiarizer),
    };

    let state = Arc::new(AppState {
        store: Mutex::new(store),
        registry: Mutex::new(registry),
        engine: Arc::new(
            InProcessEngine::new(WholeClipVad::default(), transcriber, embedder)
                .with_diarizer(diarizer),
        ),
        extraction_semaphore: Arc::new(Semaphore::new(1)),
        audio_store,
        api_token,
        conversation_gap_secs,
        allowed_languages,
        last_language: Mutex::new(None),
    });

    runtime.block_on(async move {
        let cleanup_state = state.clone();
        tokio::spawn(async move {
            let mut interval = tokio::time::interval(Duration::from_secs(3600));
            interval.tick().await; // skip immediate tick (already ran at startup)
            loop {
                interval.tick().await;
                let state_for_blocking = cleanup_state.clone();
                let _ = tokio::task::spawn_blocking(move || {
                    // 1. Collect & mark deletion targets under a short DB lock.
                    let targets = {
                        let Ok(mut guard) = state_for_blocking.store.lock() else {
                            return;
                        };
                        let mut list = guard.list_pending_deletions().unwrap_or_default();
                        if let (Ok(policy), Ok(clips)) =
                            (guard.retention_policy(), guard.list_clips())
                        {
                            let eval = policy.evaluate(&clips, Utc::now());
                            if !eval.expired_ids.is_empty()
                                && let Ok(marked) =
                                    guard.mark_clips_for_deletion(&eval.expired_ids)
                            {
                                list.extend(marked);
                            }
                        }
                        list
                    };

                    // 2. Delete from AudioStore without holding the DB lock.
                    let mut confirmed = Vec::new();
                    for (id, key) in targets {
                        match state_for_blocking.audio_store.delete(&id, Some(&key)) {
                            Ok(()) => confirmed.push(id),
                            Err(err) => {
                                eprintln!("warning: failed to remove expired clip {id}: {err}");
                            }
                        }
                    }

                    // 3. Reacquire DB lock briefly to remove confirmed rows.
                    if !confirmed.is_empty()
                        && let Ok(guard) = state_for_blocking.store.lock()
                    {
                        for id in confirmed {
                            if let Err(err) = guard.confirm_clip_deleted(&id) {
                                eprintln!("warning: failed to confirm deletion of {id}: {err}");
                            }
                        }
                    }
                })
                .await;
            }
        });

        let listener = tokio::net::TcpListener::bind("0.0.0.0:8787")
            .await
            .expect("failed to bind port 8787");
        axum::serve(listener, api::router(state))
            .await
            .expect("server exited with error");
    });
}
