//! Authoritative HTTP server for `murmur`.

pub mod api;
pub mod db;
pub mod pipeline;

use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use murmur_core::speaker::Embedding;

use crate::api::AppState;
use crate::db::SqliteStore;
use crate::pipeline::{
    EnergyVad, PipelineError, PipelineProcessor, SpeakerEmbedder, WhisperCliTranscriber,
};

/// Placeholder deterministic embedder until an ONNX Wespeaker model is configured.
struct FallbackEmbedder;

impl SpeakerEmbedder for FallbackEmbedder {
    fn extract_embedding(&self, pcm_16khz: &[f32]) -> Result<Embedding, PipelineError> {
        let rms = (pcm_16khz.iter().map(|s| s * s).sum::<f32>() / pcm_16khz.len().max(1) as f32)
            .sqrt();
        Ok(vec![rms, 1.0 - rms.min(1.0), 0.1])
    }
}

#[tokio::main]
async fn main() {
    let data_dir = PathBuf::from(std::env::var("MURMUR_DATA_DIR").unwrap_or_else(|_| "data".into()));
    std::fs::create_dir_all(&data_dir).expect("failed to create data directory");

    let model_path = PathBuf::from(
        std::env::var("MURMUR_WHISPER_MODEL").unwrap_or_else(|_| "models/ggml-large-v3-turbo.bin".into()),
    );

    let store = SqliteStore::open(data_dir.join("murmur.db")).expect("failed to open sqlite db");
    let registry = store.load_registry().expect("failed to load registry");

    let state = Arc::new(AppState {
        store: Mutex::new(store),
        registry: Mutex::new(registry),
        processor: PipelineProcessor::new(
            EnergyVad::default(),
            WhisperCliTranscriber::new(model_path),
            FallbackEmbedder,
        ),
        clips_dir: data_dir.join("clips"),
    });

    let listener = tokio::net::TcpListener::bind("0.0.0.0:8787")
        .await
        .expect("failed to bind port 8787");
    axum::serve(listener, api::router(state))
        .await
        .expect("server exited with error");
}
