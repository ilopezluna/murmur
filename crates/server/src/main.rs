//! Authoritative HTTP server for `murmur`.

use std::sync::{Arc, Mutex};

use murmur_server::api::{self, AppState};
use murmur_server::config::{
    build_audio_store_from_env, data_dir_from_env, resolve_db_path, resolve_port,
    speaker_model_path_from_env, speaker_thresholds_from_env,
};
use murmur_server::db::SqliteStore;
use murmur_server::processor::{PostProcessor, ProcessorHub};
use murmur_server::speaker_id::{SpeakerIdProcessor, WeSpeakerOnnxExtractor};

fn main() {
    let data_dir = data_dir_from_env();
    std::fs::create_dir_all(&data_dir).expect("failed to create data directory");

    let api_token = std::env::var("MURMUR_API_TOKEN")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .expect("MURMUR_API_TOKEN must be set before starting murmur-server");

    let port = match resolve_port(std::env::var("MURMUR_PORT").ok().as_deref()) {
        Ok(p) => p,
        Err(msg) => {
            eprintln!("[startup] error: {msg}");
            std::process::exit(1);
        }
    };

    let db_path = resolve_db_path(&data_dir, std::env::var("MURMUR_DB_PATH").ok().as_deref());
    if let Some(parent) = db_path.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent).expect("failed to create database directory");
    }

    let runtime = tokio::runtime::Runtime::new().expect("failed to create tokio runtime");

    let audio_store = match build_audio_store_from_env(&data_dir, runtime.handle().clone()) {
        Ok(store) => store,
        Err(msg) => {
            eprintln!("[startup] error: {msg}");
            std::process::exit(1);
        }
    };

    let store = SqliteStore::open(&db_path).expect("failed to open sqlite db");
    let reset = store.reset_stale_running_jobs().unwrap_or(0);
    if reset > 0 {
        eprintln!("[startup] reset {reset} interrupted post-processing job(s)");
    }
    let store = Arc::new(Mutex::new(store));

    let (match_threshold, suggestion_threshold) = speaker_thresholds_from_env();

    // Register asynchronous, idempotent post-processors here.
    let mut registered_processors: Vec<Arc<dyn PostProcessor>> = Vec::new();
    if let Some(model_path) = speaker_model_path_from_env() {
        match WeSpeakerOnnxExtractor::load(&model_path, match_threshold) {
            Ok(extractor) => {
                eprintln!(
                    "[startup] enabled speaker_id post-processor (model={}, match={match_threshold:.2}, suggestion={suggestion_threshold:.2})",
                    model_path.display()
                );
                registered_processors.push(Arc::new(SpeakerIdProcessor::new(
                    Arc::new(extractor),
                    match_threshold,
                    suggestion_threshold,
                )));
            }
            Err(err) => {
                eprintln!("[startup] warning: speaker_id disabled ({err})");
            }
        }
    } else {
        eprintln!(
            "[startup] speaker_id post-processor disabled (set MURMUR_SPEAKER_MODEL or place models/wespeaker_en_voxceleb_CAM++.onnx)"
        );
    }

    runtime.block_on(async move {
        let processors = ProcessorHub::spawn(
            registered_processors,
            store.clone(),
            audio_store.clone(),
        );

        let state = Arc::new(AppState {
            store,
            audio_store,
            processors,
            api_token,
            match_threshold,
            suggestion_threshold,
        });

        let bind_addr = format!("0.0.0.0:{port}");
        let listener = tokio::net::TcpListener::bind(&bind_addr)
            .await
            .unwrap_or_else(|e| panic!("failed to bind {bind_addr}: {e}"));
        eprintln!("[startup] murmur-server listening on http://{bind_addr}");
        axum::serve(listener, api::router(state))
            .await
            .expect("server exited with error");
    });
}
