//! Authoritative HTTP server for `murmur`.

use std::sync::{Arc, Mutex};
use std::time::Duration;

use chrono::Utc;
use murmur_core::conversation::DEFAULT_CONVERSATION_GAP_SECS;
use murmur_server::api::{self, AppState};
use murmur_server::config::{
    allowed_languages_from_env, build_audio_store_from_env, build_engine_from_env,
    data_dir_from_env, read_only_audio_from_env, resolve_db_path, resolve_port,
    speaker_thresholds_from_env,
};
use murmur_server::db::SqliteStore;
use murmur_server::storage::{AudioStore, ReadOnlyAudioStore};
use tokio::sync::Semaphore;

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

    let allowed_languages = allowed_languages_from_env();

    // Build engine (including reqwest::blocking::Client) outside the Tokio runtime so
    // its internal runtime never panics on construction or drop.
    let engine = match build_engine_from_env(&allowed_languages) {
        Ok(engine) => engine,
        Err(msg) => {
            eprintln!("[startup] error: {msg}");
            std::process::exit(1);
        }
    };

    let (match_threshold, suggestion_threshold) = speaker_thresholds_from_env();
    eprintln!(
        "[startup] speaker thresholds: match={match_threshold:.2} suggestion={suggestion_threshold:.2}"
    );

    let runtime = tokio::runtime::Runtime::new().expect("failed to create tokio runtime");

    let read_only_audio = read_only_audio_from_env();
    let audio_store = match build_audio_store_from_env(&data_dir, runtime.handle().clone()) {
        Ok(store) if read_only_audio => {
            eprintln!(
                "[startup] read-only audio mode enabled (MURMUR_READ_ONLY_AUDIO): retention cleanup and audio writes/deletes disabled"
            );
            Arc::new(ReadOnlyAudioStore::new(store)) as Arc<dyn AudioStore>
        }
        Ok(store) => store,
        Err(msg) => {
            eprintln!("[startup] error: {msg}");
            std::process::exit(1);
        }
    };

    let mut store = SqliteStore::open(&db_path).expect("failed to open sqlite db");
    if !read_only_audio
        && let Err(err) = store.run_retention_cleanup_with_store(Utc::now(), audio_store.as_ref())
    {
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

    let state = Arc::new(AppState {
        store: Mutex::new(store),
        registry: Mutex::new(registry),
        engine,
        extraction_semaphore: Arc::new(Semaphore::new(1)),
        audio_store,
        api_token,
        conversation_gap_secs,
        allowed_languages,
        last_language: Mutex::new(None),
    });

    runtime.block_on(async move {
        if !read_only_audio {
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
                                    eprintln!(
                                        "warning: failed to confirm deletion of {id}: {err}"
                                    );
                                }
                            }
                        }
                    })
                    .await;
                }
            });
        }

        let bind_addr = format!("0.0.0.0:{port}");
        let listener = tokio::net::TcpListener::bind(&bind_addr)
            .await
            .unwrap_or_else(|e| panic!("failed to bind {bind_addr}: {e}"));
        axum::serve(listener, api::router(state))
            .await
            .expect("server exited with error");
    });
}
