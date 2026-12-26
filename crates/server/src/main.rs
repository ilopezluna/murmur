//! Authoritative HTTP server for `murmur`.

use std::sync::{Arc, Mutex};

use murmur_server::api::{self, AppState};
use murmur_server::config::{
    build_audio_store_from_env, data_dir_from_env, resolve_db_path, resolve_port,
};
use murmur_server::db::SqliteStore;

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

    let state = Arc::new(AppState {
        store: Mutex::new(store),
        audio_store,
        api_token,
    });

    runtime.block_on(async move {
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
