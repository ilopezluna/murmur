//! Authoritative HTTP server for `murmur`.

pub mod db;
pub mod pipeline;

use axum::{Json, Router, routing::get};
use murmur_core::retention::DEFAULT_RETENTION_DAYS;
use serde::Serialize;

#[derive(Serialize)]
struct HealthResponse {
    status: &'static str,
    default_retention_days: i64,
}

async fn health() -> Json<HealthResponse> {
    Json(HealthResponse {
        status: "ok",
        default_retention_days: DEFAULT_RETENTION_DAYS,
    })
}

pub fn app() -> Router {
    Router::new().route("/health", get(health))
}

#[tokio::main]
async fn main() {
    let listener = tokio::net::TcpListener::bind("0.0.0.0:8787")
        .await
        .expect("failed to bind port 8787");
    axum::serve(listener, app())
        .await
        .expect("server exited with error");
}
