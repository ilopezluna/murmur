# murmur

Always-on Android voice capture with reliable raw audio ingestion and playback.

## Overview

`murmur` records speech locally on Android using on-device Silero Voice Activity Detection (VAD) with decoupled encoding so microphone reads are never blocked, and uploads every captured clip to an authoritative Rust server. The server persists raw audio permanently to local disk or S3-compatible storage alongside capture metadata in SQLite, and serves audio back over HTTP with `Range` support for playback in the app.

Future async pipelines (voice recognition, speaker labeling, transcription) can process stored clips independently without risking data loss during capture or upload.

## Architecture

- **`crates/core`**: Pure, deterministic domain logic (clip ID validation, audio format detection, local-day UTC bounds, HTTP `Range` parsing) verified with [`cucumber-rs`](https://github.com/cucumber-rs/cucumber) BDD specs.
- **`crates/server`**: Authoritative Rust server (`axum` + SQLite + pluggable `LocalDiskStore` / `S3Store`) for audio ingestion, daily listing, `HTTP Range` streaming, and manual deletion.
- **`android/`**: Kotlin + Jetpack Compose client with a user-togglable `ForegroundService`, local Silero VAD capture with async Opus encoding, background sync with backoff, daily clip list, streaming playback (Play/Pause/seek), and manual delete.

## Running the Server

```sh
MURMUR_API_TOKEN=change-me-secret \
MURMUR_DATA_DIR=./data \
  cargo run -p murmur-server
```

Required:
- `MURMUR_API_TOKEN`: bearer token protecting all `/api/*` endpoints.

Optional:
- `MURMUR_PORT=8787` (default): TCP port `murmur-server` binds on `0.0.0.0`.
- `MURMUR_DATA_DIR=./data` (default): directory for SQLite DB and local clips.
- `MURMUR_DB_PATH`: override SQLite database file path.
- `MURMUR_S3_BUCKET`: store raw audio clips in an S3-compatible bucket (AWS S3, Cloudflare R2, MinIO) instead of local disk. Supports `MURMUR_S3_ENDPOINT`, `MURMUR_S3_REGION` (default `us-east-1`), `MURMUR_S3_PREFIX` (default `clips`), and `AWS_ACCESS_KEY_ID` / `AWS_SECRET_ACCESS_KEY`.

Expose the server over HTTPS (for example, `tailscale serve 8787`) so the bearer token is never sent in cleartext.

## HTTP API

- `GET /health` — health check.
- `POST /api/clips` — upload raw audio (`audio/ogg`, `audio/wav`, `audio/mp4`) with optional metadata headers (`x-clip-id`, `x-captured-at-ms`, `x-duration-ms`, `x-mean-rms`, `x-tz-offset-minutes`). Returns `201 Created` with stored metadata, or `409 Conflict` for duplicate `x-clip-id`.
- `GET /api/clips?date=YYYY-MM-DD&tz_offset_minutes=N` — list clips for the requested local day in chronological order.
- `GET /api/clips/{clip_id}/audio` — stream stored audio with `Accept-Ranges: bytes` and `HTTP Range` (`206 Partial Content` / `416 Range Not Satisfiable`).
- `DELETE /api/clips/{clip_id}` — permanently delete a clip from storage and SQLite (`204 No Content`).

## Android Client

1. Open `android/` in Android Studio (or build with `gradle testDebugUnitTest assembleDebug`).
2. Install on your Android device and grant Microphone + Notification permissions.
3. In **Settings**, set **Server URL** (`https://<your-mac>.ts.net`) and **API token**, then tap **Start listening**.
4. In **Clips**, browse recordings by day, stream with Play/Pause/seek, or delete clips manually.
