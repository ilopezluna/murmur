# murmur

Always-on Android voice capture with reliable raw audio ingestion, asynchronous post-processing (speaker identification), and a decoupled web UI.

## Architecture

- **`crates/core`**: Pure, deterministic domain logic (clip validation, audio format detection, local-day UTC bounds, HTTP `Range` parsing, speaker voiceprint clustering, sliding-window separation, auto-labeling) verified with [`cucumber-rs`](https://github.com/cucumber-rs/cucumber) BDD specs.
- **`crates/server`**: Authoritative Rust server (`axum` + SQLite + pluggable `LocalDiskStore` / `S3Store`):
  - Pure ingestion on `POST /api/clips` (never blocks or discards audio).
  - Extensible parallel, idempotent `PostProcessor` framework backed by `clip_jobs`.
  - Built-in `speaker_id` post-processor (100% Rust + WeSpeaker CAM++ ONNX + sliding windows).
  - Serves the static web UI at `/`.
- **`web/`**: Zero-build vanilla HTML/CSS/JS frontend talking strictly to `/api/*` via `Authorization: Bearer` (browse by day, stream `<audio>`, label/merge speakers, reassign clips, delete clips).
- **`android/`**: Minimal Kotlin + Jetpack Compose recorder (`ForegroundService` + Silero VAD + decoupled Opus encoder thread + offline queue + background sync).

## Running the Server

```sh
MURMUR_API_TOKEN=change-me-secret \
MURMUR_DATA_DIR=./data \
  cargo run --release -p murmur-server
```

Required:
- `MURMUR_API_TOKEN`: bearer token protecting all `/api/*` endpoints.

Optional:
- `MURMUR_PORT=8787` (default): TCP port `murmur-server` binds on `0.0.0.0`.
- `MURMUR_DATA_DIR=./data` (default): directory for SQLite DB and local clips.
- `MURMUR_DB_PATH`: override SQLite database file path.
- `MURMUR_SPEAKER_MODEL`: path to `wespeaker_en_voxceleb_CAM++.onnx` (auto-detected at `models/wespeaker_en_voxceleb_CAM++.onnx` if present; if absent, the server runs in ingest-only mode). Requires `ffmpeg` on `PATH` for decoding Opus/M4A clips.
- `MURMUR_SPEAKER_MATCH_THRESHOLD=0.55` / `MURMUR_SPEAKER_SUGGESTION_THRESHOLD=0.40`.
- `MURMUR_S3_BUCKET`: store raw audio clips in an S3-compatible bucket instead of local disk (`MURMUR_S3_ENDPOINT`, `MURMUR_S3_REGION`, `MURMUR_S3_PREFIX`, `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`).

Expose the server over HTTPS (for example, `tailscale serve 8787`), then open `https://<your-mac>.ts.net` in any browser to listen and label speakers.

## HTTP API

- `GET /` — static web UI.
- `GET /health` — health check.
- `POST /api/clips` — upload raw audio (`audio/ogg`, `audio/wav`, `audio/mp4`) with optional capture metadata headers. Returns `201 Created` (or `409 Conflict` for duplicate `x-clip-id`).
- `GET /api/clips?date=YYYY-MM-DD&tz_offset_minutes=N` — list clips for the local day with detected `participants`.
- `GET /api/clips/{clip_id}/audio` — stream stored audio with `Accept-Ranges: bytes` and `HTTP Range` (`206` / `416`).
- `DELETE /api/clips/{clip_id}` — delete a clip from storage and SQLite (`204 No Content`).
- `GET /api/speakers` — list labeled speakers.
- `POST /api/speakers/{speaker_id}/label` (`{"name": "Alice"}`) — label or merge a speaker cluster retroactively (`204 No Content`).
- `PUT /api/clips/{clip_id}/participants/{participant_id}` (`{"name": "Bob"}`) — reassign a single clip participant (`204 No Content`).
