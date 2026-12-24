# murmur

Always-on Android voice capture with local Mac transcription and speaker identification.

## Overview

`murmur` records speech locally on Android using on-device Voice Activity Detection (VAD) so silence is never stored or uploaded, then syncs speech clips to an authoritative Rust server running on your Mac. The Mac server transcribes speech locally (supporting Catalan, Spanish, and English) and extracts speaker voice embeddings to group unknown speakers (`Unknown #1`, `Unknown #2`) until you label them (e.g., `Alice`). Once labeled, future appearances are recognized automatically or flagged as suggestions (`Alice?`).

## Architecture

- **`crates/core`**: Pure, deterministic domain logic (speaker clustering, cosine-similarity matching, retroactive re-labeling, suggestion thresholds, and 30-day audio retention rules) verified with [`cucumber-rs`](https://github.com/cucumber-rs/cucumber) BDD specs and TDD.
- **`crates/server`**: Authoritative Rust server (`axum` + SQLite) handling clip ingestion, HTTP calls to the stateless audio engine, retention cleanup, and REST APIs.
- **`engine/`**: Stateless Python audio processing engine (`POST /process`, contract in [`docs/engine-contract.md`](docs/engine-contract.md)) performing mandatory within-clip diarization + speaker embeddings (`pyannote/speaker-diarization-3.1`) and Catalan/Spanish ASR (`OpenVoiceOS/stt-ca-es-conformer-transducer-large-onnx` via `onnx-asr`).
- **`android/`**: Kotlin + Jetpack Compose client with a user-togglable always-on `ForegroundService`, local VAD capture, background sync, timeline reader, and speaker labeling UI.

## Development Principles

- **Open source** (MIT License).
- **Authoritative & deterministic Rust server** for all domain rules.
- **BDD specs with `cucumber-rs`** for core behavior.
- **TDD (red/green/refactor)**.
- **GitHub Issues** as the single issue tracker.

## Running the Pilot

### 1. Python Audio Engine (stateless)

Accept the Hugging Face licence for [`pyannote/speaker-diarization-3.1`](https://huggingface.co/pyannote/speaker-diarization-3.1), install `ffmpeg`, and start the local engine (bound strictly to `127.0.0.1`):

```sh
brew install ffmpeg
python3.12 -m venv .venv-engine && source .venv-engine/bin/activate
pip install --upgrade pip
pip install -r engine/requirements.txt

HF_TOKEN=<your-hf-token> \
  uvicorn server:app --app-dir engine --host 127.0.0.1 --port 8090
```

Optional engine env vars:
- `MURMUR_ASR_MODEL`: override the default ONNX ASR model (`OpenVoiceOS/stt-ca-es-conformer-transducer-large-onnx`).
- `MURMUR_DIARIZE_MODEL`: override the default diarization pipeline (`pyannote/speaker-diarization-3.1`).

### 2. Mac Server (Rust)

```sh
MURMUR_API_TOKEN=change-me-secret \
MURMUR_DATA_DIR=./data \
MURMUR_ENGINE_URL=http://127.0.0.1:8090 \
  cargo run -p murmur-server
```

Required:
- `MURMUR_API_TOKEN`: bearer token protecting all `/api/*` endpoints.
- `MURMUR_ENGINE_URL`: URL of the local Python audio engine (e.g. `http://127.0.0.1:8090`). The server refuses to start if unset.

Optional:
- `MURMUR_PORT=8787` (default): TCP port `murmur-server` binds on `0.0.0.0`.
- `MURMUR_DB_PATH`: override the SQLite database file path (defaults to `<MURMUR_DATA_DIR>/murmur.db`).
- `MURMUR_READ_ONLY_AUDIO=1`: disable audio writes/deletes and retention cleanup (recommended when serving a reprocessed DB copy that shares the original audio store).
- `MURMUR_SPEAKER_MATCH_THRESHOLD` / `MURMUR_SPEAKER_SUGGESTION_THRESHOLD`: override cosine-similarity thresholds (default `0.55` / `0.40`).
- `MURMUR_CONVERSATION_GAP_SECS=90` (default): maximum silence gap in seconds between consecutive clips belonging to the same conversation in `GET /api/conversations`.
- `MURMUR_S3_BUCKET` (optional): store retained raw audio clips in an S3-compatible bucket (AWS S3, Cloudflare R2, MinIO) instead of local disk. Also supports `MURMUR_S3_ENDPOINT`, `MURMUR_S3_REGION` (default `us-east-1`), `MURMUR_S3_PREFIX` (default `clips`), and standard `AWS_ACCESS_KEY_ID` / `AWS_SECRET_ACCESS_KEY` env vars (never commit credentials). To test locally with MinIO:

```sh
docker run --rm -p 9000:9000 -p 9001:9001 \
  -e MINIO_ROOT_USER=minioadmin -e MINIO_ROOT_PASSWORD=minioadmin \
  quay.io/minio/minio server /data --console-address ":9001"
```

### HTTP API Highlights

- `POST /api/clips`: accepts WAV, Ogg Opus (`audio/ogg`), or M4A (`audio/mp4`) with optional capture-time metadata headers `x-captured-at-ms`, `x-duration-ms`, `x-mean-rms`, and `x-tz-offset-minutes`.
- `GET /api/timeline`: orders segments newest-first by `captured_at` (falling back to ingestion time for legacy rows) and returns `captured_at`.
- `GET /api/conversations?date=YYYY-MM-DD&tz_offset_minutes=N`: returns conversations for the requested local calendar day with `started_at`, `ended_at`, `participants`, and ordered `segments`.

### Diagnosing Transcription Quality

When 30-day audio retention is enabled, each transcript entry links to its `clip_id` (and can be fetched via `GET /api/clips/{clip_id}/audio`). Compare recent stored transcripts against a stronger model or forced languages (`ca`/`es`) with:

```sh
python3 scripts/eval_clips.py --db ./data/murmur.db --model ./models/ggml-large-v3.bin --langs auto,ca,es --limit 15
```

Pass `--only-stats` to inspect clip durations, RMS/peak levels, and stored transcripts without running Whisper.

To listen to clips in your browser and label them (good / bad with corrected text / noise) into a reusable golden set (`./data/golden_set.jsonl`):

```sh
python3 scripts/review_ui.py --db ./data/murmur.db --golden ./data/golden_set.jsonl --port 8788
```

For an unbiased benchmark golden set (target: **>= 100 clips**, ~10 minutes of audio across `ca`, `es`, `en`, and `mixed`, plus `clean` / `noisy` / `overlap` conditions), run in **blind mode** so the model's stored transcript is hidden and you transcribe strictly what you hear:

```sh
python3 scripts/review_ui.py --blind --db ./data/murmur.db --golden ./data/golden_set.jsonl --port 8788
```

Each speech row requires an explicit `expected_lang` (`ca`, `es`, `en`, or `mixed`), supports an optional `condition` tag (`clean`, `noisy`, `overlap`), and records `blind: true`. Keep `./data/golden_set.jsonl` and all JSONL eval reports out of git (`data/` is git-ignored).

Then benchmark any Whisper model against your golden set with automatic overall, per-language, and per-condition WER scoring:

```sh
python3 scripts/eval_clips.py --golden ./data/golden_set.jsonl --model ./models/ggml-large-v3.bin --langs auto,ca,es
```

The server listens on `0.0.0.0:8787` (override with `MURMUR_PORT`). Expose it over HTTPS (for example, `tailscale serve 8787`) so the bearer token is never sent in cleartext.

### Reprocessing stored clips

`murmur-reprocess` re-runs the current Python engine over all already-stored audio clips in chronological order, writing the new results into a **copy** of the SQLite database. The original database is opened read-only and is never modified, and stored audio files are treated as read-only inputs.

Prerequisites:
- **Retained raw audio** must be available in local disk (`MURMUR_DATA_DIR/clips`) or S3 (`MURMUR_S3_*`). Clips whose audio has expired or been deleted are skipped with a warning.
- **Python engine running**: `uvicorn server:app --app-dir engine --host 127.0.0.1 --port 8090` with `HF_TOKEN` exported.

1. Preview how many clips will be processed and whether any audio is missing (`--dry-run` writes nothing):

```sh
MURMUR_DATA_DIR=./data \
  cargo run --release -p murmur-server --bin murmur-reprocess -- \
  --src-db ./data/murmur.db \
  --dst-db ./data/murmur_reprocessed.db \
  --dry-run
```

2. Run the reprocessing pass into the copy DB (pass `--keep-speakers` to reuse existing labelled speakers, `--limit N` for a quick trial, or `--yes-overwrite` to replace an existing destination copy):

```sh
MURMUR_DATA_DIR=./data \
MURMUR_ENGINE_URL=http://127.0.0.1:8090 \
  cargo run --release -p murmur-server --bin murmur-reprocess -- \
  --src-db ./data/murmur.db \
  --dst-db ./data/murmur_reprocessed.db
```

3. Review the reprocessed copy by starting a second server instance on another port with `MURMUR_READ_ONLY_AUDIO=1` (prevents retention cleanup or writes from touching the shared original audio files) while keeping the original database untouched:

```sh
MURMUR_API_TOKEN=change-me-secret \
MURMUR_DATA_DIR=./data \
MURMUR_DB_PATH=./data/murmur_reprocessed.db \
MURMUR_PORT=8789 \
MURMUR_READ_ONLY_AUDIO=1 \
MURMUR_ENGINE_URL=http://127.0.0.1:8090 \
  cargo run --release -p murmur-server --bin murmur-server
```

### 3. Android Client

1. Open `android/` in Android Studio (or build with Gradle).
2. Install on your Android device and grant Microphone + Notification permissions.
3. Set **Mac server URL** to `https://<your-mac>.ts.net` and **API token** to your `MURMUR_API_TOKEN`.
4. Tap **Start listening** to capture speech in the background (stop anytime from the app or notification), then **Sync** to transcribe and label speakers.
