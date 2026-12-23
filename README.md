# murmur

Always-on Android voice capture with local Mac transcription and speaker identification.

## Overview

`murmur` records speech locally on Android using on-device Voice Activity Detection (VAD) so silence is never stored or uploaded, then syncs speech clips to an authoritative Rust server running on your Mac. The Mac server transcribes speech locally (supporting Catalan, Spanish, and English) and extracts speaker voice embeddings to group unknown speakers (`Unknown #1`, `Unknown #2`) until you label them (e.g., `Daniela`). Once labeled, future appearances are recognized automatically or flagged as suggestions (`Daniela?`).

## Architecture

- **`crates/core`**: Pure, deterministic domain logic (speaker clustering, cosine-similarity matching, retroactive re-labeling, suggestion thresholds, and 30-day audio retention rules) verified with [`cucumber-rs`](https://github.com/cucumber-rs/cucumber) BDD specs and TDD.
- **`crates/server`**: Authoritative Rust server (`axum` + SQLite) handling clip ingestion, transcription/embedding traits, retention cleanup, and REST APIs.
- **`android/`**: Kotlin + Jetpack Compose client with a user-togglable always-on `ForegroundService`, local VAD capture, background sync, timeline reader, and speaker labeling UI.

## Development Principles

- **Open source** (MIT License).
- **Authoritative & deterministic Rust server** for all domain rules.
- **BDD specs with `cucumber-rs`** for core behavior.
- **TDD (red/green/refactor)**.
- **GitHub Issues** as the single issue tracker.

## Running the Pilot

### 1. Mac Server

```sh
brew install whisper-cpp ffmpeg
mkdir -p models
curl -L -o models/ggml-large-v3-turbo.bin \
  https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-large-v3-turbo.bin
curl -L -o models/wespeaker_en_voxceleb_CAM++.onnx \
  https://huggingface.co/Wespeaker/wespeaker-voxceleb-campplus/resolve/main/voxceleb_CAM%2B%2B.onnx

MURMUR_API_TOKEN=change-me-secret \
MURMUR_DATA_DIR=./data \
MURMUR_WHISPER_MODEL=./models/ggml-large-v3-turbo.bin \
MURMUR_SPEAKER_MODEL=./models/wespeaker_en_voxceleb_CAM++.onnx \
  cargo run -p murmur-server
```

Required:
- `MURMUR_API_TOKEN`: bearer token protecting all `/api/*` endpoints.
- `MURMUR_SPEAKER_MODEL=./models/wespeaker_en_voxceleb_CAM++.onnx`: required path to a local ONNX speaker embedding model (download `wespeaker_en_voxceleb_CAM++.onnx` from `https://huggingface.co/Wespeaker/wespeaker-voxceleb-campplus/resolve/main/voxceleb_CAM%2B%2B.onnx`). The server refuses to start if unset or if the file does not exist.

Optional:
- `MURMUR_SPEAKER_MATCH_THRESHOLD` / `MURMUR_SPEAKER_SUGGESTION_THRESHOLD`: override cosine-similarity thresholds (default `0.55` / `0.40`).
- `MURMUR_ASR_URL=http://127.0.0.1:8090`: sends clips to the local Python `faster-whisper` ASR sidecar (takes priority over `MURMUR_WHISPER_SERVER_URL` and `MURMUR_WHISPER_MODEL`; when unset, the existing `whisper-server` / `whisper-cli` paths remain active).
- `MURMUR_WHISPER_SERVER_URL=http://127.0.0.1:8080`: sends clips to a persistent `whisper-server` daemon (keeps the model loaded in RAM/Metal for sub-second transcription instead of reloading `whisper-cli` per clip). Start it with `whisper-server -m ./models/ggml-large-v3-turbo.bin --port 8080 -bs 5`.

#### Optional: Python ASR Sidecar (`faster-whisper`)

Run the local sidecar (bound strictly to `127.0.0.1`) to use any `faster-whisper` / CTranslate2 model:

```sh
python3 -m venv .venv-sidecar && source .venv-sidecar/bin/activate
pip install -r sidecar/requirements.txt
MURMUR_ASR_MODEL=Systran/faster-whisper-large-v3-turbo \
  uvicorn asr_server:app --app-dir sidecar --host 127.0.0.1 --port 8090
```

Then start `murmur-server` with `MURMUR_ASR_URL=http://127.0.0.1:8090`.

To also enable within-clip speaker diarization (`POST /diarize`), accept the Hugging Face licence for `pyannote/speaker-diarization-community-1` (or `pyannote/speaker-diarization-3.1`), export `HF_TOKEN=<your-token>` (never commit tokens) when starting the sidecar, and start `murmur-server` with `MURMUR_DIARIZE_URL=http://127.0.0.1:8090`. When `MURMUR_DIARIZE_URL` is unset, a no-op diarizer keeps the existing whole-clip behavior.
- `MURMUR_WHISPER_LANGUAGES=ca,es,en` (default): restricts auto-detected languages to this allow-list (re-transcribing with the first/primary language if `-l auto` drifts outside it). Set a single code (e.g. `ca`) to force that language directly.
- `MURMUR_WHISPER_PROMPT`: optional initial vocabulary/orthography prompt passed to Whisper.
- `MURMUR_VAD_MODEL=./models/ggml-silero-v6.2.0.bin`: enables `whisper-cli`'s built-in Silero VAD (`--vad`).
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

The server listens on `0.0.0.0:8787`. Expose it over HTTPS (for example, `tailscale serve 8787`) so the bearer token is never sent in cleartext.

### 2. Android Client

1. Open `android/` in Android Studio (or build with Gradle).
2. Install on your Android device and grant Microphone + Notification permissions.
3. Set **Mac server URL** to `https://<your-mac>.ts.net` and **API token** to your `MURMUR_API_TOKEN`.
4. Tap **Start listening** to capture speech in the background (stop anytime from the app or notification), then **Sync** to transcribe and label speakers.
