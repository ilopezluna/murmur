# Audio Processing Engine Contract

This document defines the stateless boundary between the **audio processing engine** and the **murmur server**. The contract is language- and transport-agnostic so the engine can run in-process (Rust today) or be extracted later into an HTTP service or CLI in any language (Rust, Python, etc.).

## Overview

- **Engine (stateless)**: takes raw audio bytes + per-request options, returns structured transcription, language, speaker-turn, and voice-embedding data. It holds no cross-clip state and knows nothing about SQLite, speaker names, conversations, authentication, or storage.
- **Server (stateful)**: handles everything outside single-clip signal/ML processing: authentication, clip deduplication, concurrency limiting, raw audio storage and retention, cross-clip speaker matching (`SpeakerRegistry`), conversation grouping, language history (to compute `language_hint`), database persistence, and the client HTTP API.

## Input

| Field | Type | Required | Description |
| --- | --- | --- | --- |
| `audio_bytes` | bytes | yes | Raw clip bytes in **WAV** (16 kHz mono), **Ogg Opus**, or **M4A/AAC**. |
| `content_type` | string \| null | no | MIME type hint (e.g. `audio/wav`, `audio/ogg`, `audio/mp4`). Magic bytes take precedence when present. |
| `options.language_hint` | `"ca"` \| `"es"` \| `"en"` \| null | no | Optional ISO-639-1 language hint supplied by the server from recent conversation history. |
| `options.allowed_languages` | string[] | no | Ordered allow-list of ISO-639-1 codes, primary language first. Default: `["ca", "es", "en"]`. |

## Output JSON (`schema_version` = 1)

```json
{
  "schema_version": 1,
  "audio": {
    "duration_secs": 2.5,
    "rms": 0.12,
    "peak": 0.48
  },
  "is_speech": true,
  "turns": [
    {
      "start_secs": 0.0,
      "end_secs": 2.5,
      "speaker_local": "SPEAKER_00",
      "text": "Example synthetic sentence.",
      "language": "en",
      "language_probability": 0.95,
      "embedding": [0.1, 0.2, 0.3]
    }
  ]
}
```

### Field semantics & invariants

- `schema_version`: integer, currently `1`.
- `audio`:
  - `duration_secs` (`f32`): decoded clip duration in seconds (16 kHz mono).
  - `rms` (`f32`): whole-clip root-mean-square amplitude over normalized `[-1.0, 1.0]` samples.
  - `peak` (`f32`): maximum absolute sample amplitude in `[0.0, 1.0]`.
- `is_speech` (`bool`): `false` when the clip is treated as silence (current rule: empty audio or whole-clip `rms < 0.002`).
- `turns` (array):
  - When `is_speech` is `false`, `turns` MUST be empty (`[]`).
  - Turns are ordered by `start_secs` ascending.
  - `start_secs`, `end_secs` (`f32`): non-overlapping offsets in seconds inside the clip (`0.0 <= start_secs < end_secs <= duration_secs`).
  - `speaker_local` (`string`): clip-local speaker label (e.g. `"SPEAKER_00"`, `"SPEAKER_01"`). Only meaningful within this clip; never a persisted speaker name.
  - `text` (`string`): trimmed transcript text for the turn. Turns whose transcription yields empty/whitespace-only text are omitted.
  - `language` (`"ca"` | `"es"` | `"en"` | `null`): resolved ISO-639-1 language code for the turn, or `null` if the active backend does not report language.
  - `language_probability` (`f32` | `null`): confidence in `[0.0, 1.0]` for the detected language when reported by the backend, otherwise `null`.
  - `embedding` (`f32[]` | `null`): fixed-dimension voice embedding for this turn, or `null` if unavailable.
- **Diarization rules**:
  - Overlapping diarized turns are resolved in favor of the longer turn.
  - Turns shorter than the minimum turn duration (`0.5` s) are dropped.
  - When no diarizer is configured, there is a single turn covering the whole clip (`start_secs = 0.0`, `end_secs = audio.duration_secs`, `speaker_local = "SPEAKER_00"`), unless transcription yields empty text.
- **Errors**:
  - Decode failures, unsupported formats, ASR errors, diarization errors, and embedding errors MUST be returned as an error value (never as an empty `is_speech: false` / `turns: []` success).

## Responsibilities

| Concern | Engine (stateless) | Server (stateful) |
| --- | --- | --- |
| Audio decoding (WAV / Ogg Opus / M4A -> 16 kHz mono PCM) | Yes | No (validates upload format upfront) |
| Audio metrics (`duration_secs`, `rms`, `peak`) | Yes | No (consumes `audio` metadata) |
| Whole-clip VAD (`is_speech`) | Yes | No |
| Within-clip diarization & overlap/min-length filtering | Yes | No |
| Speech-to-text transcription | Yes | No |
| Per-clip language detection & hint application | Yes | No |
| Cross-clip language history (`language_hint` selection) | No | Yes |
| Per-turn voice embedding extraction | Yes | No |
| Cross-clip speaker matching, clustering & labeling (`SpeakerRegistry`) | No | Yes |
| Conversation grouping | No | Yes |
| Authentication, deduplication, concurrency limits | No | Yes |
| Raw audio storage & retention cleanup | No | Yes |
| SQLite persistence & HTTP API for clients | No | Yes |

## Non-goals

- No speaker names, display labels, or cross-clip speaker identity.
- No persistence, database access, or audio file storage/retention.
- No authentication, authorization, or rate/concurrency limiting.
- No conversation grouping or timeline queries.
- No coupling to a specific transport (HTTP vs CLI vs in-process) or implementation language.

## Known deviations

- **Non-sidecar transcribers (`whisper-cli`, `whisper-server`)**: These legacy backends currently enforce `allowed_languages` (retrying with the primary language on drift) but do not yet consume `language_hint` or report `language` / `language_probability` in their `Transcriber` implementation; they return `language: null` and `language_probability: null`, preserving existing behaviour.
- **Turn-to-turn hint propagation within a single diarized clip**: Inside `InProcessEngine`, when a single clip is split into multiple diarized turns, the resolved language of turn `i` is passed as the `language_hint` for turn `i + 1` within the same `process` call (with no state retained across calls). This preserves exact pre-refactor behaviour for multi-turn clips while keeping the engine stateless across clips.
- **Empty-text turns and language history**: Turns whose transcription is empty/whitespace-only are omitted from `turns` per the contract, so they do not refresh the server's `last_language` history.
- **Turns with `embedding: null`**: While the v1 contract permits `embedding: null` when an embedder is unavailable, the current server's `SpeakerRegistry` requires a non-empty embedding per stored segment and returns an error if a turn has `embedding: null` (all `InProcessEngine` embedders currently return a non-empty vector).
