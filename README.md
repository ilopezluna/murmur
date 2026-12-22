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
