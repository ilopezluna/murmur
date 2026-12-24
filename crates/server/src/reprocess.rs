//! Reprocesses stored audio clips through the current engine into a copy of the SQLite database.

use std::collections::HashSet;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;

use murmur_core::language::PreviousLanguage;
use thiserror::Error;

use crate::api::{
    backfill_capture_meta, compute_language_hint, turns_to_batch, update_last_language,
};
use crate::db::SqliteStore;
use crate::engine::{Engine, EngineInput, EngineOptions};
use crate::storage::{AudioStore, StorageError};

pub const USAGE: &str = "\
Usage: murmur-reprocess --src-db <PATH> --dst-db <PATH> [OPTIONS]

Options:
  --src-db <PATH>     Source SQLite database (opened read-only, never modified)
  --dst-db <PATH>     Destination SQLite database copy
  --keep-speakers     Keep labelled speakers and centroids from the source DB
  --limit <N>         Process only the first N clips in chronological order
  --dry-run           Report clips to process and missing audio without writing anything
  --yes-overwrite     Allow replacing an existing --dst-db file
  -h, --help          Show this help message";

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReprocessConfig {
    pub src_db: PathBuf,
    pub dst_db: PathBuf,
    pub keep_speakers: bool,
    pub limit: Option<usize>,
    pub dry_run: bool,
    pub yes_overwrite: bool,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ReprocessSummary {
    pub total_clips: usize,
    pub processed: usize,
    pub skipped_missing_audio: usize,
    pub failed: usize,
    pub total_turns: usize,
    pub multi_speaker_clips: usize,
    pub clusters_created: usize,
}

#[derive(Debug, Error)]
pub enum ReprocessError {
    #[error("invalid arguments: {0}")]
    InvalidArgs(String),
    #[error("source database not found: {0}")]
    SourceNotFound(PathBuf),
    #[error("destination database resolves to the same file as source database")]
    SameSourceAndDest,
    #[error("destination database already exists (pass --yes-overwrite to replace it): {0}")]
    DestAlreadyExists(PathBuf),
    #[error("database error: {0}")]
    Db(#[from] crate::db::DbError),
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
}

pub fn parse_cli_args<I, S>(args: I) -> Result<Option<ReprocessConfig>, ReprocessError>
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
{
    let mut iter = args.into_iter();
    let _program = iter.next();

    let mut src_db: Option<PathBuf> = None;
    let mut dst_db: Option<PathBuf> = None;
    let mut keep_speakers = false;
    let mut limit: Option<usize> = None;
    let mut dry_run = false;
    let mut yes_overwrite = false;

    while let Some(arg) = iter.next() {
        match arg.as_ref() {
            "-h" | "--help" => return Ok(None),
            "--src-db" => {
                let val = iter.next().ok_or_else(|| {
                    ReprocessError::InvalidArgs("--src-db requires a path".into())
                })?;
                src_db = Some(PathBuf::from(val.as_ref()));
            }
            "--dst-db" => {
                let val = iter.next().ok_or_else(|| {
                    ReprocessError::InvalidArgs("--dst-db requires a path".into())
                })?;
                dst_db = Some(PathBuf::from(val.as_ref()));
            }
            "--keep-speakers" => keep_speakers = true,
            "--dry-run" => dry_run = true,
            "--yes-overwrite" => yes_overwrite = true,
            "--limit" => {
                let val = iter.next().ok_or_else(|| {
                    ReprocessError::InvalidArgs("--limit requires a number".into())
                })?;
                let n = val.as_ref().parse::<usize>().map_err(|_| {
                    ReprocessError::InvalidArgs(format!(
                        "invalid --limit value: `{}`",
                        val.as_ref()
                    ))
                })?;
                limit = Some(n);
            }
            other => {
                return Err(ReprocessError::InvalidArgs(format!(
                    "unknown argument: `{other}`"
                )));
            }
        }
    }

    let src_db =
        src_db.ok_or_else(|| ReprocessError::InvalidArgs("--src-db is required".into()))?;
    let dst_db =
        dst_db.ok_or_else(|| ReprocessError::InvalidArgs("--dst-db is required".into()))?;

    Ok(Some(ReprocessConfig {
        src_db,
        dst_db,
        keep_speakers,
        limit,
        dry_run,
        yes_overwrite,
    }))
}

fn canonicalize_target(path: &Path) -> Result<PathBuf, std::io::Error> {
    if path.exists() {
        return std::fs::canonicalize(path);
    }
    let parent = match path.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => Path::new("."),
    };
    let file_name = path.file_name().unwrap_or_default();
    if parent.exists() {
        Ok(std::fs::canonicalize(parent)?.join(file_name))
    } else {
        Ok(path.to_path_buf())
    }
}

fn short_clip_id(clip_id: &str) -> &str {
    const MAX_CHARS: usize = 16;
    match clip_id.char_indices().nth(MAX_CHARS) {
        Some((idx, _)) => &clip_id[..idx],
        None => clip_id,
    }
}

fn remove_db_and_sidecars(path: &Path) -> Result<(), std::io::Error> {
    if path.exists() {
        std::fs::remove_file(path)?;
    }
    for suffix in ["-wal", "-shm"] {
        let mut sidecar = path.as_os_str().to_os_string();
        sidecar.push(suffix);
        let sidecar_path = PathBuf::from(sidecar);
        if sidecar_path.exists() {
            std::fs::remove_file(sidecar_path)?;
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn run_reprocess(
    cfg: &ReprocessConfig,
    engine: &dyn Engine,
    audio_store: &dyn AudioStore,
    allowed_languages: &[String],
    match_threshold: f32,
    suggestion_threshold: f32,
    progress_out: &mut dyn Write,
) -> Result<ReprocessSummary, ReprocessError> {
    if !cfg.src_db.is_file() {
        return Err(ReprocessError::SourceNotFound(cfg.src_db.clone()));
    }

    let src_canon = std::fs::canonicalize(&cfg.src_db)?;
    let dst_canon = canonicalize_target(&cfg.dst_db)?;
    if src_canon == dst_canon {
        return Err(ReprocessError::SameSourceAndDest);
    }

    if cfg.dry_run {
        let src_store = SqliteStore::open_readonly(&cfg.src_db)?;
        let mut clips = src_store.list_stored_clips_chronological()?;
        if let Some(limit) = cfg.limit {
            clips.truncate(limit);
        }

        let mut summary = ReprocessSummary {
            total_clips: clips.len(),
            ..Default::default()
        };
        for clip in &clips {
            match audio_store.get(&clip.id, Some(&clip.file_path)) {
                Ok(_) => summary.processed += 1,
                Err(StorageError::NotFound(_)) => summary.skipped_missing_audio += 1,
                Err(StorageError::Backend(_)) => summary.failed += 1,
            }
        }
        writeln!(
            progress_out,
            "dry-run: clips_total={} would_process={} missing_audio={} read_errors={}",
            summary.total_clips, summary.processed, summary.skipped_missing_audio, summary.failed,
        )?;
        return Ok(summary);
    }

    if cfg.dst_db.exists() {
        if !cfg.yes_overwrite {
            return Err(ReprocessError::DestAlreadyExists(cfg.dst_db.clone()));
        }
        remove_db_and_sidecars(&cfg.dst_db)?;
    }

    if let Some(parent) = cfg.dst_db.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent)?;
    }

    SqliteStore::copy_readonly_to(&cfg.src_db, &cfg.dst_db)?;

    let mut dst_store = SqliteStore::open(&cfg.dst_db)?;
    dst_store.reset_for_reprocess(cfg.keep_speakers)?;

    let mut registry =
        dst_store.load_registry_with_thresholds(match_threshold, suggestion_threshold)?;
    let initial_clusters = registry.clusters().len();

    let mut clips = dst_store.list_stored_clips_chronological()?;
    if let Some(limit) = cfg.limit {
        clips.truncate(limit);
    }

    let mut summary = ReprocessSummary {
        total_clips: clips.len(),
        ..Default::default()
    };
    let mut last_language: Option<PreviousLanguage> = None;

    for (idx, mut clip) in clips.into_iter().enumerate() {
        let i = idx + 1;
        let total = summary.total_clips;
        let short_id = short_clip_id(&clip.id);
        let started = Instant::now();

        let stored = match audio_store.get(&clip.id, Some(&clip.file_path)) {
            Ok(stored) => stored,
            Err(StorageError::NotFound(_)) => {
                writeln!(
                    progress_out,
                    "[{i}/{total}] clip={short_id} warning: skipped (missing audio)"
                )?;
                summary.skipped_missing_audio += 1;
                continue;
            }
            Err(StorageError::Backend(_)) => {
                writeln!(
                    progress_out,
                    "[{i}/{total}] clip={short_id} error: failed to read stored audio"
                )?;
                summary.failed += 1;
                continue;
            }
        };

        let clip_time = clip.capture_meta.captured_at.unwrap_or(clip.recorded_at);
        let language_hint =
            compute_language_hint(last_language.as_ref(), clip_time, allowed_languages);

        let output = match engine.process(EngineInput {
            audio_bytes: stored.bytes,
            content_type: Some(stored.content_type),
            options: EngineOptions {
                language_hint,
                allowed_languages: allowed_languages.to_vec(),
            },
        }) {
            Ok(out) => out,
            Err(err) => {
                writeln!(
                    progress_out,
                    "[{i}/{total}] clip={short_id} error: engine failed ({err})"
                )?;
                summary.failed += 1;
                continue;
            }
        };

        update_last_language(&mut last_language, &output, clip_time);
        backfill_capture_meta(&mut clip.capture_meta, &output.audio);

        let duration_secs = output.audio.duration_secs;
        let turns_count = output.turns.len();
        let speakers_in_clip = output
            .turns
            .iter()
            .map(|t| t.speaker_local.as_str())
            .collect::<HashSet<_>>()
            .len();

        if output.is_speech && !output.turns.is_empty() {
            let (items, offsets, languages) = turns_to_batch(output.turns);
            if let Err(err) = dst_store.record_reprocessed_clip(
                &mut registry,
                &clip.id,
                &items,
                &offsets,
                &languages,
                clip.recorded_at,
                &clip.capture_meta,
            ) {
                writeln!(
                    progress_out,
                    "[{i}/{total}] clip={short_id} error: db write failed ({err})"
                )?;
                summary.failed += 1;
                continue;
            }
        }

        summary.processed += 1;
        summary.total_turns += turns_count;
        if speakers_in_clip >= 2 {
            summary.multi_speaker_clips += 1;
        }

        let elapsed_ms = started.elapsed().as_millis();
        writeln!(
            progress_out,
            "[{i}/{total}] clip={short_id} duration={duration_secs:.2}s turns={turns_count} speakers_in_clip={speakers_in_clip} elapsed_ms={elapsed_ms}"
        )?;
    }

    summary.clusters_created = registry.clusters().len().saturating_sub(initial_clusters);
    writeln!(
        progress_out,
        "summary: clips_total={} processed={} skipped_missing={} failed={} total_turns={} multi_speaker_clips={} clusters_created={}",
        summary.total_clips,
        summary.processed,
        summary.skipped_missing_audio,
        summary.failed,
        summary.total_turns,
        summary.multi_speaker_clips,
        summary.clusters_created,
    )?;

    Ok(summary)
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::sync::{Arc, Mutex};

    use axum::body::Body;
    use axum::http::{Request, StatusCode};
    use chrono::{DateTime, Duration, TimeZone, Utc};
    use murmur_core::conversation::DEFAULT_CONVERSATION_GAP_SECS;
    use murmur_core::speaker::{DEFAULT_MATCH_THRESHOLD, DEFAULT_SUGGESTION_THRESHOLD};
    use tokio::sync::Semaphore;
    use tower::ServiceExt;

    use super::*;
    use crate::api::{self, AppState};
    use crate::db::{ClipCaptureMetadata, SqliteStore};
    use crate::engine::{
        AudioInfo, ENGINE_SCHEMA_VERSION, EngineInput, EngineOutput, FakeEngine, Turn,
    };
    use crate::pipeline::{PipelineError, TARGET_SAMPLE_RATE};
    use crate::storage::{StorageError, StoredAudio};

    struct InMemoryAudioStore {
        files: Mutex<HashMap<String, StoredAudio>>,
    }

    impl InMemoryAudioStore {
        fn new(entries: Vec<(&str, Vec<u8>, &str)>) -> Self {
            let mut map = HashMap::new();
            for (id, bytes, ct) in entries {
                map.insert(
                    id.to_string(),
                    StoredAudio {
                        bytes,
                        content_type: ct.to_string(),
                    },
                );
            }
            Self {
                files: Mutex::new(map),
            }
        }
    }

    impl AudioStore for InMemoryAudioStore {
        fn put(
            &self,
            _clip_id: &str,
            _bytes: &[u8],
            _content_type: &str,
        ) -> Result<String, StorageError> {
            panic!("reprocess must never call AudioStore::put");
        }

        fn get(
            &self,
            clip_id: &str,
            _stored_key: Option<&str>,
        ) -> Result<StoredAudio, StorageError> {
            self.files
                .lock()
                .unwrap()
                .get(clip_id)
                .cloned()
                .ok_or_else(|| StorageError::NotFound(clip_id.to_string()))
        }

        fn delete(&self, _clip_id: &str, _stored_key: Option<&str>) -> Result<(), StorageError> {
            panic!("reprocess must never call AudioStore::delete");
        }
    }

    struct ScriptedEngine {
        responses: Mutex<Vec<Result<EngineOutput, PipelineError>>>,
        seen_inputs: Mutex<Vec<(Vec<u8>, Option<String>)>>,
    }

    impl ScriptedEngine {
        fn new(responses: Vec<Result<EngineOutput, PipelineError>>) -> Self {
            Self {
                responses: Mutex::new(responses),
                seen_inputs: Mutex::new(Vec::new()),
            }
        }

        fn seen(&self) -> Vec<(Vec<u8>, Option<String>)> {
            self.seen_inputs.lock().unwrap().clone()
        }
    }

    impl Engine for ScriptedEngine {
        fn process(&self, input: EngineInput) -> Result<EngineOutput, PipelineError> {
            self.seen_inputs
                .lock()
                .unwrap()
                .push((input.audio_bytes, input.options.language_hint));
            let mut guard = self.responses.lock().unwrap();
            assert!(!guard.is_empty(), "ScriptedEngine ran out of responses");
            guard.remove(0)
        }
    }

    fn make_wav_bytes() -> Vec<u8> {
        let mut buf = std::io::Cursor::new(Vec::new());
        let spec = hound::WavSpec {
            channels: 1,
            sample_rate: TARGET_SAMPLE_RATE,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        };
        {
            let mut writer = hound::WavWriter::new(&mut buf, spec).unwrap();
            for i in 0..8_000 {
                let t = i as f32 / TARGET_SAMPLE_RATE as f32;
                let s = (0.25 * (2.0 * std::f32::consts::PI * 330.0 * t).sin() * i16::MAX as f32)
                    as i16;
                writer.write_sample(s).unwrap();
            }
            writer.finalize().unwrap();
        }
        buf.into_inner()
    }

    fn sample_output(text: &str, lang: &str, emb: Vec<f32>) -> EngineOutput {
        EngineOutput {
            schema_version: ENGINE_SCHEMA_VERSION,
            audio: AudioInfo {
                duration_secs: 2.0,
                rms: 0.1,
                peak: 0.4,
            },
            is_speech: true,
            turns: vec![Turn {
                start_secs: 0.0,
                end_secs: 2.0,
                speaker_local: "SPEAKER_00".to_string(),
                text: text.to_string(),
                language: Some(lang.to_string()),
                language_probability: Some(0.95),
                embedding: emb,
            }],
        }
    }

    fn seed_clip(
        store: &mut SqliteStore,
        registry: &mut murmur_core::speaker::SpeakerRegistry,
        clip_id: &str,
        file_path: &str,
        recorded_at: DateTime<Utc>,
        captured_at: Option<DateTime<Utc>>,
    ) {
        let meta = ClipCaptureMetadata {
            captured_at,
            duration_ms: Some(2000),
            mean_rms: Some(0.1),
            tz_offset_minutes: Some(0),
        };
        store
            .record_clip_batch_full(
                registry,
                Some(clip_id),
                Some((clip_id, file_path)),
                &[("old transcript".to_string(), vec![1.0, 0.0, 0.0])],
                &[(Some(0.0), Some(2.0))],
                &[Some("en".to_string())],
                recorded_at,
                &meta,
            )
            .unwrap();
    }

    #[test]
    fn parse_cli_args_parses_all_flags_and_rejects_missing_required() {
        let cfg = parse_cli_args([
            "murmur-reprocess",
            "--src-db",
            "src.db",
            "--dst-db",
            "dst.db",
            "--keep-speakers",
            "--limit",
            "5",
            "--dry-run",
            "--yes-overwrite",
        ])
        .unwrap()
        .unwrap();
        assert_eq!(
            cfg,
            ReprocessConfig {
                src_db: PathBuf::from("src.db"),
                dst_db: PathBuf::from("dst.db"),
                keep_speakers: true,
                limit: Some(5),
                dry_run: true,
                yes_overwrite: true,
            }
        );

        assert!(parse_cli_args(["murmur-reprocess", "--src-db", "src.db"]).is_err());
        assert!(parse_cli_args(["murmur-reprocess", "--dst-db", "dst.db"]).is_err());
        assert!(
            parse_cli_args(["murmur-reprocess", "--help"])
                .unwrap()
                .is_none()
        );
    }

    #[tokio::test]
    async fn reprocess_matches_upload_clip_output_and_leaves_source_untouched() {
        let dir = tempfile::tempdir().unwrap();
        let src_path = dir.path().join("src.db");
        let dst_path = dir.path().join("dst.db");
        let t0 = Utc.with_ymd_and_hms(2026, 12, 20, 10, 0, 0).unwrap();
        let t1 = t0 + Duration::seconds(15);

        {
            let mut store = SqliteStore::open(&src_path).unwrap();
            let mut reg = store.load_registry().unwrap();
            seed_clip(
                &mut store,
                &mut reg,
                "clip-1",
                "/fake/secret/clip-1.wav",
                t0,
                Some(t0),
            );
            seed_clip(
                &mut store,
                &mut reg,
                "clip-2",
                "/fake/secret/clip-2.wav",
                t1,
                Some(t1),
            );
        }

        let src_bytes_before = std::fs::read(&src_path).unwrap();

        let multi_turn_output = EngineOutput {
            schema_version: ENGINE_SCHEMA_VERSION,
            audio: AudioInfo {
                duration_secs: 3.0,
                rms: 0.15,
                peak: 0.5,
            },
            is_speech: true,
            turns: vec![
                Turn {
                    start_secs: 0.0,
                    end_secs: 1.5,
                    speaker_local: "SPEAKER_00".to_string(),
                    text: "Synthetic first turn".to_string(),
                    language: Some("ca".to_string()),
                    language_probability: Some(0.92),
                    embedding: vec![1.0, 0.0, 0.0],
                },
                Turn {
                    start_secs: 1.5,
                    end_secs: 3.0,
                    speaker_local: "SPEAKER_01".to_string(),
                    text: "Synthetic second turn".to_string(),
                    language: Some("es".to_string()),
                    language_probability: Some(0.91),
                    embedding: vec![0.0, 1.0, 0.0],
                },
            ],
        };

        let wav = make_wav_bytes();
        let audio_store = InMemoryAudioStore::new(vec![
            ("clip-1", wav.clone(), "audio/wav"),
            ("clip-2", wav.clone(), "audio/wav"),
        ]);

        // Run reprocess using FakeEngine.
        let engine = FakeEngine::new(multi_turn_output.clone());
        let allowed = vec!["ca".to_string(), "es".to_string(), "en".to_string()];
        let mut progress = Vec::new();
        let summary = run_reprocess(
            &ReprocessConfig {
                src_db: src_path.clone(),
                dst_db: dst_path.clone(),
                keep_speakers: false,
                limit: None,
                dry_run: false,
                yes_overwrite: false,
            },
            &engine,
            &audio_store,
            &allowed,
            DEFAULT_MATCH_THRESHOLD,
            DEFAULT_SUGGESTION_THRESHOLD,
            &mut progress,
        )
        .unwrap();

        // Source DB bytes are strictly unchanged.
        let src_bytes_after = std::fs::read(&src_path).unwrap();
        assert_eq!(src_bytes_before, src_bytes_after);

        // Summary counts match.
        assert_eq!(summary.total_clips, 2);
        assert_eq!(summary.processed, 2);
        assert_eq!(summary.skipped_missing_audio, 0);
        assert_eq!(summary.failed, 0);
        assert_eq!(summary.total_turns, 4);
        assert_eq!(summary.multi_speaker_clips, 2);
        assert_eq!(summary.clusters_created, 2);

        // Privacy: progress output must never leak transcript text or file paths.
        let progress_str = String::from_utf8(progress).unwrap();
        assert!(!progress_str.contains("Synthetic first turn"));
        assert!(!progress_str.contains("/fake/secret/"));
        assert!(progress_str.contains("speakers_in_clip=2"));

        // Compare resulting segments against what upload_clip produces for the same engine output.
        let ref_dir = tempfile::tempdir().unwrap();
        let ref_store = SqliteStore::open_in_memory().unwrap();
        let ref_reg = ref_store.load_registry().unwrap();
        let state = Arc::new(AppState {
            store: Mutex::new(ref_store),
            registry: Mutex::new(ref_reg),
            engine: Arc::new(FakeEngine::new(multi_turn_output)),
            extraction_semaphore: Arc::new(Semaphore::new(1)),
            audio_store: Arc::new(crate::storage::LocalDiskStore::new(
                ref_dir.path().join("clips"),
            )),
            api_token: "tok".to_string(),
            conversation_gap_secs: DEFAULT_CONVERSATION_GAP_SECS,
            allowed_languages: allowed,
            last_language: Mutex::new(None),
        });
        let app = api::router(state.clone());
        for (cid, ts) in [("clip-1", t0), ("clip-2", t1)] {
            let req = Request::builder()
                .method("POST")
                .uri("/api/clips")
                .header("authorization", "Bearer tok")
                .header("x-clip-id", cid)
                .header("x-recorded-at", ts.to_rfc3339())
                .header("x-captured-at-ms", ts.timestamp_millis().to_string())
                .body(Body::from(wav.clone()))
                .unwrap();
            assert_eq!(
                app.clone().oneshot(req).await.unwrap().status(),
                StatusCode::CREATED
            );
        }

        let dst_store = SqliteStore::open(&dst_path).unwrap();
        let reprocessed = dst_store.list_timeline(None).unwrap();
        let uploaded = state.store.lock().unwrap().list_timeline(None).unwrap();
        assert_eq!(reprocessed, uploaded);
    }

    #[test]
    fn refuses_existing_dst_without_overwrite_and_refuses_same_src_dst() {
        let dir = tempfile::tempdir().unwrap();
        let src_path = dir.path().join("src.db");
        let dst_path = dir.path().join("dst.db");
        SqliteStore::open(&src_path).unwrap();
        std::fs::write(&dst_path, b"existing").unwrap();

        let engine = FakeEngine::new(sample_output("hi", "en", vec![1.0, 0.0, 0.0]));
        let audio = InMemoryAudioStore::new(vec![]);
        let allowed = vec!["en".to_string()];
        let mut out = Vec::new();

        // Refuses overwrite without --yes-overwrite.
        let err = run_reprocess(
            &ReprocessConfig {
                src_db: src_path.clone(),
                dst_db: dst_path.clone(),
                keep_speakers: false,
                limit: None,
                dry_run: false,
                yes_overwrite: false,
            },
            &engine,
            &audio,
            &allowed,
            DEFAULT_MATCH_THRESHOLD,
            DEFAULT_SUGGESTION_THRESHOLD,
            &mut out,
        )
        .unwrap_err();
        assert!(matches!(err, ReprocessError::DestAlreadyExists(_)));
        assert_eq!(std::fs::read(&dst_path).unwrap(), b"existing");

        // Refuses same src/dst even with --yes-overwrite.
        let err = run_reprocess(
            &ReprocessConfig {
                src_db: src_path.clone(),
                dst_db: src_path.clone(),
                keep_speakers: false,
                limit: None,
                dry_run: false,
                yes_overwrite: true,
            },
            &engine,
            &audio,
            &allowed,
            DEFAULT_MATCH_THRESHOLD,
            DEFAULT_SUGGESTION_THRESHOLD,
            &mut out,
        )
        .unwrap_err();
        assert!(matches!(err, ReprocessError::SameSourceAndDest));

        // Succeeds with --yes-overwrite when dst != src.
        let summary = run_reprocess(
            &ReprocessConfig {
                src_db: src_path,
                dst_db: dst_path,
                keep_speakers: false,
                limit: None,
                dry_run: false,
                yes_overwrite: true,
            },
            &engine,
            &audio,
            &allowed,
            DEFAULT_MATCH_THRESHOLD,
            DEFAULT_SUGGESTION_THRESHOLD,
            &mut out,
        )
        .unwrap();
        assert_eq!(summary.total_clips, 0);
    }

    #[test]
    fn skips_missing_audio_and_continues_after_engine_error() {
        let dir = tempfile::tempdir().unwrap();
        let src_path = dir.path().join("src.db");
        let dst_path = dir.path().join("dst.db");
        let t0 = Utc.with_ymd_and_hms(2026, 12, 20, 10, 0, 0).unwrap();

        {
            let mut store = SqliteStore::open(&src_path).unwrap();
            let mut reg = store.load_registry().unwrap();
            seed_clip(
                &mut store,
                &mut reg,
                "clip-missing",
                "/x/missing.wav",
                t0,
                Some(t0),
            );
            seed_clip(
                &mut store,
                &mut reg,
                "clip-fail",
                "/x/fail.wav",
                t0 + Duration::seconds(10),
                Some(t0 + Duration::seconds(10)),
            );
            seed_clip(
                &mut store,
                &mut reg,
                "clip-ok",
                "/x/ok.wav",
                t0 + Duration::seconds(20),
                Some(t0 + Duration::seconds(20)),
            );
        }

        let audio = InMemoryAudioStore::new(vec![
            ("clip-fail", b"fail-bytes".to_vec(), "audio/wav"),
            ("clip-ok", b"ok-bytes".to_vec(), "audio/wav"),
        ]);
        let engine = ScriptedEngine::new(vec![
            Err(PipelineError::Transcription(
                "synthetic engine error".to_string(),
            )),
            Ok(sample_output("survived", "en", vec![1.0, 0.0, 0.0])),
        ]);
        let mut out = Vec::new();
        let summary = run_reprocess(
            &ReprocessConfig {
                src_db: src_path,
                dst_db: dst_path.clone(),
                keep_speakers: false,
                limit: None,
                dry_run: false,
                yes_overwrite: false,
            },
            &engine,
            &audio,
            &["en".to_string()],
            DEFAULT_MATCH_THRESHOLD,
            DEFAULT_SUGGESTION_THRESHOLD,
            &mut out,
        )
        .unwrap();

        assert_eq!(summary.total_clips, 3);
        assert_eq!(summary.skipped_missing_audio, 1);
        assert_eq!(summary.failed, 1);
        assert_eq!(summary.processed, 1);
        assert_eq!(summary.total_turns, 1);

        let dst_store = SqliteStore::open(&dst_path).unwrap();
        let timeline = dst_store.list_timeline(None).unwrap();
        assert_eq!(timeline.len(), 1);
        assert_eq!(timeline[0].clip_id.as_deref(), Some("clip-ok"));
        assert_eq!(timeline[0].text, "survived");
    }

    #[test]
    fn keep_speakers_preserves_labelled_speakers_while_default_clears_them() {
        let dir = tempfile::tempdir().unwrap();
        let src_path = dir.path().join("src.db");
        let dst_default = dir.path().join("dst_default.db");
        let dst_keep = dir.path().join("dst_keep.db");
        let t0 = Utc.with_ymd_and_hms(2026, 12, 20, 10, 0, 0).unwrap();

        {
            let mut store = SqliteStore::open(&src_path).unwrap();
            let mut reg = store.load_registry().unwrap();
            seed_clip(&mut store, &mut reg, "clip-1", "/x/1.wav", t0, Some(t0));
            // Label Unknown #1 as Alice, and add an unlabelled Unknown #2.
            store
                .label_cluster(&mut reg, "Unknown #1", "Alice")
                .unwrap();
            store
                .record_segment(&mut reg, "unlabelled", vec![0.0, 1.0, 0.0], None, t0)
                .unwrap();
        }

        let audio = InMemoryAudioStore::new(vec![("clip-1", b"audio-1".to_vec(), "audio/wav")]);
        let engine = FakeEngine::new(sample_output("hello again", "en", vec![1.0, 0.0, 0.0]));
        let allowed = vec!["en".to_string()];
        let mut out = Vec::new();

        // Default clears all speakers.
        run_reprocess(
            &ReprocessConfig {
                src_db: src_path.clone(),
                dst_db: dst_default.clone(),
                keep_speakers: false,
                limit: None,
                dry_run: false,
                yes_overwrite: false,
            },
            &engine,
            &audio,
            &allowed,
            DEFAULT_MATCH_THRESHOLD,
            DEFAULT_SUGGESTION_THRESHOLD,
            &mut out,
        )
        .unwrap();
        let default_tl = SqliteStore::open(&dst_default)
            .unwrap()
            .list_timeline(None)
            .unwrap();
        assert_eq!(default_tl.len(), 1);
        assert_eq!(default_tl[0].speaker_label, "Unknown #1");

        // --keep-speakers keeps Alice (and drops unlabelled Unknown #2) and matches Alice.
        run_reprocess(
            &ReprocessConfig {
                src_db: src_path,
                dst_db: dst_keep.clone(),
                keep_speakers: true,
                limit: None,
                dry_run: false,
                yes_overwrite: false,
            },
            &engine,
            &audio,
            &allowed,
            DEFAULT_MATCH_THRESHOLD,
            DEFAULT_SUGGESTION_THRESHOLD,
            &mut out,
        )
        .unwrap();
        let keep_store = SqliteStore::open(&dst_keep).unwrap();
        let keep_tl = keep_store.list_timeline(None).unwrap();
        assert_eq!(keep_tl.len(), 1);
        assert_eq!(keep_tl[0].speaker_label, "Alice");
        assert_eq!(keep_store.load_registry().unwrap().clusters().len(), 1);
    }

    #[test]
    fn processes_clips_in_chronological_order_and_respects_limit_and_dry_run() {
        let dir = tempfile::tempdir().unwrap();
        let src_path = dir.path().join("src.db");
        let dst_path = dir.path().join("dst.db");
        let t1 = Utc.with_ymd_and_hms(2026, 12, 20, 10, 0, 0).unwrap();
        let t2 = t1 + Duration::seconds(10);
        let t3 = t1 + Duration::seconds(20);

        {
            let mut store = SqliteStore::open(&src_path).unwrap();
            let mut reg = store.load_registry().unwrap();
            // Insert out of chronological order (t3 first, then t1, then t2 with captured_at = None falling back to recorded_at).
            seed_clip(&mut store, &mut reg, "clip-3", "/x/3.wav", t1, Some(t3));
            seed_clip(&mut store, &mut reg, "clip-1", "/x/1.wav", t3, Some(t1));
            seed_clip(&mut store, &mut reg, "clip-2", "/x/2.wav", t2, None);
        }

        let audio = InMemoryAudioStore::new(vec![
            ("clip-1", b"one".to_vec(), "audio/wav"),
            ("clip-2", b"two".to_vec(), "audio/wav"),
            // clip-3 intentionally missing to verify dry-run counts.
        ]);

        // Dry-run writes nothing and reports missing audio.
        let engine_dry = FakeEngine::new(sample_output("unused", "ca", vec![1.0, 0.0, 0.0]));
        let mut out = Vec::new();
        let dry_summary = run_reprocess(
            &ReprocessConfig {
                src_db: src_path.clone(),
                dst_db: dst_path.clone(),
                keep_speakers: false,
                limit: None,
                dry_run: true,
                yes_overwrite: false,
            },
            &engine_dry,
            &audio,
            &["ca".to_string(), "es".to_string()],
            DEFAULT_MATCH_THRESHOLD,
            DEFAULT_SUGGESTION_THRESHOLD,
            &mut out,
        )
        .unwrap();
        assert!(!dst_path.exists());
        assert_eq!(dry_summary.total_clips, 3);
        assert_eq!(dry_summary.processed, 2);
        assert_eq!(dry_summary.skipped_missing_audio, 1);

        // Real run with --limit 2 processes clip-1 then clip-2 in chronological order,
        // propagating language_hint from clip-1 ("ca") to clip-2.
        let engine = ScriptedEngine::new(vec![
            Ok(sample_output("first", "ca", vec![1.0, 0.0, 0.0])),
            Ok(sample_output("second", "ca", vec![1.0, 0.0, 0.0])),
        ]);
        let summary = run_reprocess(
            &ReprocessConfig {
                src_db: src_path,
                dst_db: dst_path,
                keep_speakers: false,
                limit: Some(2),
                dry_run: false,
                yes_overwrite: false,
            },
            &engine,
            &audio,
            &["ca".to_string(), "es".to_string()],
            DEFAULT_MATCH_THRESHOLD,
            DEFAULT_SUGGESTION_THRESHOLD,
            &mut out,
        )
        .unwrap();
        assert_eq!(summary.total_clips, 2);
        assert_eq!(summary.processed, 2);

        let seen = engine.seen();
        assert_eq!(seen.len(), 2);
        assert_eq!(seen[0], (b"one".to_vec(), None));
        assert_eq!(seen[1], (b"two".to_vec(), Some("ca".to_string())));
    }
}
