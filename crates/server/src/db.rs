//! SQLite metadata, post-processing job queue, and speaker/participant store.

use std::collections::HashSet;
use std::path::Path;

use chrono::{DateTime, SecondsFormat, Utc};
use murmur_core::clip::{Clip, ClipStatus};
use murmur_core::speaker::{
    DetectedVoice, Embedding, SpeakerCluster, SpeakerError, SpeakerRegistry, cosine_similarity,
    mean_embedding,
};
use rusqlite::{Connection, OptionalExtension, params};
use serde::{Deserialize, Serialize};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum DbError {
    #[error("sqlite error: {0}")]
    Sqlite(#[from] rusqlite::Error),
    #[error("serialization error: {0}")]
    Serialization(#[from] serde_json::Error),
    #[error("speaker domain error: {0}")]
    Speaker(#[from] SpeakerError),
    #[error("participant `{0}` not found on clip `{1}`")]
    ParticipantNotFound(i64, String),
}

/// Parameters for inserting a new audio clip row.
pub struct NewClip<'a> {
    pub id: &'a str,
    pub storage_key: &'a str,
    pub content_type: &'a str,
    pub size_bytes: u64,
    pub captured_at: DateTime<Utc>,
    pub uploaded_at: DateTime<Utc>,
    pub duration_ms: Option<i64>,
    pub mean_rms: Option<f64>,
    pub tz_offset_minutes: Option<i32>,
}

/// Stored clip lookup containing the storage key and public metadata.
#[derive(Debug, Clone)]
pub struct StoredClip {
    pub clip: Clip,
    pub storage_key: String,
}

/// Participant attribution attached to a clip, returned by `GET /api/clips`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ClipParticipant {
    pub id: i64,
    pub speaker_id: String,
    pub speaker_label: String,
    pub suggested_name: Option<String>,
    pub confidence: f32,
    pub start_secs: f32,
    pub end_secs: f32,
}

/// Clip metadata enriched with detected participants and post-processing job states.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ClipWithParticipants {
    #[serde(flatten)]
    pub clip: Clip,
    pub participants: Vec<ClipParticipant>,
}

/// Labeled speaker summary returned by `GET /api/speakers`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LabeledSpeaker {
    pub id: String,
    pub name: String,
    pub sample_count: usize,
}

/// Authoritative SQLite store backing `murmur-server`.
pub struct SqliteStore {
    conn: Connection,
}

impl SqliteStore {
    pub fn open(path: impl AsRef<Path>) -> Result<Self, DbError> {
        let conn = Connection::open(path)?;
        let store = Self { conn };
        store.migrate()?;
        Ok(store)
    }

    pub fn open_in_memory() -> Result<Self, DbError> {
        let conn = Connection::open_in_memory()?;
        let store = Self { conn };
        store.migrate()?;
        Ok(store)
    }

    fn migrate(&self) -> Result<(), DbError> {
        self.conn.execute_batch(
            "
            PRAGMA foreign_keys = ON;
            PRAGMA journal_mode = WAL;

            CREATE TABLE IF NOT EXISTS clips (
                id TEXT PRIMARY KEY,
                storage_key TEXT NOT NULL,
                content_type TEXT NOT NULL,
                size_bytes INTEGER NOT NULL,
                captured_at TEXT NOT NULL,
                uploaded_at TEXT NOT NULL,
                duration_ms INTEGER,
                mean_rms REAL,
                tz_offset_minutes INTEGER,
                status TEXT NOT NULL DEFAULT 'stored'
            );

            CREATE INDEX IF NOT EXISTS idx_clips_captured_at ON clips (captured_at);

            CREATE TABLE IF NOT EXISTS clip_jobs (
                clip_id TEXT NOT NULL REFERENCES clips(id) ON DELETE CASCADE,
                processor TEXT NOT NULL,
                status TEXT NOT NULL,
                attempts INTEGER NOT NULL DEFAULT 0,
                last_error TEXT,
                updated_at TEXT NOT NULL,
                PRIMARY KEY (clip_id, processor)
            );

            CREATE INDEX IF NOT EXISTS idx_clip_jobs_proc_status ON clip_jobs (processor, status);

            CREATE TABLE IF NOT EXISTS speakers (
                id TEXT PRIMARY KEY,
                display_name TEXT,
                centroid_json TEXT NOT NULL,
                sample_count INTEGER NOT NULL
            );

            CREATE TABLE IF NOT EXISTS clip_participants (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                clip_id TEXT NOT NULL REFERENCES clips(id) ON DELETE CASCADE,
                speaker_id TEXT NOT NULL REFERENCES speakers(id),
                suggested_name TEXT,
                confidence REAL NOT NULL DEFAULT 0.0,
                embedding_json TEXT NOT NULL,
                start_secs REAL NOT NULL DEFAULT 0.0,
                end_secs REAL NOT NULL DEFAULT 0.0
            );

            CREATE INDEX IF NOT EXISTS idx_clip_participants_clip_id ON clip_participants (clip_id);
            CREATE INDEX IF NOT EXISTS idx_clip_participants_speaker_id ON clip_participants (speaker_id);
            ",
        )?;
        Ok(())
    }

    /// Resets any jobs left in `running` state from an interrupted server process.
    pub fn reset_stale_running_jobs(&self) -> Result<usize, DbError> {
        let now = Utc::now().to_rfc3339_opts(SecondsFormat::Millis, true);
        let updated = self.conn.execute(
            "UPDATE clip_jobs SET status = 'failed', last_error = 'interrupted by restart', updated_at = ?1
             WHERE status = 'running'",
            params![now],
        )?;
        Ok(updated)
    }

    pub fn clip_exists(&self, clip_id: &str) -> Result<bool, DbError> {
        let exists: Option<i64> = self
            .conn
            .query_row(
                "SELECT 1 FROM clips WHERE id = ?1",
                params![clip_id],
                |row| row.get(0),
            )
            .optional()?;
        Ok(exists.is_some())
    }

    pub fn insert_clip(&self, new_clip: &NewClip<'_>) -> Result<Clip, DbError> {
        let captured_str = new_clip.captured_at.to_rfc3339_opts(SecondsFormat::Millis, true);
        let uploaded_str = new_clip.uploaded_at.to_rfc3339_opts(SecondsFormat::Millis, true);
        let status = ClipStatus::Stored;

        self.conn.execute(
            "INSERT INTO clips (
                id, storage_key, content_type, size_bytes,
                captured_at, uploaded_at, duration_ms, mean_rms, tz_offset_minutes, status
             ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10)",
            params![
                new_clip.id,
                new_clip.storage_key,
                new_clip.content_type,
                new_clip.size_bytes as i64,
                captured_str,
                uploaded_str,
                new_clip.duration_ms,
                new_clip.mean_rms,
                new_clip.tz_offset_minutes,
                status.as_str(),
            ],
        )?;

        Ok(Clip {
            id: new_clip.id.to_string(),
            content_type: new_clip.content_type.to_string(),
            size_bytes: new_clip.size_bytes,
            captured_at: captured_str,
            uploaded_at: uploaded_str,
            duration_ms: new_clip.duration_ms,
            mean_rms: new_clip.mean_rms,
            tz_offset_minutes: new_clip.tz_offset_minutes,
            status,
        })
    }

    pub fn get_clip(&self, clip_id: &str) -> Result<Option<StoredClip>, DbError> {
        self.conn
            .query_row(
                "SELECT id, storage_key, content_type, size_bytes, captured_at, uploaded_at,
                        duration_ms, mean_rms, tz_offset_minutes, status
                 FROM clips WHERE id = ?1",
                params![clip_id],
                row_to_stored_clip,
            )
            .optional()
            .map_err(DbError::from)
    }

    /// Atomically claims the oldest clip needing `processor` (no job yet, or failed with `< max_attempts`).
    pub fn claim_next_job(
        &mut self,
        processor: &str,
        max_attempts: i64,
    ) -> Result<Option<StoredClip>, DbError> {
        let tx = self.conn.transaction()?;
        let next: Option<StoredClip> = tx
            .query_row(
                "SELECT c.id, c.storage_key, c.content_type, c.size_bytes, c.captured_at,
                        c.uploaded_at, c.duration_ms, c.mean_rms, c.tz_offset_minutes, c.status
                 FROM clips c
                 LEFT JOIN clip_jobs j ON j.clip_id = c.id AND j.processor = ?1
                 WHERE j.clip_id IS NULL OR (j.status = 'failed' AND j.attempts < ?2)
                 ORDER BY c.captured_at ASC, c.id ASC
                 LIMIT 1",
                params![processor, max_attempts],
                row_to_stored_clip,
            )
            .optional()?;

        if let Some(ref stored) = next {
            let now = Utc::now().to_rfc3339_opts(SecondsFormat::Millis, true);
            tx.execute(
                "INSERT INTO clip_jobs (clip_id, processor, status, attempts, last_error, updated_at)
                 VALUES (?1, ?2, 'running', 1, NULL, ?3)
                 ON CONFLICT(clip_id, processor) DO UPDATE SET
                    status = 'running',
                    attempts = attempts + 1,
                    last_error = NULL,
                    updated_at = excluded.updated_at",
                params![stored.clip.id, processor, now],
            )?;
        }

        tx.commit()?;
        Ok(next)
    }

    pub fn mark_job_done(&self, clip_id: &str, processor: &str) -> Result<(), DbError> {
        let now = Utc::now().to_rfc3339_opts(SecondsFormat::Millis, true);
        self.conn.execute(
            "INSERT INTO clip_jobs (clip_id, processor, status, attempts, last_error, updated_at)
             VALUES (?1, ?2, 'done', 1, NULL, ?3)
             ON CONFLICT(clip_id, processor) DO UPDATE SET
                status = 'done',
                last_error = NULL,
                updated_at = excluded.updated_at",
            params![clip_id, processor, now],
        )?;
        Ok(())
    }

    pub fn mark_job_failed(
        &self,
        clip_id: &str,
        processor: &str,
        error: &str,
    ) -> Result<(), DbError> {
        let now = Utc::now().to_rfc3339_opts(SecondsFormat::Millis, true);
        self.conn.execute(
            "INSERT INTO clip_jobs (clip_id, processor, status, attempts, last_error, updated_at)
             VALUES (?1, ?2, 'failed', 1, ?3, ?4)
             ON CONFLICT(clip_id, processor) DO UPDATE SET
                status = 'failed',
                last_error = excluded.last_error,
                updated_at = excluded.updated_at",
            params![clip_id, processor, error, now],
        )?;
        Ok(())
    }

    /// Idempotently replaces all detected participants for `clip_id` and updates affected speaker centroids.
    pub fn replace_clip_participants(
        &mut self,
        clip_id: &str,
        voices: &[DetectedVoice],
        match_threshold: f32,
        suggestion_threshold: f32,
    ) -> Result<Vec<ClipParticipant>, DbError> {
        let tx = self.conn.transaction()?;

        // Track previously assigned speakers so their centroids are cleanly recomputed on re-runs.
        let mut affected_speakers: HashSet<String> = {
            let mut stmt = tx.prepare(
                "SELECT DISTINCT speaker_id FROM clip_participants WHERE clip_id = ?1",
            )?;
            let ids = stmt
                .query_map(params![clip_id], |row| row.get::<_, String>(0))?
                .collect::<Result<Vec<_>, _>>()?;
            ids.into_iter().collect()
        };

        tx.execute(
            "DELETE FROM clip_participants WHERE clip_id = ?1",
            params![clip_id],
        )?;

        for sid in &affected_speakers {
            recompute_or_prune_speaker_tx(&tx, sid)?;
        }

        let clusters = load_clusters_tx(&tx)?;
        let mut registry =
            SpeakerRegistry::from_clusters(clusters, match_threshold, suggestion_threshold);

        let mut inserted = Vec::with_capacity(voices.len());
        for voice in voices {
            let outcome = registry.match_or_create(voice.embedding.clone())?;
            let cluster = registry
                .clusters()
                .iter()
                .find(|c| c.id == outcome.speaker_id)
                .expect("matched cluster must exist in registry");
            upsert_speaker_tx(&tx, cluster)?;
            affected_speakers.insert(outcome.speaker_id.clone());

            let emb_json = serde_json::to_string(&voice.embedding)?;
            tx.execute(
                "INSERT INTO clip_participants (
                    clip_id, speaker_id, suggested_name, confidence, embedding_json, start_secs, end_secs
                 ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
                params![
                    clip_id,
                    outcome.speaker_id,
                    outcome.suggested_name,
                    outcome.confidence,
                    emb_json,
                    voice.start_secs,
                    voice.end_secs,
                ],
            )?;
            let row_id = tx.last_insert_rowid();
            inserted.push(ClipParticipant {
                id: row_id,
                speaker_id: outcome.speaker_id,
                speaker_label: outcome.speaker_label,
                suggested_name: outcome.suggested_name,
                confidence: outcome.confidence,
                start_secs: voice.start_secs,
                end_secs: voice.end_secs,
            });
        }

        for sid in &affected_speakers {
            recompute_or_prune_speaker_tx(&tx, sid)?;
        }

        tx.commit()?;
        Ok(inserted)
    }

    /// Labels or merges an entire speaker cluster retroactively across all its clips,
    /// then re-evaluates remaining unlabeled participants against all labeled speakers.
    pub fn label_speaker_cluster(
        &mut self,
        speaker_id: &str,
        name: &str,
        match_threshold: f32,
        suggestion_threshold: f32,
    ) -> Result<String, DbError> {
        let tx = self.conn.transaction()?;
        let clusters = load_clusters_tx(&tx)?;
        let mut registry =
            SpeakerRegistry::from_clusters(clusters, match_threshold, suggestion_threshold);
        let (target_id, merged_from) = registry.label_or_merge(speaker_id, name)?;

        let target_cluster = registry
            .clusters()
            .iter()
            .find(|c| c.id == target_id)
            .expect("target cluster must exist");
        upsert_speaker_tx(&tx, target_cluster)?;

        if let Some(src_id) = merged_from {
            tx.execute(
                "UPDATE clip_participants SET speaker_id = ?1, suggested_name = NULL WHERE speaker_id = ?2",
                params![target_id, src_id],
            )?;
            tx.execute("DELETE FROM speakers WHERE id = ?1", params![src_id])?;
        } else {
            tx.execute(
                "UPDATE clip_participants SET suggested_name = NULL WHERE speaker_id = ?1",
                params![target_id],
            )?;
        }

        recompute_or_prune_speaker_tx(&tx, &target_id)?;
        rematch_unknowns_tx(&tx, match_threshold, suggestion_threshold)?;
        tx.commit()?;
        Ok(target_id)
    }

    /// Reassigns a single clip participant row to an existing or newly created labeled speaker,
    /// recalculates centroids, and re-evaluates remaining unlabeled participants.
    pub fn reassign_clip_participant(
        &mut self,
        clip_id: &str,
        participant_id: i64,
        name: &str,
        match_threshold: f32,
        suggestion_threshold: f32,
    ) -> Result<String, DbError> {
        let trimmed = name.trim();
        if trimmed.is_empty() {
            return Err(DbError::Speaker(SpeakerError::EmptyName));
        }

        let tx = self.conn.transaction()?;
        let existing: Option<(String, String)> = tx
            .query_row(
                "SELECT speaker_id, embedding_json FROM clip_participants WHERE id = ?1 AND clip_id = ?2",
                params![participant_id, clip_id],
                |row| Ok((row.get(0)?, row.get(1)?)),
            )
            .optional()?;
        let Some((old_speaker_id, emb_json)) = existing else {
            return Err(DbError::ParticipantNotFound(
                participant_id,
                clip_id.to_string(),
            ));
        };

        let embedding: Embedding = serde_json::from_str(&emb_json)?;

        let clusters = load_clusters_tx(&tx)?;
        let target_id = if let Some(existing_target) = clusters.iter().find(|c| {
            c.display_name
                .as_deref()
                .is_some_and(|dn| dn.eq_ignore_ascii_case(trimmed))
        }) {
            existing_target.id.clone()
        } else {
            let mut next_num = clusters
                .iter()
                .filter_map(|c| c.id.strip_prefix("Speaker #"))
                .filter_map(|n| n.parse::<usize>().ok())
                .max()
                .unwrap_or(0)
                + 1;
            let mut candidate = format!("Speaker #{next_num}");
            while clusters.iter().any(|c| c.id == candidate) {
                next_num += 1;
                candidate = format!("Speaker #{next_num}");
            }
            let new_cluster = SpeakerCluster {
                id: candidate.clone(),
                display_name: Some(trimmed.to_string()),
                centroid: embedding,
                sample_count: 1,
            };
            upsert_speaker_tx(&tx, &new_cluster)?;
            candidate
        };

        tx.execute(
            "UPDATE clip_participants SET speaker_id = ?1, suggested_name = NULL WHERE id = ?2",
            params![target_id, participant_id],
        )?;

        recompute_or_prune_speaker_tx(&tx, &target_id)?;
        if old_speaker_id != target_id {
            recompute_or_prune_speaker_tx(&tx, &old_speaker_id)?;
        }
        rematch_unknowns_tx(&tx, match_threshold, suggestion_threshold)?;

        tx.commit()?;
        Ok(target_id)
    }

    pub fn list_labeled_speakers(&self) -> Result<Vec<LabeledSpeaker>, DbError> {
        let mut stmt = self.conn.prepare(
            "SELECT id, display_name, sample_count
             FROM speakers
             WHERE display_name IS NOT NULL AND TRIM(display_name) != ''
             ORDER BY LOWER(display_name) ASC, id ASC",
        )?;
        let rows = stmt
            .query_map([], |row| {
                Ok(LabeledSpeaker {
                    id: row.get(0)?,
                    name: row.get(1)?,
                    sample_count: row.get::<_, i64>(2)?.max(0) as usize,
                })
            })?
            .collect::<Result<Vec<_>, _>>()?;
        Ok(rows)
    }

    /// Lists clips in `[start_utc, end_utc)` ordered chronologically, enriched with participants.
    pub fn list_clips_with_participants_in_range(
        &self,
        start_utc: DateTime<Utc>,
        end_utc: DateTime<Utc>,
    ) -> Result<Vec<ClipWithParticipants>, DbError> {
        let start_str = start_utc.to_rfc3339_opts(SecondsFormat::Millis, true);
        let end_str = end_utc.to_rfc3339_opts(SecondsFormat::Millis, true);

        let mut stmt = self.conn.prepare(
            "SELECT id, content_type, size_bytes, captured_at, uploaded_at,
                    duration_ms, mean_rms, tz_offset_minutes, status
             FROM clips
             WHERE captured_at >= ?1 AND captured_at < ?2
             ORDER BY captured_at ASC, id ASC",
        )?;

        let clips = stmt
            .query_map(params![start_str, end_str], |row| {
                let status_str: String = row.get(8)?;
                Ok(Clip {
                    id: row.get(0)?,
                    content_type: row.get(1)?,
                    size_bytes: row.get::<_, i64>(2)?.max(0) as u64,
                    captured_at: row.get(3)?,
                    uploaded_at: row.get(4)?,
                    duration_ms: row.get(5)?,
                    mean_rms: row.get(6)?,
                    tz_offset_minutes: row.get(7)?,
                    status: ClipStatus::from_db(&status_str),
                })
            })?
            .collect::<Result<Vec<_>, _>>()?;

        let mut part_stmt = self.conn.prepare(
            "SELECT cp.id, cp.speaker_id, COALESCE(NULLIF(TRIM(s.display_name), ''), s.id),
                    cp.suggested_name, cp.confidence, cp.start_secs, cp.end_secs
             FROM clip_participants cp
             JOIN speakers s ON s.id = cp.speaker_id
             WHERE cp.clip_id = ?1
             ORDER BY cp.start_secs ASC, cp.id ASC",
        )?;

        let mut out = Vec::with_capacity(clips.len());
        for clip in clips {
            let participants = part_stmt
                .query_map(params![clip.id], |row| {
                    Ok(ClipParticipant {
                        id: row.get(0)?,
                        speaker_id: row.get(1)?,
                        speaker_label: row.get(2)?,
                        suggested_name: row.get(3)?,
                        confidence: row.get(4)?,
                        start_secs: row.get(5)?,
                        end_secs: row.get(6)?,
                    })
                })?
                .collect::<Result<Vec<_>, _>>()?;
            out.push(ClipWithParticipants { clip, participants });
        }

        Ok(out)
    }

    pub fn delete_clip(&mut self, clip_id: &str) -> Result<bool, DbError> {
        let tx = self.conn.transaction()?;
        let affected_speakers: Vec<String> = {
            let mut stmt = tx.prepare(
                "SELECT DISTINCT speaker_id FROM clip_participants WHERE clip_id = ?1",
            )?;
            stmt.query_map(params![clip_id], |row| row.get(0))?
                .collect::<Result<Vec<_>, _>>()?
        };
        let affected = tx.execute("DELETE FROM clips WHERE id = ?1", params![clip_id])?;
        for sid in affected_speakers {
            recompute_or_prune_speaker_tx(&tx, &sid)?;
        }
        tx.commit()?;
        Ok(affected > 0)
    }
}

fn row_to_stored_clip(row: &rusqlite::Row<'_>) -> rusqlite::Result<StoredClip> {
    let status_str: String = row.get(9)?;
    Ok(StoredClip {
        storage_key: row.get(1)?,
        clip: Clip {
            id: row.get(0)?,
            content_type: row.get(2)?,
            size_bytes: row.get::<_, i64>(3)?.max(0) as u64,
            captured_at: row.get(4)?,
            uploaded_at: row.get(5)?,
            duration_ms: row.get(6)?,
            mean_rms: row.get(7)?,
            tz_offset_minutes: row.get(8)?,
            status: ClipStatus::from_db(&status_str),
        },
    })
}

fn load_clusters_tx(tx: &rusqlite::Transaction<'_>) -> Result<Vec<SpeakerCluster>, DbError> {
    let mut stmt = tx.prepare(
        "SELECT id, display_name, centroid_json, sample_count FROM speakers ORDER BY rowid ASC",
    )?;
    let raw = stmt
        .query_map([], |row| {
            Ok((
                row.get::<_, String>(0)?,
                row.get::<_, Option<String>>(1)?,
                row.get::<_, String>(2)?,
                row.get::<_, i64>(3)?,
            ))
        })?
        .collect::<Result<Vec<_>, _>>()?;

    let mut clusters = Vec::with_capacity(raw.len());
    for (id, display_name, centroid_json, sample_count) in raw {
        let centroid: Embedding = serde_json::from_str(&centroid_json)?;
        clusters.push(SpeakerCluster {
            id,
            display_name,
            centroid,
            sample_count: sample_count.max(0) as usize,
        });
    }
    Ok(clusters)
}

fn upsert_speaker_tx(tx: &rusqlite::Transaction<'_>, cluster: &SpeakerCluster) -> Result<(), DbError> {
    let centroid_json = serde_json::to_string(&cluster.centroid)?;
    tx.execute(
        "INSERT INTO speakers (id, display_name, centroid_json, sample_count)
         VALUES (?1, ?2, ?3, ?4)
         ON CONFLICT(id) DO UPDATE SET
            display_name = excluded.display_name,
            centroid_json = excluded.centroid_json,
            sample_count = excluded.sample_count",
        params![
            cluster.id,
            cluster.display_name,
            centroid_json,
            cluster.sample_count as i64,
        ],
    )?;
    Ok(())
}

/// Recomputes a speaker's centroid and sample count from all currently assigned `clip_participants`,
/// or deletes the speaker row if no participants remain.
fn recompute_or_prune_speaker_tx(
    tx: &rusqlite::Transaction<'_>,
    speaker_id: &str,
) -> Result<(), DbError> {
    let mut stmt =
        tx.prepare("SELECT embedding_json FROM clip_participants WHERE speaker_id = ?1")?;
    let emb_jsons = stmt
        .query_map(params![speaker_id], |row| row.get::<_, String>(0))?
        .collect::<Result<Vec<_>, _>>()?;

    if emb_jsons.is_empty() {
        tx.execute("DELETE FROM speakers WHERE id = ?1", params![speaker_id])?;
        return Ok(());
    }

    let mut embeddings = Vec::with_capacity(emb_jsons.len());
    for raw in emb_jsons {
        embeddings.push(serde_json::from_str::<Embedding>(&raw)?);
    }
    let centroid = mean_embedding(&embeddings)?;
    let centroid_json = serde_json::to_string(&centroid)?;
    tx.execute(
        "UPDATE speakers SET centroid_json = ?1, sample_count = ?2 WHERE id = ?3",
        params![centroid_json, embeddings.len() as i64, speaker_id],
    )?;
    Ok(())
}

/// Re-evaluates all currently unlabeled `clip_participants` against labeled speaker centroids:
/// auto-assigns those `>= match_threshold` and attaches `suggested_name` for `>= suggestion_threshold`.
fn rematch_unknowns_tx(
    tx: &rusqlite::Transaction<'_>,
    match_threshold: f32,
    suggestion_threshold: f32,
) -> Result<(), DbError> {
    let labeled: Vec<SpeakerCluster> = load_clusters_tx(tx)?
        .into_iter()
        .filter(|c| c.is_labeled())
        .collect();
    if labeled.is_empty() {
        return Ok(());
    }

    let unlabeled_rows: Vec<(i64, String, String)> = {
        let mut stmt = tx.prepare(
            "SELECT cp.id, cp.speaker_id, cp.embedding_json
             FROM clip_participants cp
             JOIN speakers s ON s.id = cp.speaker_id
             WHERE s.display_name IS NULL OR TRIM(s.display_name) = ''",
        )?;
        stmt.query_map([], |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)))?
            .collect::<Result<Vec<_>, _>>()?
    };

    let mut affected_speakers: HashSet<String> = HashSet::new();
    for (part_id, old_speaker_id, emb_json) in unlabeled_rows {
        let emb: Embedding = serde_json::from_str(&emb_json)?;
        let mut best: Option<(&SpeakerCluster, f32)> = None;
        for sp in &labeled {
            if let Ok(sim) = cosine_similarity(&emb, &sp.centroid)
                && best.is_none_or(|(_, b)| sim > b)
            {
                best = Some((sp, sim));
            }
        }
        if let Some((sp, sim)) = best {
            if sim >= match_threshold {
                tx.execute(
                    "UPDATE clip_participants SET speaker_id = ?1, suggested_name = NULL, confidence = ?2 WHERE id = ?3",
                    params![sp.id, sim, part_id],
                )?;
                affected_speakers.insert(old_speaker_id);
                affected_speakers.insert(sp.id.clone());
            } else if sim >= suggestion_threshold {
                tx.execute(
                    "UPDATE clip_participants SET suggested_name = ?1, confidence = ?2 WHERE id = ?3",
                    params![sp.label(), sim, part_id],
                )?;
            } else {
                tx.execute(
                    "UPDATE clip_participants SET suggested_name = NULL WHERE id = ?1",
                    params![part_id],
                )?;
            }
        }
    }

    for sid in affected_speakers {
        recompute_or_prune_speaker_tx(tx, &sid)?;
    }
    Ok(())
}
