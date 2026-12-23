//! SQLite persistence for speaker clusters, transcript segments, and clip retention metadata.

use std::path::Path;

use chrono::{DateTime, Utc};
use murmur_core::retention::{ClipRecord, DEFAULT_RETENTION_DAYS, RetentionPolicy};
use murmur_core::speaker::{
    DEFAULT_MATCH_THRESHOLD, DEFAULT_SUGGESTION_THRESHOLD, Embedding, SpeakerCluster, SpeakerError,
    SpeakerRegistry, TranscriptSegment,
};
use rusqlite::{Connection, OptionalExtension, params};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum DbError {
    #[error("sqlite error: {0}")]
    Sqlite(#[from] rusqlite::Error),
    #[error("serialization error: {0}")]
    Serialization(#[from] serde_json::Error),
    #[error("invalid timestamp stored in database: {0}")]
    InvalidTimestamp(String),
    #[error("domain error: {0}")]
    Domain(#[from] SpeakerError),
}

/// Timeline row returned by SQLite queries with resolved speaker attribution.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct TimelineEntry {
    pub id: usize,
    pub cluster_id: String,
    pub speaker_label: String,
    pub suggested_name: Option<String>,
    pub text: String,
    pub recorded_at: String,
    pub clip_id: Option<String>,
}

/// Authoritative SQLite store backing `murmur-server`.
pub struct SqliteStore {
    conn: Connection,
}

impl SqliteStore {
    /// Opens (or creates) a SQLite database at `path` and applies schema migrations.
    pub fn open(path: impl AsRef<Path>) -> Result<Self, DbError> {
        let conn = Connection::open(path)?;
        let store = Self { conn };
        store.migrate()?;
        Ok(store)
    }

    /// Opens an isolated in-memory database for deterministic tests.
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

            CREATE TABLE IF NOT EXISTS speakers (
                id TEXT PRIMARY KEY,
                display_name TEXT,
                centroid_json TEXT NOT NULL,
                sample_count INTEGER NOT NULL
            );

            CREATE TABLE IF NOT EXISTS audio_clips (
                id TEXT PRIMARY KEY,
                file_path TEXT NOT NULL,
                recorded_at TEXT NOT NULL,
                pending_deletion INTEGER NOT NULL DEFAULT 0
            );

            CREATE TABLE IF NOT EXISTS segments (
                id INTEGER PRIMARY KEY,
                cluster_id TEXT NOT NULL REFERENCES speakers(id),
                text TEXT NOT NULL,
                suggested_name TEXT,
                clip_id TEXT REFERENCES audio_clips(id) ON DELETE SET NULL,
                recorded_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS processed_clips (
                clip_id TEXT PRIMARY KEY,
                processed_at TEXT NOT NULL
            );

            INSERT OR IGNORE INTO processed_clips (clip_id, processed_at)
            SELECT id, recorded_at FROM audio_clips;

            CREATE TABLE IF NOT EXISTS settings (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );
            ",
        )?;
        Ok(())
    }

    /// Reconstructs the authoritative `SpeakerRegistry` using default similarity thresholds.
    pub fn load_registry(&self) -> Result<SpeakerRegistry, DbError> {
        self.load_registry_with_thresholds(DEFAULT_MATCH_THRESHOLD, DEFAULT_SUGGESTION_THRESHOLD)
    }

    /// Reconstructs the authoritative `SpeakerRegistry` with explicit cosine similarity thresholds.
    pub fn load_registry_with_thresholds(
        &self,
        match_threshold: f32,
        suggestion_threshold: f32,
    ) -> Result<SpeakerRegistry, DbError> {
        let mut stmt = self.conn.prepare(
            "SELECT id, display_name, centroid_json, sample_count FROM speakers ORDER BY rowid ASC",
        )?;
        let clusters = stmt
            .query_map([], |row| {
                let id: String = row.get(0)?;
                let display_name: Option<String> = row.get(1)?;
                let centroid_json: String = row.get(2)?;
                let sample_count: i64 = row.get(3)?;
                Ok((id, display_name, centroid_json, sample_count))
            })?
            .collect::<Result<Vec<_>, _>>()?
            .into_iter()
            .map(|(id, display_name, centroid_json, sample_count)| {
                let centroid: Embedding = serde_json::from_str(&centroid_json)?;
                Ok(SpeakerCluster {
                    id,
                    display_name,
                    centroid,
                    sample_count: sample_count.max(0) as usize,
                })
            })
            .collect::<Result<Vec<_>, DbError>>()?;

        let mut seg_stmt = self.conn.prepare(
            "SELECT id, cluster_id, text, suggested_name FROM segments ORDER BY id ASC",
        )?;
        let segments = seg_stmt
            .query_map([], |row| {
                let id: i64 = row.get(0)?;
                Ok(TranscriptSegment {
                    id: id as usize,
                    cluster_id: row.get(1)?,
                    text: row.get(2)?,
                    suggested_name: row.get(3)?,
                })
            })?
            .collect::<Result<Vec<_>, _>>()?;

        Ok(SpeakerRegistry::from_state(
            clusters,
            segments,
            match_threshold,
            suggestion_threshold,
        ))
    }

    /// Returns `true` if a clip with `clip_id` has already been processed (even if audio was deleted).
    pub fn clip_exists(&self, clip_id: &str) -> Result<bool, DbError> {
        let found: Option<i64> = self
            .conn
            .query_row(
                "SELECT 1 FROM processed_clips WHERE clip_id = ?1",
                params![clip_id],
                |row| row.get(0),
            )
            .optional()?;
        Ok(found.is_some())
    }

    /// Atomically persists processed clip ID, optional audio clip metadata, all touched
    /// speaker clusters, and all segments from a single clip in one SQLite transaction.
    pub fn record_clip_batch(
        &mut self,
        registry: &mut SpeakerRegistry,
        processed_clip_id: Option<&str>,
        clip: Option<(&str, &str)>,
        items: &[(String, Embedding)],
        recorded_at: DateTime<Utc>,
    ) -> Result<Vec<TranscriptSegment>, DbError> {
        let batch = registry.plan_batch(items)?;
        let tx = self.conn.transaction()?;

        if let Some(id) = processed_clip_id {
            tx.execute(
                "INSERT INTO processed_clips (clip_id, processed_at) VALUES (?1, ?2)",
                params![id, recorded_at.to_rfc3339()],
            )?;
        }

        if let Some((clip_id, file_path)) = clip {
            tx.execute(
                "INSERT INTO audio_clips (id, file_path, recorded_at) VALUES (?1, ?2, ?3)",
                params![clip_id, file_path, recorded_at.to_rfc3339()],
            )?;
        }

        for cluster in &batch.touched_clusters {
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
                    cluster.sample_count as i64
                ],
            )?;
        }

        let clip_ref = clip.map(|(id, _)| id);
        let recorded_str = recorded_at.to_rfc3339();
        for seg in &batch.segments {
            tx.execute(
                "INSERT INTO segments (id, cluster_id, text, suggested_name, clip_id, recorded_at)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
                params![
                    seg.id as i64,
                    seg.cluster_id,
                    seg.text,
                    seg.suggested_name,
                    clip_ref,
                    recorded_str
                ],
            )?;
        }

        tx.commit()?;
        let result = batch.segments.clone();
        registry.commit_batch(batch);
        Ok(result)
    }

    /// Ingests a speech segment through `registry` and persists the updated cluster and segment.
    ///
    /// Mutates `registry` only after the SQLite transaction commits so failed writes never
    /// leave in-memory state ahead of the database, without cloning past transcript segments.
    pub fn record_segment(
        &mut self,
        registry: &mut SpeakerRegistry,
        text: impl Into<String>,
        embedding: Embedding,
        clip_id: Option<&str>,
        recorded_at: DateTime<Utc>,
    ) -> Result<TranscriptSegment, DbError> {
        let (cluster, segment, is_new_cluster) = registry.plan_ingest(text, embedding)?;
        let centroid_json = serde_json::to_string(&cluster.centroid)?;

        let tx = self.conn.transaction()?;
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
                cluster.sample_count as i64
            ],
        )?;
        tx.execute(
            "INSERT INTO segments (id, cluster_id, text, suggested_name, clip_id, recorded_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
            params![
                segment.id as i64,
                segment.cluster_id,
                segment.text,
                segment.suggested_name,
                clip_id,
                recorded_at.to_rfc3339()
            ],
        )?;
        tx.commit()?;

        registry.commit_ingest(cluster, segment.clone(), is_new_cluster);
        Ok(segment)
    }

    /// Persists a user-assigned speaker name for a cluster (e.g., `Unknown #1` -> `Daniela`).
    ///
    /// Mutates `registry` only after the database update succeeds.
    pub fn label_cluster(
        &mut self,
        registry: &mut SpeakerRegistry,
        cluster_id: &str,
        name: impl Into<String>,
    ) -> Result<(), DbError> {
        let name = name.into();
        let trimmed = registry.validate_label(cluster_id, &name)?;
        self.conn.execute(
            "UPDATE speakers SET display_name = ?1 WHERE id = ?2",
            params![trimmed, cluster_id],
        )?;
        registry.label_cluster(cluster_id, trimmed)?;
        Ok(())
    }

    /// Stores metadata for an uploaded audio clip.
    pub fn save_clip(
        &self,
        id: &str,
        file_path: &str,
        recorded_at: DateTime<Utc>,
    ) -> Result<(), DbError> {
        self.conn.execute(
            "INSERT INTO audio_clips (id, file_path, recorded_at) VALUES (?1, ?2, ?3)",
            params![id, file_path, recorded_at.to_rfc3339()],
        )?;
        Ok(())
    }

    /// Lists all active (non-pending-deletion) audio clips for retention evaluation.
    pub fn list_clips(&self) -> Result<Vec<ClipRecord>, DbError> {
        let mut stmt = self.conn.prepare(
            "SELECT id, recorded_at FROM audio_clips WHERE pending_deletion = 0 ORDER BY recorded_at ASC",
        )?;
        let rows = stmt
            .query_map([], |row| {
                let id: String = row.get(0)?;
                let recorded_at: String = row.get(1)?;
                Ok((id, recorded_at))
            })?
            .collect::<Result<Vec<_>, _>>()?;

        rows.into_iter()
            .map(|(id, raw)| {
                let recorded_at = DateTime::parse_from_rfc3339(&raw)
                    .map_err(|_| DbError::InvalidTimestamp(raw))?
                    .with_timezone(&Utc);
                Ok(ClipRecord { id, recorded_at })
            })
            .collect()
    }

    /// Marks expired clips as pending deletion and returns `(id, file_path)` pairs so
    /// disk cleanup can be retried safely if interrupted before completion.
    pub fn mark_clips_for_deletion(
        &mut self,
        clip_ids: &[String],
    ) -> Result<Vec<(String, String)>, DbError> {
        let tx = self.conn.transaction()?;
        let mut targets = Vec::with_capacity(clip_ids.len());
        for id in clip_ids {
            let path: Option<String> = tx
                .query_row(
                    "SELECT file_path FROM audio_clips WHERE id = ?1",
                    params![id],
                    |row| row.get(0),
                )
                .optional()?;
            if let Some(p) = path {
                tx.execute(
                    "UPDATE audio_clips SET pending_deletion = 1 WHERE id = ?1",
                    params![id],
                )?;
                targets.push((id.clone(), p));
            }
        }
        tx.commit()?;
        Ok(targets)
    }

    /// Returns the stored file path for an active (non-pending-deletion) audio clip.
    pub fn get_clip_path(&self, clip_id: &str) -> Result<Option<String>, DbError> {
        let path: Option<String> = self
            .conn
            .query_row(
                "SELECT file_path FROM audio_clips WHERE id = ?1 AND pending_deletion = 0",
                params![clip_id],
                |row| row.get(0),
            )
            .optional()?;
        Ok(path)
    }

    /// Queries all transcript segments newest-first, resolving speaker display names.
    pub fn list_timeline(&self, speaker_filter: Option<&str>) -> Result<Vec<TimelineEntry>, DbError> {
        self.list_timeline_page(speaker_filter, None, 0)
    }

    /// Queries a page of transcript segments newest-first (`recorded_at DESC, id DESC`).
    pub fn list_timeline_page(
        &self,
        speaker_filter: Option<&str>,
        limit: Option<usize>,
        offset: usize,
    ) -> Result<Vec<TimelineEntry>, DbError> {
        let sql_limit: i64 = match limit {
            Some(n) => i64::try_from(n).unwrap_or(i64::MAX),
            None => -1,
        };
        let sql_offset: i64 = i64::try_from(offset).unwrap_or(i64::MAX);

        let mut stmt = self.conn.prepare(
            "SELECT seg.id, seg.cluster_id, COALESCE(spk.display_name, seg.cluster_id) AS speaker_label,
                    seg.suggested_name, seg.text, seg.recorded_at, seg.clip_id
             FROM segments seg
             JOIN speakers spk ON spk.id = seg.cluster_id
             WHERE (?1 IS NULL OR COALESCE(spk.display_name, seg.cluster_id) = ?1)
             ORDER BY seg.recorded_at DESC, seg.id DESC
             LIMIT ?2 OFFSET ?3",
        )?;
        let rows = stmt
            .query_map(params![speaker_filter, sql_limit, sql_offset], |row| {
                let id: i64 = row.get(0)?;
                Ok(TimelineEntry {
                    id: id as usize,
                    cluster_id: row.get(1)?,
                    speaker_label: row.get(2)?,
                    suggested_name: row.get(3)?,
                    text: row.get(4)?,
                    recorded_at: row.get(5)?,
                    clip_id: row.get(6)?,
                })
            })?
            .collect::<Result<Vec<_>, _>>()?;
        Ok(rows)
    }

    /// Lists clips marked `pending_deletion = 1` whose files still need to be removed from disk.
    pub fn list_pending_deletions(&self) -> Result<Vec<(String, String)>, DbError> {
        let mut stmt = self.conn.prepare(
            "SELECT id, file_path FROM audio_clips WHERE pending_deletion = 1 ORDER BY recorded_at ASC",
        )?;
        let rows = stmt
            .query_map([], |row| Ok((row.get(0)?, row.get(1)?)))?
            .collect::<Result<Vec<_>, _>>()?;
        Ok(rows)
    }

    /// Removes a clip row after its file has been deleted from disk.
    pub fn confirm_clip_deleted(&self, clip_id: &str) -> Result<(), DbError> {
        self.conn
            .execute("DELETE FROM audio_clips WHERE id = ?1", params![clip_id])?;
        Ok(())
    }

    /// Retries any pending deletions and expires clips exceeding the retention policy.
    pub fn run_retention_cleanup(&mut self, now: DateTime<Utc>) -> Result<usize, DbError> {
        let mut deleted = 0;

        for (id, path) in self.list_pending_deletions()? {
            if remove_file_if_exists(Path::new(&path)) {
                self.confirm_clip_deleted(&id)?;
                deleted += 1;
            }
        }

        let policy = self.retention_policy()?;
        let clips = self.list_clips()?;
        let eval = policy.evaluate(&clips, now);
        if !eval.expired_ids.is_empty() {
            for (id, path) in self.mark_clips_for_deletion(&eval.expired_ids)? {
                if remove_file_if_exists(Path::new(&path)) {
                    self.confirm_clip_deleted(&id)?;
                    deleted += 1;
                }
            }
        }

        Ok(deleted)
    }

    /// Reads the persisted audio retention policy (defaults to enabled, 30 days).
    pub fn retention_policy(&self) -> Result<RetentionPolicy, DbError> {
        let enabled: Option<String> = self
            .conn
            .query_row(
                "SELECT value FROM settings WHERE key = 'retention_enabled'",
                [],
                |row| row.get(0),
            )
            .optional()?;
        let days: Option<String> = self
            .conn
            .query_row(
                "SELECT value FROM settings WHERE key = 'retention_days'",
                [],
                |row| row.get(0),
            )
            .optional()?;

        Ok(RetentionPolicy {
            enabled: enabled.map(|v| v == "true").unwrap_or(true),
            max_age_days: days
                .and_then(|v| v.parse::<i64>().ok())
                .unwrap_or(DEFAULT_RETENTION_DAYS),
        })
    }

    /// Persists the user's audio retention preference atomically.
    pub fn set_retention_policy(&mut self, policy: &RetentionPolicy) -> Result<(), DbError> {
        let tx = self.conn.transaction()?;
        tx.execute(
            "INSERT INTO settings (key, value) VALUES ('retention_enabled', ?1)
             ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            params![if policy.enabled { "true" } else { "false" }],
        )?;
        tx.execute(
            "INSERT INTO settings (key, value) VALUES ('retention_days', ?1)
             ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            params![policy.max_age_days.to_string()],
        )?;
        tx.commit()?;
        Ok(())
    }
}

fn remove_file_if_exists(path: &Path) -> bool {
    match std::fs::remove_file(path) {
        Ok(()) => true,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => true,
        Err(e) => {
            eprintln!("warning: failed to remove expired clip {}: {e}", path.display());
            false
        }
    }
}

#[cfg(test)]
mod tests {
    use chrono::Duration;

    use super::*;

    #[test]
    fn persists_clusters_segments_and_retroactive_labels() {
        let mut store = SqliteStore::open_in_memory().unwrap();
        let mut registry = store.load_registry().unwrap();
        let now = Utc::now();

        store
            .record_segment(&mut registry, "Bon dia", vec![1.0, 0.0, 0.0], None, now)
            .unwrap();
        store
            .record_segment(&mut registry, "Com va?", vec![0.96, 0.28, 0.0], None, now)
            .unwrap();
        store
            .label_cluster(&mut registry, "Unknown #1", "Daniela")
            .unwrap();

        let reloaded = store.load_registry().unwrap();
        assert_eq!(reloaded.segment_attribution(1), Some(("Daniela", None)));
        assert_eq!(reloaded.segment_attribution(2), Some(("Daniela", None)));
    }

    #[test]
    fn evaluates_and_purges_expired_clips() {
        let mut store = SqliteStore::open_in_memory().unwrap();
        let now = Utc::now();

        store
            .save_clip("c-old", "/tmp/old.opus", now - Duration::days(31))
            .unwrap();
        store
            .save_clip("c-new", "/tmp/new.opus", now - Duration::days(2))
            .unwrap();

        let policy = store.retention_policy().unwrap();
        assert!(policy.enabled);
        assert_eq!(policy.max_age_days, 30);

        let clips = store.list_clips().unwrap();
        let eval = policy.evaluate(&clips, now);
        assert_eq!(eval.expired_ids, vec!["c-old"]);
        assert_eq!(eval.retained_ids, vec!["c-new"]);

        let to_delete = store.mark_clips_for_deletion(&eval.expired_ids).unwrap();
        assert_eq!(
            to_delete,
            vec![("c-old".to_string(), "/tmp/old.opus".to_string())]
        );
        assert_eq!(store.list_clips().unwrap().len(), 1);
        assert_eq!(store.list_pending_deletions().unwrap(), to_delete);

        store.confirm_clip_deleted("c-old").unwrap();
        assert!(store.list_pending_deletions().unwrap().is_empty());
    }

    #[test]
    fn failed_record_segment_does_not_mutate_registry() {
        let mut store = SqliteStore::open_in_memory().unwrap();
        let mut registry = store.load_registry().unwrap();
        let now = Utc::now();

        let err = store
            .record_segment(
                &mut registry,
                "Orphan clip",
                vec![1.0, 0.0, 0.0],
                Some("missing-clip-id"),
                now,
            )
            .unwrap_err();
        assert!(matches!(err, DbError::Sqlite(_)));
        assert!(registry.segments().is_empty());
        assert!(registry.clusters().is_empty());
    }

    #[test]
    fn retention_policy_can_be_disabled() {
        let mut store = SqliteStore::open_in_memory().unwrap();
        store
            .set_retention_policy(&RetentionPolicy {
                enabled: false,
                max_age_days: 30,
            })
            .unwrap();

        let loaded = store.retention_policy().unwrap();
        assert!(!loaded.enabled);
        assert!(loaded.should_delete_immediately());
    }

    #[test]
    fn timeline_orders_newest_first_and_paginates() {
        let mut store = SqliteStore::open_in_memory().unwrap();
        let mut registry = store.load_registry().unwrap();
        let t0 = Utc::now() - Duration::minutes(10);

        store
            .record_segment(&mut registry, "First", vec![1.0, 0.0, 0.0], None, t0)
            .unwrap();
        store
            .record_segment(
                &mut registry,
                "Second",
                vec![1.0, 0.0, 0.0],
                None,
                t0 + Duration::minutes(1),
            )
            .unwrap();
        store
            .record_segment(
                &mut registry,
                "Third",
                vec![1.0, 0.0, 0.0],
                None,
                t0 + Duration::minutes(2),
            )
            .unwrap();

        let all: Vec<String> = store
            .list_timeline(None)
            .unwrap()
            .into_iter()
            .map(|e| e.text)
            .collect();
        assert_eq!(all, vec!["Third", "Second", "First"]);

        let page1: Vec<String> = store
            .list_timeline_page(None, Some(2), 0)
            .unwrap()
            .into_iter()
            .map(|e| e.text)
            .collect();
        assert_eq!(page1, vec!["Third", "Second"]);

        let page2: Vec<String> = store
            .list_timeline_page(None, Some(2), 2)
            .unwrap()
            .into_iter()
            .map(|e| e.text)
            .collect();
        assert_eq!(page2, vec!["First"]);
    }
}
