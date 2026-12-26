//! SQLite metadata store for persisted audio clips.

use std::path::Path;

use chrono::{DateTime, SecondsFormat, Utc};
use murmur_core::clip::{Clip, ClipStatus};
use rusqlite::{Connection, OptionalExtension, params};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum DbError {
    #[error("sqlite error: {0}")]
    Sqlite(#[from] rusqlite::Error),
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
pub struct StoredClip {
    pub clip: Clip,
    pub storage_key: String,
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
            ",
        )?;
        Ok(())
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
                |row| {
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
                },
            )
            .optional()
            .map_err(DbError::from)
    }

    /// Lists clips whose `captured_at` falls in `[start_utc, end_utc)`, ordered chronologically.
    pub fn list_clips_in_range(
        &self,
        start_utc: DateTime<Utc>,
        end_utc: DateTime<Utc>,
    ) -> Result<Vec<Clip>, DbError> {
        let start_str = start_utc.to_rfc3339_opts(SecondsFormat::Millis, true);
        let end_str = end_utc.to_rfc3339_opts(SecondsFormat::Millis, true);

        let mut stmt = self.conn.prepare(
            "SELECT id, content_type, size_bytes, captured_at, uploaded_at,
                    duration_ms, mean_rms, tz_offset_minutes, status
             FROM clips
             WHERE captured_at >= ?1 AND captured_at < ?2
             ORDER BY captured_at ASC, id ASC",
        )?;

        let rows = stmt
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

        Ok(rows)
    }

    pub fn delete_clip(&self, clip_id: &str) -> Result<bool, DbError> {
        let affected = self
            .conn
            .execute("DELETE FROM clips WHERE id = ?1", params![clip_id])?;
        Ok(affected > 0)
    }
}
