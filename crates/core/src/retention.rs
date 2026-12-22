//! Audio retention policy evaluation.

use chrono::{DateTime, Duration, Utc};
use serde::{Deserialize, Serialize};

/// Default audio retention window in days.
pub const DEFAULT_RETENTION_DAYS: i64 = 30;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RetentionPolicy {
    pub enabled: bool,
    pub max_age_days: i64,
}

impl Default for RetentionPolicy {
    fn default() -> Self {
        Self {
            enabled: true,
            max_age_days: DEFAULT_RETENTION_DAYS,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ClipRecord {
    pub id: String,
    pub recorded_at: DateTime<Utc>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RetentionEvaluation {
    pub expired_ids: Vec<String>,
    pub retained_ids: Vec<String>,
}

impl RetentionPolicy {
    /// Returns `true` when newly transcribed audio should be deleted immediately.
    pub fn should_delete_immediately(&self) -> bool {
        !self.enabled
    }

    /// Evaluates which stored clips have exceeded `max_age_days` relative to `now`.
    pub fn evaluate(&self, clips: &[ClipRecord], now: DateTime<Utc>) -> RetentionEvaluation {
        let cutoff = now - Duration::days(self.max_age_days);
        let mut expired_ids = Vec::new();
        let mut retained_ids = Vec::new();

        for clip in clips {
            if !self.enabled || clip.recorded_at < cutoff {
                expired_ids.push(clip.id.clone());
            } else {
                retained_ids.push(clip.id.clone());
            }
        }

        RetentionEvaluation {
            expired_ids,
            retained_ids,
        }
    }
}
