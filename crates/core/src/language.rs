//! Deterministic language identification policy for short clips and code-switching.

use chrono::{DateTime, Duration, Utc};

/// Minimum clip duration (seconds) required to trust per-clip language detection.
pub const DEFAULT_LANG_MIN_SECS: f32 = 3.0;

/// Minimum renormalized detection probability required to trust per-clip language detection.
pub const DEFAULT_LANG_MIN_PROB: f32 = 0.6;

/// Maximum age (seconds) of a previous clip's language to inherit (2 minutes).
pub const DEFAULT_LANG_HISTORY_SECS: i64 = 120;

#[derive(Debug, Clone, PartialEq)]
pub struct LanguagePolicy {
    pub allowed: Vec<String>,
    pub min_secs: f32,
    pub min_prob: f32,
    pub history_window_secs: i64,
}

impl Default for LanguagePolicy {
    fn default() -> Self {
        Self {
            allowed: vec!["ca".to_string(), "es".to_string(), "en".to_string()],
            min_secs: DEFAULT_LANG_MIN_SECS,
            min_prob: DEFAULT_LANG_MIN_PROB,
            history_window_secs: DEFAULT_LANG_HISTORY_SECS,
        }
    }
}

impl LanguagePolicy {
    pub fn primary(&self) -> String {
        self.allowed
            .first()
            .cloned()
            .unwrap_or_else(|| "ca".to_string())
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PreviousLanguage {
    pub language: String,
    pub at: DateTime<Utc>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LanguageSource {
    Detected,
    Inherited,
    Primary,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LanguageDecision {
    pub language: String,
    pub source: LanguageSource,
}

/// Decides which language to use for a clip given its duration, detected language/probability,
/// and the most recent clip's language.
pub fn decide_language(
    policy: &LanguagePolicy,
    duration_secs: f32,
    detected_lang: Option<&str>,
    detected_prob: Option<f32>,
    previous: Option<&PreviousLanguage>,
    now: DateTime<Utc>,
) -> LanguageDecision {
    if let [only] = policy.allowed.as_slice() {
        return LanguageDecision {
            language: only.clone(),
            source: LanguageSource::Primary,
        };
    }

    if duration_secs >= policy.min_secs
        && let Some(raw_lang) = detected_lang
    {
        let norm = raw_lang.trim().to_ascii_lowercase();
        let prob = detected_prob.unwrap_or(0.0);
        if prob >= policy.min_prob && policy.allowed.iter().any(|l| l == &norm) {
            return LanguageDecision {
                language: norm,
                source: LanguageSource::Detected,
            };
        }
    }

    if let Some(prev) = previous {
        let elapsed = now - prev.at;
        let prev_norm = prev.language.trim().to_ascii_lowercase();
        if elapsed >= Duration::zero()
            && elapsed <= Duration::seconds(policy.history_window_secs.max(0))
            && policy.allowed.iter().any(|l| l == &prev_norm)
        {
            return LanguageDecision {
                language: prev_norm,
                source: LanguageSource::Inherited,
            };
        }
    }

    LanguageDecision {
        language: policy.primary(),
        source: LanguageSource::Primary,
    }
}
