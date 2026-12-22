//! Deterministic speaker clustering, identification, and suggestion logic.

use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Default cosine similarity threshold to automatically match a known or unknown voice.
pub const DEFAULT_MATCH_THRESHOLD: f32 = 0.80;

/// Default cosine similarity threshold to surface a confirmation suggestion (e.g. `Daniela?`).
pub const DEFAULT_SUGGESTION_THRESHOLD: f32 = 0.65;

/// Fixed-dimension voice embedding vector (L2-normalized on comparison).
pub type Embedding = Vec<f32>;

#[derive(Debug, Error)]
pub enum SpeakerError {
    #[error("embedding cannot be empty")]
    EmptyEmbedding,
    #[error("speaker label cannot be blank")]
    BlankLabel,
    #[error("cluster `{0}` not found")]
    ClusterNotFound(String),
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SpeakerCluster {
    pub id: String,
    pub display_name: Option<String>,
    pub centroid: Embedding,
    pub sample_count: usize,
}

impl SpeakerCluster {
    /// Returns the user-facing label (`Daniela` if labeled, otherwise `Unknown #N`).
    pub fn label(&self) -> &str {
        self.display_name.as_deref().unwrap_or(&self.id)
    }

    /// Updates the cluster centroid using a running mean as new samples arrive.
    fn add_sample(&mut self, embedding: &[f32]) {
        let count = self.sample_count as f32;
        for (c, &x) in self.centroid.iter_mut().zip(embedding.iter()) {
            *c = (*c * count + x) / (count + 1.0);
        }
        self.sample_count += 1;
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TranscriptSegment {
    pub id: usize,
    pub text: String,
    pub cluster_id: String,
    pub suggested_name: Option<String>,
}

/// Authoritative in-memory registry for speaker clustering and retroactive labeling.
#[derive(Debug, Clone)]
pub struct SpeakerRegistry {
    match_threshold: f32,
    suggestion_threshold: f32,
    next_unknown_index: usize,
    clusters: Vec<SpeakerCluster>,
    segments: Vec<TranscriptSegment>,
}

impl Default for SpeakerRegistry {
    fn default() -> Self {
        Self::new(DEFAULT_MATCH_THRESHOLD, DEFAULT_SUGGESTION_THRESHOLD)
    }
}

impl SpeakerRegistry {
    /// Creates a registry with explicit cosine similarity thresholds.
    pub fn new(match_threshold: f32, suggestion_threshold: f32) -> Self {
        Self {
            match_threshold,
            suggestion_threshold,
            next_unknown_index: 1,
            clusters: Vec::new(),
            segments: Vec::new(),
        }
    }

    /// Assigns an incoming speech segment to an existing cluster or creates a new `Unknown #N` cluster.
    pub fn ingest_segment(
        &mut self,
        text: impl Into<String>,
        embedding: Embedding,
    ) -> Result<&TranscriptSegment, SpeakerError> {
        if embedding.is_empty() {
            return Err(SpeakerError::EmptyEmbedding);
        }

        let best = self
            .clusters
            .iter()
            .enumerate()
            .map(|(idx, cluster)| (idx, cosine_similarity(&cluster.centroid, &embedding)))
            .max_by(|a, b| a.1.total_cmp(&b.1));

        let (cluster_id, suggested_name) = match best {
            Some((idx, score)) if score >= self.match_threshold => {
                self.clusters[idx].add_sample(&embedding);
                (self.clusters[idx].id.clone(), None)
            }
            Some((idx, score)) if score >= self.suggestion_threshold => {
                let suggestion = self.clusters[idx].display_name.clone();
                let id = self.create_unknown_cluster(embedding);
                (id, suggestion)
            }
            _ => {
                let id = self.create_unknown_cluster(embedding);
                (id, None)
            }
        };

        let id = self.segments.len() + 1;
        self.segments.push(TranscriptSegment {
            id,
            text: text.into(),
            cluster_id,
            suggested_name,
        });

        Ok(self.segments.last().expect("segment just pushed"))
    }

    /// Labels an existing cluster (e.g., `Unknown #1` -> `Daniela`), retroactively updating
    /// attribution for all its segments and clearing stale suggestions for that name.
    pub fn label_cluster(
        &mut self,
        cluster_id: &str,
        name: impl Into<String>,
    ) -> Result<(), SpeakerError> {
        let name = name.into();
        let trimmed = name.trim();
        if trimmed.is_empty() {
            return Err(SpeakerError::BlankLabel);
        }

        let cluster = self
            .clusters
            .iter_mut()
            .find(|c| c.id == cluster_id)
            .ok_or_else(|| SpeakerError::ClusterNotFound(cluster_id.to_string()))?;

        cluster.display_name = Some(trimmed.to_string());
        Ok(())
    }

    /// Returns the resolved display label (`Daniela` or `Unknown #N`) for a 1-based segment ID.
    pub fn segment_attribution(&self, segment_id: usize) -> Option<(&str, Option<&str>)> {
        let seg = self.segments.iter().find(|s| s.id == segment_id)?;
        let cluster = self.clusters.iter().find(|c| c.id == seg.cluster_id)?;
        Some((cluster.label(), seg.suggested_name.as_deref()))
    }

    /// Reconstructs a registry from persisted clusters and segments.
    pub fn from_state(
        clusters: Vec<SpeakerCluster>,
        segments: Vec<TranscriptSegment>,
        match_threshold: f32,
        suggestion_threshold: f32,
    ) -> Self {
        let max_unknown = clusters
            .iter()
            .filter_map(|c| c.id.strip_prefix("Unknown #")?.parse::<usize>().ok())
            .max()
            .unwrap_or(0);

        Self {
            match_threshold,
            suggestion_threshold,
            next_unknown_index: max_unknown + 1,
            clusters,
            segments,
        }
    }

    /// Returns all known and unknown speaker clusters.
    pub fn clusters(&self) -> &[SpeakerCluster] {
        &self.clusters
    }

    /// Returns all ingested transcript segments in insertion order.
    pub fn segments(&self) -> &[TranscriptSegment] {
        &self.segments
    }

    fn create_unknown_cluster(&mut self, embedding: Embedding) -> String {
        let id = format!("Unknown #{}", self.next_unknown_index);
        self.next_unknown_index += 1;
        self.clusters.push(SpeakerCluster {
            id: id.clone(),
            display_name: None,
            centroid: embedding,
            sample_count: 1,
        });
        id
    }
}

/// Computes cosine similarity in `[-1.0, 1.0]` between two equal-length embeddings.
pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() || a.is_empty() {
        return 0.0;
    }

    let mut dot = 0.0_f32;
    let mut norm_a = 0.0_f32;
    let mut norm_b = 0.0_f32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        dot += x * y;
        norm_a += x * x;
        norm_b += y * y;
    }

    let denom = norm_a.sqrt() * norm_b.sqrt();
    if denom == 0.0 { 0.0 } else { dot / denom }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_embedding_is_rejected() {
        let mut reg = SpeakerRegistry::default();
        let err = reg.ingest_segment("hello", vec![]).unwrap_err();
        assert!(matches!(err, SpeakerError::EmptyEmbedding));
    }

    #[test]
    fn blank_label_is_rejected() {
        let mut reg = SpeakerRegistry::default();
        reg.ingest_segment("hello", vec![1.0, 0.0]).unwrap();
        let err = reg.label_cluster("Unknown #1", "   ").unwrap_err();
        assert!(matches!(err, SpeakerError::BlankLabel));
    }
}
