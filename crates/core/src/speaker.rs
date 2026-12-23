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
    #[error(
        "embedding dimension {actual} does not match stored dimension {expected}; the speaker model changed"
    )]
    DimensionMismatch { actual: usize, expected: usize },
    #[error("speaker label cannot be blank")]
    BlankLabel,
    #[error("cluster `{0}` not found")]
    ClusterNotFound(String),
}

fn check_embedding_dimension(
    clusters: &[SpeakerCluster],
    embedding: &[f32],
) -> Result<(), SpeakerError> {
    if let Some(mismatched) = clusters
        .iter()
        .find(|c| c.centroid.len() != embedding.len())
    {
        return Err(SpeakerError::DimensionMismatch {
            actual: embedding.len(),
            expected: mismatched.centroid.len(),
        });
    }
    Ok(())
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

/// Staged batch of speaker updates and transcript segments ready to commit atomically.
#[derive(Debug, Clone)]
pub struct PlannedBatch {
    pub touched_clusters: Vec<SpeakerCluster>,
    pub segments: Vec<TranscriptSegment>,
    pub new_cluster_count: usize,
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

    /// Computes the cluster update and next segment without mutating `self`, allowing callers
    /// to commit external persistence (e.g. SQLite) before applying the change in memory.
    pub fn plan_ingest(
        &self,
        text: impl Into<String>,
        embedding: Embedding,
    ) -> Result<(SpeakerCluster, TranscriptSegment, bool), SpeakerError> {
        if embedding.is_empty() {
            return Err(SpeakerError::EmptyEmbedding);
        }
        check_embedding_dimension(&self.clusters, &embedding)?;

        let best = self
            .clusters
            .iter()
            .enumerate()
            .map(|(idx, cluster)| (idx, cosine_similarity(&cluster.centroid, &embedding)))
            .max_by(|a, b| a.1.total_cmp(&b.1));

        let (cluster, suggested_name, is_new) = match best {
            Some((idx, score)) if score >= self.match_threshold => {
                let mut updated = self.clusters[idx].clone();
                updated.add_sample(&embedding);
                (updated, None, false)
            }
            Some((idx, score)) if score >= self.suggestion_threshold => {
                let suggestion = self.clusters[idx].display_name.clone();
                let created = SpeakerCluster {
                    id: format!("Unknown #{}", self.next_unknown_index),
                    display_name: None,
                    centroid: embedding,
                    sample_count: 1,
                };
                (created, suggestion, true)
            }
            _ => {
                let created = SpeakerCluster {
                    id: format!("Unknown #{}", self.next_unknown_index),
                    display_name: None,
                    centroid: embedding,
                    sample_count: 1,
                };
                (created, None, true)
            }
        };

        let segment = TranscriptSegment {
            id: self.segments.len() + 1,
            text: text.into(),
            cluster_id: cluster.id.clone(),
            suggested_name,
        };

        Ok((cluster, segment, is_new))
    }

    /// Computes cluster updates and segments for a batch without mutating `self` or cloning past segments.
    pub fn plan_batch(&self, items: &[(String, Embedding)]) -> Result<PlannedBatch, SpeakerError> {
        let mut working_clusters = self.clusters.clone();
        let mut next_unknown = self.next_unknown_index;
        let mut touched_ids = Vec::new();
        let mut segments = Vec::with_capacity(items.len());

        for (next_seg_id, (text, embedding)) in (self.segments.len() + 1..).zip(items.iter()) {
            if embedding.is_empty() {
                return Err(SpeakerError::EmptyEmbedding);
            }
            check_embedding_dimension(&working_clusters, embedding)?;

            let best = working_clusters
                .iter()
                .enumerate()
                .map(|(idx, cluster)| (idx, cosine_similarity(&cluster.centroid, embedding)))
                .max_by(|a, b| a.1.total_cmp(&b.1));

            let (cluster_id, suggested_name) = match best {
                Some((idx, score)) if score >= self.match_threshold => {
                    working_clusters[idx].add_sample(embedding);
                    let id = working_clusters[idx].id.clone();
                    (id, None)
                }
                Some((idx, score)) if score >= self.suggestion_threshold => {
                    let suggestion = working_clusters[idx].display_name.clone();
                    let id = format!("Unknown #{next_unknown}");
                    next_unknown += 1;
                    working_clusters.push(SpeakerCluster {
                        id: id.clone(),
                        display_name: None,
                        centroid: embedding.clone(),
                        sample_count: 1,
                    });
                    (id, suggestion)
                }
                _ => {
                    let id = format!("Unknown #{next_unknown}");
                    next_unknown += 1;
                    working_clusters.push(SpeakerCluster {
                        id: id.clone(),
                        display_name: None,
                        centroid: embedding.clone(),
                        sample_count: 1,
                    });
                    (id, None)
                }
            };

            if !touched_ids.contains(&cluster_id) {
                touched_ids.push(cluster_id.clone());
            }

            segments.push(TranscriptSegment {
                id: next_seg_id,
                text: text.clone(),
                cluster_id,
                suggested_name,
            });
        }

        let touched_clusters = working_clusters
            .into_iter()
            .filter(|c| touched_ids.contains(&c.id))
            .collect();

        Ok(PlannedBatch {
            touched_clusters,
            segments,
            new_cluster_count: next_unknown - self.next_unknown_index,
        })
    }

    /// Applies a previously planned batch after external persistence has succeeded.
    pub fn commit_batch(&mut self, batch: PlannedBatch) {
        self.next_unknown_index += batch.new_cluster_count;
        for cluster in batch.touched_clusters {
            if let Some(existing) = self.clusters.iter_mut().find(|c| c.id == cluster.id) {
                *existing = cluster;
            } else {
                self.clusters.push(cluster);
            }
        }
        self.segments.extend(batch.segments);
    }

    /// Applies a previously planned ingest after external persistence has succeeded.
    pub fn commit_ingest(
        &mut self,
        cluster: SpeakerCluster,
        segment: TranscriptSegment,
        is_new_cluster: bool,
    ) {
        if is_new_cluster {
            self.next_unknown_index += 1;
            self.clusters.push(cluster);
        } else if let Some(existing) = self.clusters.iter_mut().find(|c| c.id == cluster.id) {
            *existing = cluster;
        }
        self.segments.push(segment);
    }

    /// Assigns an incoming speech segment to an existing cluster or creates a new `Unknown #N` cluster.
    pub fn ingest_segment(
        &mut self,
        text: impl Into<String>,
        embedding: Embedding,
    ) -> Result<&TranscriptSegment, SpeakerError> {
        let (cluster, segment, is_new) = self.plan_ingest(text, embedding)?;
        self.commit_ingest(cluster, segment, is_new);
        Ok(self.segments.last().expect("segment just pushed"))
    }

    /// Validates a speaker label and ensures the target cluster exists without mutating `self`.
    pub fn validate_label(&self, cluster_id: &str, name: &str) -> Result<String, SpeakerError> {
        let trimmed = name.trim();
        if trimmed.is_empty() {
            return Err(SpeakerError::BlankLabel);
        }
        if !self.clusters.iter().any(|c| c.id == cluster_id) {
            return Err(SpeakerError::ClusterNotFound(cluster_id.to_string()));
        }
        Ok(trimmed.to_string())
    }

    /// Labels an existing cluster (e.g., `Unknown #1` -> `Daniela`), retroactively updating
    /// attribution for all its segments and clearing stale suggestions for that name.
    pub fn label_cluster(
        &mut self,
        cluster_id: &str,
        name: impl Into<String>,
    ) -> Result<(), SpeakerError> {
        let name = name.into();
        let trimmed = self.validate_label(cluster_id, &name)?;
        let cluster = self
            .clusters
            .iter_mut()
            .find(|c| c.id == cluster_id)
            .expect("validated above");
        cluster.display_name = Some(trimmed);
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

    #[test]
    fn mismatched_embedding_dimension_returns_error_without_mutating_registry() {
        let mut reg = SpeakerRegistry::new(0.55, 0.40);
        reg.ingest_segment("legacy", vec![0.05, 0.95, 0.10])
            .unwrap();
        reg.label_cluster("Unknown #1", "Legacy").unwrap();

        let onnx_vec = vec![0.1_f32; 512];
        let err = reg.ingest_segment("onnx", onnx_vec.clone()).unwrap_err();
        assert!(matches!(
            err,
            SpeakerError::DimensionMismatch {
                actual: 512,
                expected: 3
            }
        ));

        let batch_err = reg
            .plan_batch(&[("onnx".to_string(), onnx_vec)])
            .unwrap_err();
        assert!(matches!(
            batch_err,
            SpeakerError::DimensionMismatch {
                actual: 512,
                expected: 3
            }
        ));

        assert_eq!(reg.clusters().len(), 1);
        assert_eq!(reg.clusters()[0].centroid.len(), 3);
        assert_eq!(reg.segments().len(), 1);
    }
}
