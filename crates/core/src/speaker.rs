//! Deterministic speaker voiceprint matching, clustering, sliding-window separation, and labeling.

use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Default cosine-similarity threshold for automatic speaker match (WeSpeaker CAM++).
pub const DEFAULT_MATCH_THRESHOLD: f32 = 0.55;

/// Default cosine-similarity threshold for a labeled-speaker suggestion (`Alice?`).
pub const DEFAULT_SUGGESTION_THRESHOLD: f32 = 0.40;

/// Sliding-window duration (seconds) for multi-speaker separation within longer clips.
pub const WINDOW_SECS: f32 = 3.0;

/// Sliding-window hop (seconds) between consecutive windows.
pub const HOP_SECS: f32 = 1.5;

/// Clips up to this duration (seconds) are embedded as a single voice to avoid over-fragmentation.
pub const SINGLE_VOICE_MAX_SECS: f32 = 5.0;

/// Intra-clip cosine similarity threshold for merging sliding windows of the same voice.
pub const INTRA_CLIP_MERGE_THRESHOLD: f32 = 0.45;

/// Minimum clip duration (seconds) required to extract a reliable voice embedding.
pub const MIN_SPEECH_SECS: f32 = 0.8;

pub type Embedding = Vec<f32>;

#[derive(Debug, Error, PartialEq, Eq)]
pub enum SpeakerError {
    #[error("embedding cannot be empty or zero-norm")]
    InvalidEmbedding,
    #[error("embedding dimension mismatch: expected {expected}, got {actual}")]
    DimensionMismatch { expected: usize, actual: usize },
    #[error("speaker cluster `{0}` not found")]
    ClusterNotFound(String),
    #[error("speaker display name cannot be empty")]
    EmptyName,
}

/// Computes cosine similarity in `[-1.0, 1.0]` between two non-zero embeddings.
pub fn cosine_similarity(a: &[f32], b: &[f32]) -> Result<f32, SpeakerError> {
    if a.is_empty() || b.is_empty() {
        return Err(SpeakerError::InvalidEmbedding);
    }
    if a.len() != b.len() {
        return Err(SpeakerError::DimensionMismatch {
            expected: a.len(),
            actual: b.len(),
        });
    }
    let mut dot = 0.0_f64;
    let mut na = 0.0_f64;
    let mut nb = 0.0_f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        if !x.is_finite() || !y.is_finite() {
            return Err(SpeakerError::InvalidEmbedding);
        }
        let xd = f64::from(x);
        let yd = f64::from(y);
        dot += xd * yd;
        na += xd * xd;
        nb += yd * yd;
    }
    if na == 0.0 || nb == 0.0 {
        return Err(SpeakerError::InvalidEmbedding);
    }
    Ok((dot / (na.sqrt() * nb.sqrt())).clamp(-1.0, 1.0) as f32)
}

/// L2-normalizes a non-zero embedding.
pub fn normalize_embedding(emb: &[f32]) -> Result<Embedding, SpeakerError> {
    if emb.is_empty() || emb.iter().any(|v| !v.is_finite()) {
        return Err(SpeakerError::InvalidEmbedding);
    }
    let norm = emb.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>().sqrt();
    if norm == 0.0 {
        return Err(SpeakerError::InvalidEmbedding);
    }
    Ok(emb.iter().map(|&v| (f64::from(v) / norm) as f32).collect())
}

/// Computes the L2-normalized mean centroid of a non-empty list of embeddings.
pub fn mean_embedding(embeddings: &[Embedding]) -> Result<Embedding, SpeakerError> {
    let first = embeddings.first().ok_or(SpeakerError::InvalidEmbedding)?;
    let dim = first.len();
    if dim == 0 {
        return Err(SpeakerError::InvalidEmbedding);
    }
    let mut sum = vec![0.0_f64; dim];
    for emb in embeddings {
        let norm = normalize_embedding(emb)?;
        if norm.len() != dim {
            return Err(SpeakerError::DimensionMismatch {
                expected: dim,
                actual: norm.len(),
            });
        }
        for (acc, &v) in sum.iter_mut().zip(norm.iter()) {
            *acc += f64::from(v);
        }
    }
    let avg: Vec<f32> = sum.into_iter().map(|s| (s / embeddings.len() as f64) as f32).collect();
    normalize_embedding(&avg)
}

/// A single voice detected inside a clip after clustering sliding-window embeddings.
#[derive(Debug, Clone, PartialEq)]
pub struct DetectedVoice {
    pub start_secs: f32,
    pub end_secs: f32,
    pub embedding: Embedding,
}

/// Groups consecutive/similar sliding-window `(start_secs, end_secs, embedding)` samples from
/// a single clip into distinct participating voices.
pub fn cluster_window_embeddings(
    windows: &[(f32, f32, Embedding)],
    merge_threshold: f32,
) -> Result<Vec<DetectedVoice>, SpeakerError> {
    struct LocalCluster {
        start_secs: f32,
        end_secs: f32,
        embeddings: Vec<Embedding>,
        centroid: Embedding,
    }

    let mut clusters: Vec<LocalCluster> = Vec::new();
    for (start, end, emb) in windows {
        let norm = normalize_embedding(emb)?;
        let mut best_idx = None;
        let mut best_sim = f32::NEG_INFINITY;
        for (idx, c) in clusters.iter().enumerate() {
            let sim = cosine_similarity(&norm, &c.centroid)?;
            if sim > best_sim {
                best_sim = sim;
                best_idx = Some(idx);
            }
        }
        if let Some(idx) = best_idx
            && best_sim >= merge_threshold
        {
            let c = &mut clusters[idx];
            c.start_secs = c.start_secs.min(*start);
            c.end_secs = c.end_secs.max(*end);
            c.embeddings.push(norm);
            c.centroid = mean_embedding(&c.embeddings)?;
        } else {
            clusters.push(LocalCluster {
                start_secs: *start,
                end_secs: *end,
                centroid: norm.clone(),
                embeddings: vec![norm],
            });
        }
    }

    Ok(clusters
        .into_iter()
        .map(|c| DetectedVoice {
            start_secs: c.start_secs,
            end_secs: c.end_secs,
            embedding: c.centroid,
        })
        .collect())
}

/// A persisted speaker voiceprint cluster (either labeled like `"Alice"` or `"Unknown #N"`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SpeakerCluster {
    pub id: String,
    pub display_name: Option<String>,
    pub centroid: Embedding,
    pub sample_count: usize,
}

impl SpeakerCluster {
    pub fn label(&self) -> &str {
        self.display_name
            .as_deref()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or(&self.id)
    }

    pub fn is_labeled(&self) -> bool {
        self.display_name
            .as_deref()
            .is_some_and(|s| !s.trim().is_empty())
    }
}

/// Result of matching a detected voice embedding against the speaker registry.
#[derive(Debug, Clone, PartialEq)]
pub struct MatchOutcome {
    pub speaker_id: String,
    pub speaker_label: String,
    pub suggested_name: Option<String>,
    pub confidence: f32,
}

/// Deterministic in-memory speaker registry for clustering, matching, and labeling.
#[derive(Debug, Clone)]
pub struct SpeakerRegistry {
    clusters: Vec<SpeakerCluster>,
    match_threshold: f32,
    suggestion_threshold: f32,
    next_unknown_num: usize,
}

impl Default for SpeakerRegistry {
    fn default() -> Self {
        Self::new(DEFAULT_MATCH_THRESHOLD, DEFAULT_SUGGESTION_THRESHOLD)
    }
}

impl SpeakerRegistry {
    pub fn new(match_threshold: f32, suggestion_threshold: f32) -> Self {
        Self {
            clusters: Vec::new(),
            match_threshold,
            suggestion_threshold,
            next_unknown_num: 1,
        }
    }

    pub fn from_clusters(
        clusters: Vec<SpeakerCluster>,
        match_threshold: f32,
        suggestion_threshold: f32,
    ) -> Self {
        let max_num = clusters
            .iter()
            .filter_map(|c| c.id.strip_prefix("Unknown #"))
            .filter_map(|n| n.parse::<usize>().ok())
            .max()
            .unwrap_or(0);
        Self {
            clusters,
            match_threshold,
            suggestion_threshold,
            next_unknown_num: max_num + 1,
        }
    }

    pub fn clusters(&self) -> &[SpeakerCluster] {
        &self.clusters
    }

    /// Matches an embedding against known/unknown clusters, updating the matched centroid
    /// or creating a new `Unknown #N` cluster if no match meets `match_threshold`.
    pub fn match_or_create(&mut self, embedding: Embedding) -> Result<MatchOutcome, SpeakerError> {
        let norm = normalize_embedding(&embedding)?;

        let mut best_all: Option<(usize, f32)> = None;
        let mut best_labeled: Option<(usize, f32)> = None;

        for (idx, cluster) in self.clusters.iter().enumerate() {
            let sim = cosine_similarity(&norm, &cluster.centroid)?;
            if best_all.is_none_or(|(_, best)| sim > best) {
                best_all = Some((idx, sim));
            }
            if cluster.is_labeled() && best_labeled.is_none_or(|(_, best)| sim > best) {
                best_labeled = Some((idx, sim));
            }
        }

        // Prefer a matching labeled speaker over an unlabeled cluster so old Unknowns
        // never steal new clips from an already-labeled person.
        let chosen = best_labeled
            .filter(|&(_, sim)| sim >= self.match_threshold)
            .or_else(|| best_all.filter(|&(_, sim)| sim >= self.match_threshold));

        if let Some((idx, sim)) = chosen {
            let cluster = &mut self.clusters[idx];
            let prev_n = cluster.sample_count as f64;
            let new_n = prev_n + 1.0;
            let updated: Vec<f32> = cluster
                .centroid
                .iter()
                .zip(norm.iter())
                .map(|(&c, &v)| ((f64::from(c) * prev_n + f64::from(v)) / new_n) as f32)
                .collect();
            cluster.centroid = normalize_embedding(&updated)?;
            cluster.sample_count += 1;

            let speaker_id = cluster.id.clone();
            let speaker_label = cluster.label().to_string();
            let is_labeled = cluster.is_labeled();

            let suggested_name = if !is_labeled {
                best_labeled
                    .filter(|&(_, s)| s >= self.suggestion_threshold)
                    .map(|(l_idx, _)| self.clusters[l_idx].label().to_string())
            } else {
                None
            };

            return Ok(MatchOutcome {
                speaker_id,
                speaker_label,
                suggested_name,
                confidence: sim,
            });
        }

        let id = format!("Unknown #{}", self.next_unknown_num);
        self.next_unknown_num += 1;
        let suggested_name = best_labeled
            .filter(|&(_, s)| s >= self.suggestion_threshold)
            .map(|(l_idx, _)| self.clusters[l_idx].label().to_string());
        let confidence = best_labeled.map(|(_, s)| s).unwrap_or(0.0);

        self.clusters.push(SpeakerCluster {
            id: id.clone(),
            display_name: None,
            centroid: norm,
            sample_count: 1,
        });

        Ok(MatchOutcome {
            speaker_id: id.clone(),
            speaker_label: id,
            suggested_name,
            confidence,
        })
    }

    /// Labels `cluster_id` with `name`. If another cluster already has `name` (case-insensitive),
    /// merges `cluster_id` into it and returns `(target_cluster_id, merged_from_id)`.
    pub fn label_or_merge(
        &mut self,
        cluster_id: &str,
        name: &str,
    ) -> Result<(String, Option<String>), SpeakerError> {
        let trimmed = name.trim();
        if trimmed.is_empty() {
            return Err(SpeakerError::EmptyName);
        }
        let src_idx = self
            .clusters
            .iter()
            .position(|c| c.id == cluster_id)
            .ok_or_else(|| SpeakerError::ClusterNotFound(cluster_id.to_string()))?;

        let existing_target = self.clusters.iter().position(|c| {
            c.id != cluster_id
                && c.display_name
                    .as_deref()
                    .is_some_and(|dn| dn.eq_ignore_ascii_case(trimmed))
        });

        if let Some(dst_idx) = existing_target {
            let src = self.clusters[src_idx].clone();
            let dst = &mut self.clusters[dst_idx];
            let total = (dst.sample_count + src.sample_count) as f64;
            let merged: Vec<f32> = dst
                .centroid
                .iter()
                .zip(src.centroid.iter())
                .map(|(&d, &s)| {
                    ((f64::from(d) * dst.sample_count as f64
                        + f64::from(s) * src.sample_count as f64)
                        / total) as f32
                })
                .collect();
            dst.centroid = normalize_embedding(&merged)?;
            dst.sample_count += src.sample_count;
            let target_id = dst.id.clone();
            self.clusters.remove(src_idx);
            Ok((target_id, Some(src.id)))
        } else {
            self.clusters[src_idx].display_name = Some(trimmed.to_string());
            Ok((cluster_id.to_string(), None))
        }
    }
}
