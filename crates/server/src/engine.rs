//! Stateless audio processing engine boundary and in-process implementation.
//!
//! Contract specification: `docs/engine-contract.md`.

use std::sync::{Arc, Mutex};
use std::time::Instant;

use murmur_core::speaker::Embedding;
use serde::{Deserialize, Serialize};

use crate::pipeline::{
    DEFAULT_ALLOWED_LANGUAGES, Diarizer, MIN_DIARIZED_TURN_SECS, NoopDiarizer, PipelineError,
    SpeakerEmbedder, TARGET_SAMPLE_RATE, Transcriber, VoiceActivityDetector, compute_audio_stats,
    decode_audio_bytes_16khz_mono, resolve_non_overlapping_turns,
};

/// Current engine output contract version.
pub const ENGINE_SCHEMA_VERSION: u32 = 1;

fn default_allowed_languages() -> Vec<String> {
    DEFAULT_ALLOWED_LANGUAGES
        .iter()
        .map(|s| (*s).to_string())
        .collect()
}

/// Per-request options passed from the server to the stateless engine.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EngineOptions {
    #[serde(default)]
    pub language_hint: Option<String>,
    #[serde(default = "default_allowed_languages")]
    pub allowed_languages: Vec<String>,
}

impl Default for EngineOptions {
    fn default() -> Self {
        Self {
            language_hint: None,
            allowed_languages: default_allowed_languages(),
        }
    }
}

/// Raw audio bytes and per-request options supplied to [`Engine::process`].
#[derive(Debug, Clone)]
pub struct EngineInput {
    pub audio_bytes: Vec<u8>,
    pub content_type: Option<String>,
    pub options: EngineOptions,
}

/// Decoded clip amplitude and duration metrics.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct AudioInfo {
    pub duration_secs: f32,
    pub rms: f32,
    pub peak: f32,
}

/// Single diarized (or whole-clip) speech turn produced by the engine.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Turn {
    pub start_secs: f32,
    pub end_secs: f32,
    pub speaker_local: String,
    pub text: String,
    pub language: Option<String>,
    pub language_probability: Option<f32>,
    pub embedding: Embedding,
}

/// Structured output returned by [`Engine::process`] (`schema_version` = 1).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EngineOutput {
    pub schema_version: u32,
    pub audio: AudioInfo,
    pub is_speech: bool,
    pub turns: Vec<Turn>,
}

fn validate_embedding(embedding: &[f32]) -> Result<(), PipelineError> {
    if embedding.is_empty() {
        return Err(PipelineError::Embedding(
            "embedder returned an empty embedding".to_string(),
        ));
    }
    if embedding.iter().any(|v| !v.is_finite()) {
        return Err(PipelineError::Embedding(
            "embedder returned a non-finite value in embedding".to_string(),
        ));
    }
    Ok(())
}

/// Stateless audio processing boundary: raw audio bytes in -> structured data out.
pub trait Engine: Send + Sync {
    fn process(&self, input: EngineInput) -> Result<EngineOutput, PipelineError>;
}

/// In-process engine wrapping the existing VAD, diarizer, transcriber, and embedder pipeline.
pub struct InProcessEngine<V, T, E> {
    vad: V,
    transcriber: T,
    embedder: E,
    diarizer: Arc<dyn Diarizer>,
}

impl<V, T, E> InProcessEngine<V, T, E>
where
    V: VoiceActivityDetector,
    T: Transcriber,
    E: SpeakerEmbedder,
{
    pub fn new(vad: V, transcriber: T, embedder: E) -> Self {
        Self {
            vad,
            transcriber,
            embedder,
            diarizer: Arc::new(NoopDiarizer),
        }
    }

    pub fn with_diarizer(mut self, diarizer: Arc<dyn Diarizer>) -> Self {
        self.diarizer = diarizer;
        self
    }
}

impl<V, T, E> Engine for InProcessEngine<V, T, E>
where
    V: VoiceActivityDetector,
    T: Transcriber,
    E: SpeakerEmbedder,
{
    fn process(&self, input: EngineInput) -> Result<EngineOutput, PipelineError> {
        let started = Instant::now();
        let pcm = decode_audio_bytes_16khz_mono(&input.audio_bytes, input.content_type.as_deref())?;
        let stats = compute_audio_stats(&pcm);
        let audio = AudioInfo {
            duration_secs: stats.duration_secs,
            rms: stats.rms,
            peak: stats.peak,
        };
        let windows = self.vad.detect_speech(&pcm)?;
        let window_count = windows.len();
        if windows.is_empty() {
            return Ok(EngineOutput {
                schema_version: ENGINE_SCHEMA_VERSION,
                audio,
                is_speech: false,
                turns: Vec::new(),
            });
        }

        let mut turns = Vec::with_capacity(window_count);
        let mut current_hint = input.options.language_hint.clone();
        let allowed = &input.options.allowed_languages;

        for window in windows {
            let slice = &pcm[window.start..window.end];
            let window_offset_secs = window.start as f32 / TARGET_SAMPLE_RATE as f32;
            let window_duration = slice.len() as f32 / TARGET_SAMPLE_RATE as f32;

            if self.diarizer.is_noop() {
                let res = self.transcriber.transcribe_with_hint(
                    slice,
                    current_hint.as_deref(),
                    allowed,
                )?;
                if let Some(ref lang) = res.language {
                    current_hint = Some(lang.clone());
                }
                let trimmed = res.text.trim();
                if trimmed.is_empty() {
                    continue;
                }
                let embedding = self.embedder.extract_embedding(slice)?;
                validate_embedding(&embedding)?;
                turns.push(Turn {
                    start_secs: window_offset_secs,
                    end_secs: window_offset_secs + window_duration,
                    speaker_local: "SPEAKER_00".to_string(),
                    text: trimmed.to_string(),
                    language: res.language,
                    language_probability: res.language_probability,
                    embedding,
                });
                continue;
            }

            let raw_turns = self.diarizer.diarize(slice)?;
            let resolved =
                resolve_non_overlapping_turns(&raw_turns, window_duration, MIN_DIARIZED_TURN_SECS);

            for turn in resolved {
                let start_idx = ((turn.start_secs * TARGET_SAMPLE_RATE as f32).round() as usize)
                    .min(slice.len());
                let end_idx =
                    ((turn.end_secs * TARGET_SAMPLE_RATE as f32).round() as usize).min(slice.len());
                if end_idx <= start_idx {
                    continue;
                }
                let turn_slice = &slice[start_idx..end_idx];
                let res = self.transcriber.transcribe_with_hint(
                    turn_slice,
                    current_hint.as_deref(),
                    allowed,
                )?;
                if let Some(ref lang) = res.language {
                    current_hint = Some(lang.clone());
                }
                let trimmed = res.text.trim();
                if trimmed.is_empty() {
                    continue;
                }
                let embedding = self.embedder.extract_embedding(turn_slice)?;
                validate_embedding(&embedding)?;
                turns.push(Turn {
                    start_secs: window_offset_secs + turn.start_secs,
                    end_secs: window_offset_secs + turn.end_secs,
                    speaker_local: turn.local_label,
                    text: trimmed.to_string(),
                    language: res.language,
                    language_probability: res.language_probability,
                    embedding,
                });
            }
        }

        let total_chars: usize = turns.iter().map(|t| t.text.chars().count()).sum();
        let log_transcripts = matches!(
            std::env::var("MURMUR_LOG_TRANSCRIPTS").as_deref(),
            Ok("1") | Ok("true") | Ok("TRUE")
        );
        if log_transcripts {
            let preview: String = turns
                .first()
                .map(|t| t.text.chars().take(80).collect())
                .unwrap_or_else(|| "<empty/skipped>".to_string());
            eprintln!(
                "[pipeline] duration={:.2}s rms={:.4} peak={:.4} windows={} segments={} chars={} elapsed_ms={} preview={:?}",
                stats.duration_secs,
                stats.rms,
                stats.peak,
                window_count,
                turns.len(),
                total_chars,
                started.elapsed().as_millis(),
                preview
            );
        } else {
            eprintln!(
                "[pipeline] duration={:.2}s rms={:.4} peak={:.4} windows={} segments={} chars={} elapsed_ms={}",
                stats.duration_secs,
                stats.rms,
                stats.peak,
                window_count,
                turns.len(),
                total_chars,
                started.elapsed().as_millis(),
            );
        }

        Ok(EngineOutput {
            schema_version: ENGINE_SCHEMA_VERSION,
            audio,
            is_speech: true,
            turns,
        })
    }
}

/// Deterministic test engine returning a fixed [`EngineOutput`] and recording received options.
pub struct FakeEngine {
    output: EngineOutput,
    last_options: Mutex<Option<EngineOptions>>,
}

impl FakeEngine {
    pub fn new(output: EngineOutput) -> Self {
        Self {
            output,
            last_options: Mutex::new(None),
        }
    }

    pub fn last_options(&self) -> Option<EngineOptions> {
        self.last_options.lock().ok().and_then(|g| g.clone())
    }
}

impl Engine for FakeEngine {
    fn process(&self, input: EngineInput) -> Result<EngineOutput, PipelineError> {
        if let Ok(mut guard) = self.last_options.lock() {
            *guard = Some(input.options);
        }
        Ok(self.output.clone())
    }
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use super::*;
    use crate::pipeline::{TARGET_SAMPLE_RATE, WholeClipVad};

    #[test]
    fn engine_output_json_matches_v1_contract_fixture() {
        let fixture_path =
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/engine_output_v1.json");
        let fixture_str = std::fs::read_to_string(&fixture_path).unwrap();
        let expected: serde_json::Value = serde_json::from_str(&fixture_str).unwrap();

        let output = EngineOutput {
            schema_version: ENGINE_SCHEMA_VERSION,
            audio: AudioInfo {
                duration_secs: 2.5,
                rms: 0.125,
                peak: 0.5,
            },
            is_speech: true,
            turns: vec![
                Turn {
                    start_secs: 0.0,
                    end_secs: 1.25,
                    speaker_local: "SPEAKER_00".to_string(),
                    text: "The quick brown fox jumps over the lazy dog.".to_string(),
                    language: Some("en".to_string()),
                    language_probability: Some(0.875),
                    embedding: vec![0.5, 0.25, -0.5],
                },
                Turn {
                    start_secs: 1.25,
                    end_secs: 2.5,
                    speaker_local: "SPEAKER_01".to_string(),
                    text: "A synthetic second turn for contract testing.".to_string(),
                    language: Some("en".to_string()),
                    language_probability: None,
                    embedding: vec![-0.25, 0.5, 0.75],
                },
            ],
        };

        let actual = serde_json::to_value(&output).unwrap();
        assert_eq!(actual, expected);

        let roundtrip: EngineOutput = serde_json::from_str(&fixture_str).unwrap();
        assert_eq!(roundtrip, output);
    }

    #[test]
    fn fake_engine_returns_configured_output_and_records_options() {
        let expected = EngineOutput {
            schema_version: ENGINE_SCHEMA_VERSION,
            audio: AudioInfo {
                duration_secs: 1.0,
                rms: 0.0,
                peak: 0.0,
            },
            is_speech: false,
            turns: vec![],
        };
        let engine = FakeEngine::new(expected.clone());
        let opts = EngineOptions {
            language_hint: Some("ca".to_string()),
            allowed_languages: vec!["ca".to_string(), "es".to_string()],
        };
        let out = engine
            .process(EngineInput {
                audio_bytes: vec![],
                content_type: Some("audio/wav".to_string()),
                options: opts.clone(),
            })
            .unwrap();
        assert_eq!(out, expected);
        assert_eq!(engine.last_options(), Some(opts));
    }

    #[test]
    fn in_process_engine_marks_silence_as_non_speech_with_empty_turns() {
        struct PanicTranscriber;
        impl Transcriber for PanicTranscriber {
            fn transcribe(&self, _pcm_16khz: &[f32]) -> Result<String, PipelineError> {
                panic!("transcriber must not be called on silence");
            }
        }
        struct PanicEmbedder;
        impl SpeakerEmbedder for PanicEmbedder {
            fn extract_embedding(&self, _pcm_16khz: &[f32]) -> Result<Embedding, PipelineError> {
                panic!("embedder must not be called on silence");
            }
        }

        let mut buf = std::io::Cursor::new(Vec::new());
        let spec = hound::WavSpec {
            channels: 1,
            sample_rate: TARGET_SAMPLE_RATE,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        };
        {
            let mut writer = hound::WavWriter::new(&mut buf, spec).unwrap();
            for _ in 0..8_000 {
                writer.write_sample(0_i16).unwrap();
            }
            writer.finalize().unwrap();
        }

        let engine = InProcessEngine::new(WholeClipVad::default(), PanicTranscriber, PanicEmbedder);
        let out = engine
            .process(EngineInput {
                audio_bytes: buf.into_inner(),
                content_type: Some("audio/wav".to_string()),
                options: EngineOptions::default(),
            })
            .unwrap();
        assert_eq!(out.schema_version, ENGINE_SCHEMA_VERSION);
        assert!(!out.is_speech);
        assert!(out.turns.is_empty());
        assert!((out.audio.duration_secs - 0.5).abs() < 1e-4);
    }

    fn make_speech_wav() -> Vec<u8> {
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

    struct FixedTranscriber;
    impl Transcriber for FixedTranscriber {
        fn transcribe(&self, _pcm_16khz: &[f32]) -> Result<String, PipelineError> {
            Ok("Synthetic speech turn.".to_string())
        }
    }

    struct FixedEmbedder(Embedding);
    impl SpeakerEmbedder for FixedEmbedder {
        fn extract_embedding(&self, _pcm_16khz: &[f32]) -> Result<Embedding, PipelineError> {
            Ok(self.0.clone())
        }
    }

    #[test]
    fn in_process_engine_rejects_empty_embedding() {
        let engine = InProcessEngine::new(
            WholeClipVad::default(),
            FixedTranscriber,
            FixedEmbedder(vec![]),
        );
        let err = engine
            .process(EngineInput {
                audio_bytes: make_speech_wav(),
                content_type: Some("audio/wav".to_string()),
                options: EngineOptions::default(),
            })
            .unwrap_err();
        assert!(
            matches!(err, PipelineError::Embedding(_)),
            "expected PipelineError::Embedding, got {err:?}"
        );
    }

    #[test]
    fn in_process_engine_rejects_non_finite_embedding() {
        for bad in [vec![0.5, f32::NAN, 0.25], vec![0.5, f32::INFINITY, 0.25]] {
            let engine = InProcessEngine::new(
                WholeClipVad::default(),
                FixedTranscriber,
                FixedEmbedder(bad),
            );
            let err = engine
                .process(EngineInput {
                    audio_bytes: make_speech_wav(),
                    content_type: Some("audio/wav".to_string()),
                    options: EngineOptions::default(),
                })
                .unwrap_err();
            assert!(
                matches!(err, PipelineError::Embedding(_)),
                "expected PipelineError::Embedding, got {err:?}"
            );
        }
    }
}
