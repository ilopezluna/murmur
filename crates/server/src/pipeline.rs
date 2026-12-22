//! Audio decoding, VAD segmentation, transcription, and speaker embedding pipeline.

use std::path::{Path, PathBuf};
use std::process::Command;

use chrono::{DateTime, Utc};
use hound::{SampleFormat, WavReader};
use murmur_core::speaker::{Embedding, SpeakerRegistry, TranscriptSegment};
use thiserror::Error;

use crate::db::{DbError, SqliteStore};

/// Expected sample rate (Hz) for Whisper and speaker embedding models.
pub const TARGET_SAMPLE_RATE: u32 = 16_000;

#[derive(Debug, Error)]
pub enum PipelineError {
    #[error("audio I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("invalid WAV file: {0}")]
    Wav(#[from] hound::Error),
    #[error("unsupported audio format: {0}")]
    UnsupportedFormat(String),
    #[error("transcription failed: {0}")]
    Transcription(String),
    #[error("embedding extraction failed: {0}")]
    Embedding(String),
    #[error("database error: {0}")]
    Db(#[from] DbError),
}

/// Sample range `[start, end)` in 16 kHz mono PCM samples.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SpeechWindow {
    pub start: usize,
    pub end: usize,
}

/// Detects active speech windows in 16 kHz mono PCM audio to avoid Whisper hallucinations on silence.
pub trait VoiceActivityDetector: Send + Sync {
    fn detect_speech(&self, pcm_16khz: &[f32]) -> Result<Vec<SpeechWindow>, PipelineError>;
}

/// Transcribes a 16 kHz mono PCM speech segment into text.
pub trait Transcriber: Send + Sync {
    fn transcribe(&self, pcm_16khz: &[f32]) -> Result<String, PipelineError>;
}

/// Extracts a fixed-dimension voice embedding from a 16 kHz mono PCM speech segment.
pub trait SpeakerEmbedder: Send + Sync {
    fn extract_embedding(&self, pcm_16khz: &[f32]) -> Result<Embedding, PipelineError>;
}

/// Decodes a 16 kHz mono WAV file into normalized `f32` samples in `[-1.0, 1.0]`.
pub fn decode_wav_16khz_mono(path: &Path) -> Result<Vec<f32>, PipelineError> {
    let reader = WavReader::open(path)?;
    let spec = reader.spec();
    if spec.sample_rate != TARGET_SAMPLE_RATE {
        return Err(PipelineError::UnsupportedFormat(format!(
            "expected {} Hz, got {} Hz",
            TARGET_SAMPLE_RATE, spec.sample_rate
        )));
    }
    if spec.channels != 1 {
        return Err(PipelineError::UnsupportedFormat(format!(
            "expected mono audio, got {} channels",
            spec.channels
        )));
    }

    let samples = match spec.sample_format {
        SampleFormat::Float => reader.into_samples::<f32>().collect::<Result<Vec<_>, _>>()?,
        SampleFormat::Int => {
            if spec.bits_per_sample == 0 || spec.bits_per_sample > 32 {
                return Err(PipelineError::UnsupportedFormat(format!(
                    "unsupported integer bit depth: {}",
                    spec.bits_per_sample
                )));
            }
            let scale = (1_i64 << (spec.bits_per_sample - 1)) as f32;
            reader
                .into_samples::<i32>()
                .map(|s| s.map(|v| v as f32 / scale))
                .collect::<Result<Vec<_>, _>>()?
        }
    };

    Ok(samples)
}

/// Deterministic RMS energy VAD for lightweight local segmentation and testing.
#[derive(Debug, Clone)]
pub struct EnergyVad {
    pub rms_threshold: f32,
    pub frame_samples: usize,
    pub min_speech_frames: usize,
    pub hangover_frames: usize,
}

impl Default for EnergyVad {
    fn default() -> Self {
        Self {
            rms_threshold: 0.02,
            frame_samples: 480, // 30 ms at 16 kHz
            min_speech_frames: 5,
            hangover_frames: 8,
        }
    }
}

impl VoiceActivityDetector for EnergyVad {
    fn detect_speech(&self, pcm_16khz: &[f32]) -> Result<Vec<SpeechWindow>, PipelineError> {
        if pcm_16khz.is_empty() || self.frame_samples == 0 {
            return Ok(Vec::new());
        }

        let mut windows = Vec::new();
        let mut active_start: Option<usize> = None;
        let mut speech_frames = 0_usize;
        let mut silence_frames = 0_usize;

        for (idx, frame) in pcm_16khz.chunks(self.frame_samples).enumerate() {
            let energy = (frame.iter().map(|s| s * s).sum::<f32>() / frame.len() as f32).sqrt();
            let frame_start = idx * self.frame_samples;
            let frame_end = (frame_start + frame.len()).min(pcm_16khz.len());

            if energy >= self.rms_threshold {
                if active_start.is_none() {
                    active_start = Some(frame_start);
                    speech_frames = 0;
                }
                speech_frames += 1;
                silence_frames = 0;
            } else if let Some(start) = active_start {
                silence_frames += 1;
                if silence_frames > self.hangover_frames {
                    if speech_frames >= self.min_speech_frames {
                        windows.push(SpeechWindow {
                            start,
                            end: frame_end,
                        });
                    }
                    active_start = None;
                    speech_frames = 0;
                    silence_frames = 0;
                }
            }
        }

        if let Some(start) = active_start
            && speech_frames >= self.min_speech_frames
        {
            windows.push(SpeechWindow {
                start,
                end: pcm_16khz.len(),
            });
        }

        Ok(windows)
    }
}

/// Local `whisper.cpp` CLI transcriber (`brew install whisper-cpp`) with Metal support on macOS.
#[derive(Debug, Clone)]
pub struct WhisperCliTranscriber {
    pub binary: PathBuf,
    pub model_path: PathBuf,
}

impl WhisperCliTranscriber {
    pub fn new(model_path: impl Into<PathBuf>) -> Self {
        Self {
            binary: PathBuf::from("whisper-cli"),
            model_path: model_path.into(),
        }
    }
}

impl Transcriber for WhisperCliTranscriber {
    fn transcribe(&self, pcm_16khz: &[f32]) -> Result<String, PipelineError> {
        let temp_file = tempfile::Builder::new()
            .prefix("murmur-whisper-")
            .suffix(".wav")
            .tempfile()?;
        let temp_path = temp_file.path().to_path_buf();

        let spec = hound::WavSpec {
            channels: 1,
            sample_rate: TARGET_SAMPLE_RATE,
            bits_per_sample: 16,
            sample_format: SampleFormat::Int,
        };
        {
            let mut writer = hound::WavWriter::create(&temp_path, spec)?;
            for &sample in pcm_16khz {
                let clamped = (sample.clamp(-1.0, 1.0) * i16::MAX as f32) as i16;
                writer.write_sample(clamped)?;
            }
            writer.finalize()?;
        }

        let output = Command::new(&self.binary)
            .arg("-m")
            .arg(&self.model_path)
            .arg("-l")
            .arg("auto")
            .arg("-nt")
            .arg("-f")
            .arg(&temp_path)
            .output()
            .map_err(|e| PipelineError::Transcription(e.to_string()))?;

        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr);
            return Err(PipelineError::Transcription(stderr.trim().to_string()));
        }

        Ok(String::from_utf8_lossy(&output.stdout).trim().to_string())
    }
}

/// Orchestrates VAD, transcription, speaker embedding extraction, and retention cleanup.
pub struct PipelineProcessor<V, T, E> {
    vad: V,
    transcriber: T,
    embedder: E,
}

impl<V, T, E> PipelineProcessor<V, T, E>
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
        }
    }

    /// Decodes a WAV clip, runs VAD, and extracts `(text, embedding)` pairs without holding DB locks.
    pub fn extract_segments(&self, wav_path: &Path) -> Result<Vec<(String, Embedding)>, PipelineError> {
        let pcm = decode_wav_16khz_mono(wav_path)?;
        let windows = self.vad.detect_speech(&pcm)?;
        let mut items = Vec::with_capacity(windows.len());

        for window in windows {
            let slice = &pcm[window.start..window.end];
            let text = self.transcriber.transcribe(slice)?;
            let trimmed = text.trim();
            if trimmed.is_empty() {
                continue;
            }
            let embedding = self.embedder.extract_embedding(slice)?;
            items.push((trimmed.to_string(), embedding));
        }

        Ok(items)
    }

    /// Processes a recorded 16 kHz mono WAV clip, persisting segments atomically and enforcing retention.
    pub fn process_wav_clip(
        &self,
        store: &mut SqliteStore,
        registry: &mut SpeakerRegistry,
        clip_id: &str,
        wav_path: &Path,
        recorded_at: DateTime<Utc>,
    ) -> Result<Vec<TranscriptSegment>, PipelineError> {
        let policy = store.retention_policy()?;
        let keep_audio = !policy.should_delete_immediately();

        let _delete_guard = if !keep_audio {
            Some(DeleteOnDrop(wav_path.to_path_buf()))
        } else {
            None
        };

        let items = self.extract_segments(wav_path)?;
        if items.is_empty() {
            if wav_path.exists() {
                let _ = std::fs::remove_file(wav_path);
            }
            return Ok(Vec::new());
        }

        let clip_ref = if keep_audio {
            Some((clip_id, wav_path.to_string_lossy().into_owned()))
        } else {
            None
        };
        let clip_tuple = clip_ref.as_ref().map(|(id, path)| (*id, path.as_str()));

        let recorded_segments =
            store.record_clip_batch(registry, Some(clip_id), clip_tuple, &items, recorded_at)?;
        Ok(recorded_segments)
    }
}

struct DeleteOnDrop(PathBuf);

impl Drop for DeleteOnDrop {
    fn drop(&mut self) {
        if self.0.exists() {
            let _ = std::fs::remove_file(&self.0);
        }
    }
}

#[cfg(test)]
mod tests {
    use std::f32::consts::PI;

    use murmur_core::retention::RetentionPolicy;

    use super::*;

    struct FakeTranscriber(&'static str);
    impl Transcriber for FakeTranscriber {
        fn transcribe(&self, _pcm_16khz: &[f32]) -> Result<String, PipelineError> {
            Ok(self.0.to_string())
        }
    }

    struct FakeEmbedder(Vec<f32>);
    impl SpeakerEmbedder for FakeEmbedder {
        fn extract_embedding(&self, _pcm_16khz: &[f32]) -> Result<Embedding, PipelineError> {
            Ok(self.0.clone())
        }
    }

    fn write_test_wav(path: &Path, samples: &[f32]) {
        let spec = hound::WavSpec {
            channels: 1,
            sample_rate: TARGET_SAMPLE_RATE,
            bits_per_sample: 16,
            sample_format: SampleFormat::Int,
        };
        let mut writer = hound::WavWriter::create(path, spec).unwrap();
        for &s in samples {
            writer.write_sample((s * i16::MAX as f32) as i16).unwrap();
        }
        writer.finalize().unwrap();
    }

    #[test]
    fn energy_vad_skips_silence_and_detects_speech_tone() {
        let mut samples = vec![0.0_f32; 8_000]; // 0.5s silence
        for i in 0..8_000 {
            let t = i as f32 / TARGET_SAMPLE_RATE as f32;
            samples.push(0.25 * (2.0 * PI * 440.0 * t).sin());
        }
        samples.extend(vec![0.0_f32; 8_000]);

        let windows = EnergyVad::default().detect_speech(&samples).unwrap();
        assert_eq!(windows.len(), 1);
        assert!(windows[0].start >= 7_500 && windows[0].start <= 8_500);
    }

    #[test]
    fn pipeline_transcribes_speech_and_respects_disabled_retention() {
        let dir = tempfile::tempdir().unwrap();
        let wav_path = dir.path().join("clip-1.wav");

        let mut samples = Vec::new();
        for i in 0..8_000 {
            let t = i as f32 / TARGET_SAMPLE_RATE as f32;
            samples.push(0.25 * (2.0 * PI * 300.0 * t).sin());
        }
        write_test_wav(&wav_path, &samples);

        let mut store = SqliteStore::open_in_memory().unwrap();
        store
            .set_retention_policy(&RetentionPolicy {
                enabled: false,
                max_age_days: 30,
            })
            .unwrap();
        let mut registry = store.load_registry().unwrap();

        let processor = PipelineProcessor::new(
            EnergyVad::default(),
            FakeTranscriber("Hola Daniela"),
            FakeEmbedder(vec![1.0, 0.0, 0.0]),
        );

        let segments = processor
            .process_wav_clip(&mut store, &mut registry, "clip-1", &wav_path, Utc::now())
            .unwrap();

        assert_eq!(segments.len(), 1);
        assert_eq!(segments[0].text, "Hola Daniela");
        assert!(!wav_path.exists(), "audio file must be deleted when retention is disabled");
        assert!(store.list_clips().unwrap().is_empty());
    }

    #[test]
    fn silent_clip_is_deleted_even_when_retention_is_enabled() {
        let dir = tempfile::tempdir().unwrap();
        let wav_path = dir.path().join("silent.wav");
        write_test_wav(&wav_path, &vec![0.0_f32; 8_000]);

        let mut store = SqliteStore::open_in_memory().unwrap();
        let mut registry = store.load_registry().unwrap();
        let processor = PipelineProcessor::new(
            EnergyVad::default(),
            FakeTranscriber("ignored"),
            FakeEmbedder(vec![1.0, 0.0, 0.0]),
        );

        let segments = processor
            .process_wav_clip(&mut store, &mut registry, "silent-1", &wav_path, Utc::now())
            .unwrap();
        assert!(segments.is_empty());
        assert!(!wav_path.exists());
        assert!(store.list_clips().unwrap().is_empty());
    }

    #[test]
    fn failed_transcription_leaves_no_partial_state_and_allows_retry() {
        struct FailingTranscriber;
        impl Transcriber for FailingTranscriber {
            fn transcribe(&self, _pcm_16khz: &[f32]) -> Result<String, PipelineError> {
                Err(PipelineError::Transcription("whisper-cli missing".into()))
            }
        }

        let dir = tempfile::tempdir().unwrap();
        let wav_path = dir.path().join("retry.wav");
        let mut samples = Vec::new();
        for i in 0..8_000 {
            let t = i as f32 / TARGET_SAMPLE_RATE as f32;
            samples.push(0.25 * (2.0 * PI * 300.0 * t).sin());
        }
        write_test_wav(&wav_path, &samples);

        let mut store = SqliteStore::open_in_memory().unwrap();
        let mut registry = store.load_registry().unwrap();
        let failing = PipelineProcessor::new(
            EnergyVad::default(),
            FailingTranscriber,
            FakeEmbedder(vec![1.0, 0.0, 0.0]),
        );

        let err = failing
            .process_wav_clip(&mut store, &mut registry, "retry-1", &wav_path, Utc::now())
            .unwrap_err();
        assert!(matches!(err, PipelineError::Transcription(_)));
        assert!(store.list_clips().unwrap().is_empty());
        assert!(registry.segments().is_empty());

        let working = PipelineProcessor::new(
            EnergyVad::default(),
            FakeTranscriber("Recovered"),
            FakeEmbedder(vec![1.0, 0.0, 0.0]),
        );
        let segs = working
            .process_wav_clip(&mut store, &mut registry, "retry-1", &wav_path, Utc::now())
            .unwrap();
        assert_eq!(segs.len(), 1);
        assert_eq!(segs[0].text, "Recovered");
    }
}
