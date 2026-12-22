//! Audio decoding, VAD segmentation, transcription, and speaker embedding pipeline.

use std::ffi::OsString;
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

/// Passes an already-segmented clip through as a single window unless it is pure silence.
///
/// Android performs on-device VAD before uploading clips; splitting again on short RMS dips
/// shreds sentences into short, context-free fragments that degrade Whisper accuracy.
#[derive(Debug, Clone)]
pub struct WholeClipVad {
    /// Minimum overall RMS energy required to consider a clip non-silent.
    pub min_rms: f32,
}

impl Default for WholeClipVad {
    fn default() -> Self {
        Self { min_rms: 0.002 }
    }
}

impl VoiceActivityDetector for WholeClipVad {
    fn detect_speech(&self, pcm_16khz: &[f32]) -> Result<Vec<SpeechWindow>, PipelineError> {
        if pcm_16khz.is_empty() {
            return Ok(Vec::new());
        }

        let rms = (pcm_16khz.iter().map(|s| s * s).sum::<f32>() / pcm_16khz.len() as f32).sqrt();
        if rms < self.min_rms {
            return Ok(Vec::new());
        }

        Ok(vec![SpeechWindow {
            start: 0,
            end: pcm_16khz.len(),
        }])
    }
}

/// Default language allow-list for restricted Whisper auto-detection (primary language first).
pub const DEFAULT_ALLOWED_LANGUAGES: &[&str] = &["ca", "es", "en"];

/// Parses a comma-separated list of ISO-639-1 language codes, falling back to `["ca", "es", "en"]`.
pub fn parse_allowed_languages(raw: &str) -> Vec<String> {
    let mut langs = Vec::new();
    for part in raw.split(',') {
        let code = part.trim().to_ascii_lowercase();
        if !code.is_empty() && !langs.contains(&code) {
            langs.push(code);
        }
    }
    if langs.is_empty() {
        DEFAULT_ALLOWED_LANGUAGES
            .iter()
            .map(|s| (*s).to_string())
            .collect()
    } else {
        langs
    }
}

/// Extracts the ISO language code reported by `whisper-cli` on stderr
/// (e.g. `whisper_full_with_state: auto-detected language: ca (p = 0.91)`).
pub fn parse_detected_language(stderr: &str) -> Option<String> {
    const MARKER: &str = "auto-detected language:";
    for line in stderr.lines() {
        if let Some(idx) = line.find(MARKER) {
            let rest = line[idx + MARKER.len()..].trim();
            let code = rest
                .split(|c: char| c.is_whitespace() || c == '(')
                .next()
                .unwrap_or("")
                .trim()
                .to_ascii_lowercase();
            if !code.is_empty() {
                return Some(code);
            }
        }
    }
    None
}

/// Local `whisper.cpp` CLI transcriber (`brew install whisper-cpp`) with Metal support on macOS.
#[derive(Debug, Clone)]
pub struct WhisperCliTranscriber {
    pub binary: PathBuf,
    pub model_path: PathBuf,
    pub vad_model_path: Option<PathBuf>,
    pub allowed_languages: Vec<String>,
    pub initial_prompt: Option<String>,
    pub beam_size: u32,
}

impl WhisperCliTranscriber {
    pub fn new(model_path: impl Into<PathBuf>) -> Self {
        Self {
            binary: PathBuf::from("whisper-cli"),
            model_path: model_path.into(),
            vad_model_path: None,
            allowed_languages: DEFAULT_ALLOWED_LANGUAGES
                .iter()
                .map(|s| (*s).to_string())
                .collect(),
            initial_prompt: None,
            beam_size: 5,
        }
    }

    pub fn with_vad_model(mut self, vad_model_path: Option<PathBuf>) -> Self {
        self.vad_model_path = vad_model_path;
        self
    }

    pub fn with_allowed_languages(mut self, languages: Vec<String>) -> Self {
        self.allowed_languages = languages;
        self
    }

    pub fn with_initial_prompt(mut self, prompt: Option<String>) -> Self {
        self.initial_prompt = prompt.filter(|p| !p.trim().is_empty());
        self
    }

    pub(crate) fn build_args(&self, wav_path: &Path, language: &str) -> Vec<OsString> {
        let mut args: Vec<OsString> = vec![
            "-m".into(),
            self.model_path.as_os_str().to_os_string(),
            "-l".into(),
            language.into(),
            "-bs".into(),
            self.beam_size.to_string().into(),
            "-nt".into(),
            "--suppress-nst".into(),
        ];

        if let Some(prompt) = &self.initial_prompt {
            args.push("--prompt".into());
            args.push(prompt.into());
        }

        if let Some(vad_model) = &self.vad_model_path {
            args.extend([
                OsString::from("--vad"),
                OsString::from("-vm"),
                vad_model.as_os_str().to_os_string(),
                OsString::from("--vad-min-silence-duration-ms"),
                OsString::from("800"),
                OsString::from("--vad-speech-pad-ms"),
                OsString::from("300"),
            ]);
        }

        args.push("-f".into());
        args.push(wav_path.as_os_str().to_os_string());
        args
    }

    fn run_whisper(&self, wav_path: &Path, language: &str) -> Result<(String, String), PipelineError> {
        let output = Command::new(&self.binary)
            .args(self.build_args(wav_path, language))
            .output()
            .map_err(|e| PipelineError::Transcription(e.to_string()))?;

        let stderr = String::from_utf8_lossy(&output.stderr).into_owned();
        if !output.status.success() {
            return Err(PipelineError::Transcription(stderr.trim().to_string()));
        }

        let stdout = String::from_utf8_lossy(&output.stdout).trim().to_string();
        Ok((stdout, stderr))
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

        // Single configured language: force it directly with zero detection overhead.
        if let [only_lang] = self.allowed_languages.as_slice() {
            let (stdout, _) = self.run_whisper(&temp_path, only_lang)?;
            return Ok(stdout);
        }

        let (stdout, stderr) = self.run_whisper(&temp_path, "auto")?;

        // If auto-detection drifted outside the allowed subset (e.g. French/Portuguese/Welsh
        // instead of Catalan/Spanish/English), re-transcribe with the primary allowed language.
        if let Some(primary) = self.allowed_languages.first()
            && let Some(detected) = parse_detected_language(&stderr)
            && !self.allowed_languages.iter().any(|l| l == &detected)
        {
            let (fallback_stdout, _) = self.run_whisper(&temp_path, primary)?;
            return Ok(fallback_stdout);
        }

        Ok(stdout)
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
    fn whole_clip_vad_preserves_natural_pauses_and_skips_pure_silence() {
        let vad = WholeClipVad::default();

        // Pure silence is skipped.
        assert!(vad.detect_speech(&vec![0.0_f32; 8_000]).unwrap().is_empty());

        // Two speech bursts separated by a 500 ms pause stay together as one coherent window.
        let mut samples = Vec::new();
        for i in 0..8_000 {
            let t = i as f32 / TARGET_SAMPLE_RATE as f32;
            samples.push(0.15 * (2.0 * PI * 440.0 * t).sin());
        }
        samples.extend(vec![0.0_f32; 8_000]); // 500 ms pause
        for i in 0..8_000 {
            let t = i as f32 / TARGET_SAMPLE_RATE as f32;
            samples.push(0.15 * (2.0 * PI * 440.0 * t).sin());
        }

        let windows = vad.detect_speech(&samples).unwrap();
        assert_eq!(
            windows,
            vec![SpeechWindow {
                start: 0,
                end: samples.len()
            }]
        );
    }

    #[test]
    fn whisper_cli_args_include_silero_vad_when_configured() {
        let wav = Path::new("/tmp/clip.wav");
        let base = WhisperCliTranscriber::new("models/ggml-large-v3-turbo.bin");
        let args: Vec<String> = base
            .build_args(wav, "auto")
            .into_iter()
            .map(|s| s.to_string_lossy().into_owned())
            .collect();
        assert_eq!(
            args,
            vec![
                "-m",
                "models/ggml-large-v3-turbo.bin",
                "-l",
                "auto",
                "-bs",
                "5",
                "-nt",
                "--suppress-nst",
                "-f",
                "/tmp/clip.wav",
            ]
        );

        let with_vad = base
            .with_vad_model(Some(PathBuf::from("models/ggml-silero-v6.2.0.bin")))
            .with_initial_prompt(Some("Això és català.".to_string()));
        let vad_args: Vec<String> = with_vad
            .build_args(wav, "ca")
            .into_iter()
            .map(|s| s.to_string_lossy().into_owned())
            .collect();
        assert_eq!(
            vad_args,
            vec![
                "-m",
                "models/ggml-large-v3-turbo.bin",
                "-l",
                "ca",
                "-bs",
                "5",
                "-nt",
                "--suppress-nst",
                "--prompt",
                "Això és català.",
                "--vad",
                "-vm",
                "models/ggml-silero-v6.2.0.bin",
                "--vad-min-silence-duration-ms",
                "800",
                "--vad-speech-pad-ms",
                "300",
                "-f",
                "/tmp/clip.wav",
            ]
        );
    }

    #[test]
    fn parse_allowed_languages_normalizes_and_defaults_to_ca_es_en() {
        assert_eq!(
            parse_allowed_languages(" CA , es, en, ca "),
            vec!["ca", "es", "en"]
        );
        assert_eq!(parse_allowed_languages("  ,  "), vec!["ca", "es", "en"]);
        assert_eq!(parse_allowed_languages("ca"), vec!["ca"]);
    }

    #[test]
    fn parse_detected_language_extracts_code_from_whisper_stderr() {
        let stderr = "whisper_full_with_state: auto-detected language: ca (p = 0.912345)\n";
        assert_eq!(parse_detected_language(stderr).as_deref(), Some("ca"));
        assert_eq!(parse_detected_language("no language info here"), None);
    }

    #[cfg(unix)]
    #[test]
    fn whisper_cli_retries_with_primary_language_when_auto_drifts_outside_allowlist() {
        use std::os::unix::fs::PermissionsExt;

        let dir = tempfile::tempdir().unwrap();
        let fake_bin = dir.path().join("fake-whisper-cli");
        std::fs::write(
            &fake_bin,
            "#!/bin/sh\nlang=\"\"\nwhile [ $# -gt 0 ]; do\n  if [ \"$1\" = \"-l\" ]; then shift; lang=\"$1\"; fi\n  shift\ndone\nif [ \"$lang\" = \"auto\" ]; then\n  echo \"whisper_full_with_state: auto-detected language: fr (p = 0.52)\" >&2\n  echo \"Bonjour mauvais\"\nelse\n  echo \"Bon dia en $lang\"\nfi\n",
        )
        .unwrap();
        let mut perms = std::fs::metadata(&fake_bin).unwrap().permissions();
        perms.set_mode(0o755);
        std::fs::set_permissions(&fake_bin, perms).unwrap();

        let mut transcriber = WhisperCliTranscriber::new("dummy.bin")
            .with_allowed_languages(vec!["ca".into(), "es".into(), "en".into()]);
        transcriber.binary = fake_bin;

        let text = transcriber.transcribe(&vec![0.1_f32; 1600]).unwrap();
        assert_eq!(text, "Bon dia en ca");
    }

    #[cfg(unix)]
    #[test]
    fn whisper_cli_forces_single_language_without_auto_detect() {
        use std::os::unix::fs::PermissionsExt;

        let dir = tempfile::tempdir().unwrap();
        let fake_bin = dir.path().join("fake-whisper-single");
        let calls_log = dir.path().join("calls.log");
        std::fs::write(
            &fake_bin,
            format!(
                "#!/bin/sh\nlang=\"\"\nwhile [ $# -gt 0 ]; do\n  if [ \"$1\" = \"-l\" ]; then shift; lang=\"$1\"; fi\n  shift\ndone\necho \"$lang\" >> \"{}\"\nif [ \"$lang\" != \"ca\" ]; then\n  echo \"unexpected language $lang\" >&2\n  exit 1\nfi\necho \"Bon dia\"\n",
                calls_log.display()
            ),
        )
        .unwrap();
        let mut perms = std::fs::metadata(&fake_bin).unwrap().permissions();
        perms.set_mode(0o755);
        std::fs::set_permissions(&fake_bin, perms).unwrap();

        let mut transcriber =
            WhisperCliTranscriber::new("dummy.bin").with_allowed_languages(vec!["ca".into()]);
        transcriber.binary = fake_bin;

        let text = transcriber.transcribe(&vec![0.1_f32; 1600]).unwrap();
        assert_eq!(text, "Bon dia");
        assert_eq!(std::fs::read_to_string(&calls_log).unwrap(), "ca\n");
    }

    #[cfg(unix)]
    #[test]
    fn whisper_cli_returns_first_result_without_retry_when_detected_language_is_allowed() {
        use std::os::unix::fs::PermissionsExt;

        let dir = tempfile::tempdir().unwrap();
        let fake_bin = dir.path().join("fake-whisper-accepted");
        let calls_log = dir.path().join("calls.log");
        std::fs::write(
            &fake_bin,
            format!(
                "#!/bin/sh\nlang=\"\"\nwhile [ $# -gt 0 ]; do\n  if [ \"$1\" = \"-l\" ]; then shift; lang=\"$1\"; fi\n  shift\ndone\necho \"$lang\" >> \"{}\"\nif [ \"$lang\" != \"auto\" ]; then\n  echo \"unexpected retry with $lang\" >&2\n  exit 1\nfi\necho \"whisper_full_with_state: auto-detected language: es (p = 0.94)\" >&2\necho \"Buenos dias\"\n",
                calls_log.display()
            ),
        )
        .unwrap();
        let mut perms = std::fs::metadata(&fake_bin).unwrap().permissions();
        perms.set_mode(0o755);
        std::fs::set_permissions(&fake_bin, perms).unwrap();

        let mut transcriber = WhisperCliTranscriber::new("dummy.bin")
            .with_allowed_languages(vec!["ca".into(), "es".into(), "en".into()]);
        transcriber.binary = fake_bin;

        let text = transcriber.transcribe(&vec![0.1_f32; 1600]).unwrap();
        assert_eq!(text, "Buenos dias");
        assert_eq!(std::fs::read_to_string(&calls_log).unwrap(), "auto\n");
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
            WholeClipVad::default(),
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
            WholeClipVad::default(),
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
            WholeClipVad::default(),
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
            WholeClipVad::default(),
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
