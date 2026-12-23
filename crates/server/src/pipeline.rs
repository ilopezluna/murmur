//! Audio decoding, VAD segmentation, transcription, and speaker embedding pipeline.

use std::ffi::OsString;
use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use chrono::{DateTime, Utc};
use hound::{SampleFormat, WavReader};
use murmur_core::language::{LanguagePolicy, LanguageSource, PreviousLanguage, decide_language};
use murmur_core::speaker::{Embedding, SpeakerRegistry, TranscriptSegment};
use serde::Deserialize;
use thiserror::Error;

use crate::db::{DbError, SqliteStore};
use crate::engine::{Engine, EngineInput, EngineOptions, InProcessEngine};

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

/// Diagnostic amplitude and duration metrics for a 16 kHz mono PCM clip.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AudioStats {
    pub duration_secs: f32,
    pub rms: f32,
    pub peak: f32,
}

/// Computes duration, RMS energy, and peak absolute amplitude for normalized `[-1.0, 1.0]` PCM.
pub fn compute_audio_stats(pcm_16khz: &[f32]) -> AudioStats {
    if pcm_16khz.is_empty() {
        return AudioStats {
            duration_secs: 0.0,
            rms: 0.0,
            peak: 0.0,
        };
    }
    let mut sum_sq = 0.0_f64;
    let mut peak = 0.0_f32;
    for &s in pcm_16khz {
        let abs = s.abs();
        if abs > peak {
            peak = abs;
        }
        let d = s as f64;
        sum_sq += d * d;
    }
    let rms = (sum_sq / pcm_16khz.len() as f64).sqrt() as f32;
    AudioStats {
        duration_secs: pcm_16khz.len() as f32 / TARGET_SAMPLE_RATE as f32,
        rms,
        peak,
    }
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

/// Structured result returned by a stateless [`Transcriber::transcribe_with_hint`] call.
#[derive(Debug, Clone, PartialEq)]
pub struct TranscriptionResult {
    pub text: String,
    pub language: Option<String>,
    pub language_probability: Option<f32>,
}

/// Transcribes a 16 kHz mono PCM speech segment into text.
pub trait Transcriber: Send + Sync {
    fn transcribe(&self, pcm_16khz: &[f32]) -> Result<String, PipelineError>;

    /// Transcribes and optionally returns the resolved ISO-639-1 language code.
    fn transcribe_with_language(
        &self,
        pcm_16khz: &[f32],
    ) -> Result<(String, Option<String>), PipelineError> {
        Ok((self.transcribe(pcm_16khz)?, None))
    }

    /// Transcribes using the clip's capture timestamp for conversation-level language history.
    fn transcribe_with_language_at(
        &self,
        pcm_16khz: &[f32],
        _clip_time: DateTime<Utc>,
    ) -> Result<(String, Option<String>), PipelineError> {
        self.transcribe_with_language(pcm_16khz)
    }

    /// Stateless transcription accepting a server-supplied language hint and allow-list.
    fn transcribe_with_hint(
        &self,
        pcm_16khz: &[f32],
        _language_hint: Option<&str>,
        _allowed_languages: &[String],
    ) -> Result<TranscriptionResult, PipelineError> {
        let (text, language) = self.transcribe_with_language(pcm_16khz)?;
        Ok(TranscriptionResult {
            text,
            language,
            language_probability: None,
        })
    }
}

/// Extracts a fixed-dimension voice embedding from a 16 kHz mono PCM speech segment.
pub trait SpeakerEmbedder: Send + Sync {
    fn extract_embedding(&self, pcm_16khz: &[f32]) -> Result<Embedding, PipelineError>;
}

/// Minimum duration (seconds) of a diarized speaker turn to transcribe and embed.
pub const MIN_DIARIZED_TURN_SECS: f32 = 0.5;

/// Speaker turn offset within a clip produced by diarization.
#[derive(Debug, Clone, PartialEq)]
pub struct SpeakerTurn {
    pub start_secs: f32,
    pub end_secs: f32,
    pub local_label: String,
}

/// Splits a 16 kHz mono PCM clip into speaker turns.
pub trait Diarizer: Send + Sync {
    fn diarize(&self, pcm_16khz: &[f32]) -> Result<Vec<SpeakerTurn>, PipelineError>;

    /// Returns `true` when this diarizer is a pass-through whole-clip stub.
    fn is_noop(&self) -> bool {
        false
    }
}

/// Default no-op diarizer returning a single turn covering the whole clip.
#[derive(Debug, Default, Clone, Copy)]
pub struct NoopDiarizer;

impl Diarizer for NoopDiarizer {
    fn diarize(&self, pcm_16khz: &[f32]) -> Result<Vec<SpeakerTurn>, PipelineError> {
        if pcm_16khz.is_empty() {
            return Ok(Vec::new());
        }
        Ok(vec![SpeakerTurn {
            start_secs: 0.0,
            end_secs: pcm_16khz.len() as f32 / TARGET_SAMPLE_RATE as f32,
            local_label: "SPEAKER_00".to_string(),
        }])
    }

    fn is_noop(&self) -> bool {
        true
    }
}

#[derive(Debug, Deserialize)]
struct DiarizeTurnDto {
    start: f32,
    end: f32,
    speaker: String,
}

#[derive(Debug, Deserialize)]
struct DiarizeResponseDto {
    #[serde(default)]
    turns: Vec<DiarizeTurnDto>,
}

/// HTTP diarizer calling the local Python pyannote sidecar (`POST /diarize`).
#[derive(Debug, Clone)]
pub struct HttpDiarizer {
    client: reqwest::blocking::Client,
    endpoint: String,
}

impl HttpDiarizer {
    pub fn new(server_url: impl AsRef<str>) -> Result<Self, PipelineError> {
        let base = server_url.as_ref().trim().trim_end_matches('/');
        if base.is_empty() {
            return Err(PipelineError::Transcription(
                "diarize sidecar URL must not be empty".to_string(),
            ));
        }
        let endpoint = if base.ends_with("/diarize") {
            base.to_string()
        } else {
            format!("{base}/diarize")
        };
        let client = reqwest::blocking::Client::builder()
            .connect_timeout(Duration::from_secs(5))
            .timeout(Duration::from_secs(120))
            .build()
            .map_err(|e| PipelineError::Transcription(e.to_string()))?;
        Ok(Self { client, endpoint })
    }
}

impl Diarizer for HttpDiarizer {
    fn diarize(&self, pcm_16khz: &[f32]) -> Result<Vec<SpeakerTurn>, PipelineError> {
        let wav_bytes = encode_wav_16khz_mono(pcm_16khz)?;
        let response = self
            .client
            .post(&self.endpoint)
            .header(reqwest::header::CONTENT_TYPE, "audio/wav")
            .body(wav_bytes)
            .send()
            .map_err(|e| PipelineError::Transcription(format!("diarize sidecar request failed: {e}")))?;

        let status = response.status();
        if !status.is_success() {
            let body = response.text().unwrap_or_default();
            return Err(PipelineError::Transcription(format!(
                "diarize sidecar returned {status}: {}",
                body.trim()
            )));
        }
        let parsed: DiarizeResponseDto = response
            .json()
            .map_err(|e| PipelineError::Transcription(format!("invalid diarize JSON: {e}")))?;

        Ok(parsed
            .turns
            .into_iter()
            .map(|t| SpeakerTurn {
                start_secs: t.start,
                end_secs: t.end,
                local_label: t.speaker,
            })
            .collect())
    }
}

/// Clamps turns to `[0, clip_duration_secs]`, assigns overlapping regions to the longer turn,
/// and drops turns shorter than `min_turn_secs`.
pub fn resolve_non_overlapping_turns(
    turns: &[SpeakerTurn],
    clip_duration_secs: f32,
    min_turn_secs: f32,
) -> Vec<SpeakerTurn> {
    let mut cleaned: Vec<SpeakerTurn> = turns
        .iter()
        .filter_map(|t| {
            let s = t.start_secs.clamp(0.0, clip_duration_secs);
            let e = t.end_secs.clamp(0.0, clip_duration_secs);
            (e > s).then(|| SpeakerTurn {
                start_secs: s,
                end_secs: e,
                local_label: t.local_label.clone(),
            })
        })
        .collect();

    cleaned.sort_by(|a, b| {
        a.start_secs
            .total_cmp(&b.start_secs)
            .then_with(|| b.end_secs.total_cmp(&a.end_secs))
    });

    let mut resolved: Vec<SpeakerTurn> = Vec::with_capacity(cleaned.len());
    for mut turn in cleaned {
        while let Some(prev) = resolved.last_mut() {
            if turn.start_secs >= prev.end_secs {
                break;
            }
            let prev_len = prev.end_secs - prev.start_secs;
            let turn_len = turn.end_secs - turn.start_secs;
            if prev_len >= turn_len {
                // Previous turn is longer: keep overlap with previous.
                turn.start_secs = prev.end_secs;
                break;
            } else {
                // Current turn is longer: trim previous turn at current start.
                prev.end_secs = turn.start_secs;
                if prev.end_secs <= prev.start_secs {
                    resolved.pop();
                } else {
                    break;
                }
            }
        }
        if turn.end_secs > turn.start_secs {
            resolved.push(turn);
        }
    }

    resolved
        .into_iter()
        .filter(|t| (t.end_secs - t.start_secs) >= min_turn_secs)
        .collect()
}

/// Extracted segment ready for speaker clustering and SQLite persistence.
#[derive(Debug, Clone)]
pub struct ExtractedSegment {
    pub text: String,
    pub embedding: Embedding,
    pub start_secs: Option<f32>,
    pub end_secs: Option<f32>,
    pub language: Option<String>,
}

/// Supported uploaded/retained clip container formats.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AudioFormat {
    Wav,
    OggOpus,
    M4a,
}

impl AudioFormat {
    pub fn extension(self) -> &'static str {
        match self {
            Self::Wav => "wav",
            Self::OggOpus => "opus",
            Self::M4a => "m4a",
        }
    }

    pub fn content_type(self) -> &'static str {
        match self {
            Self::Wav => "audio/wav",
            Self::OggOpus => "audio/ogg",
            Self::M4a => "audio/mp4",
        }
    }

    pub fn detect_magic(bytes: &[u8]) -> Option<Self> {
        if bytes.len() >= 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WAVE" {
            return Some(Self::Wav);
        }
        if bytes.starts_with(b"OggS") {
            return Some(Self::OggOpus);
        }
        if bytes.len() >= 8 && &bytes[4..8] == b"ftyp" {
            return Some(Self::M4a);
        }
        None
    }

    pub fn detect(content_type: Option<&str>, bytes: &[u8]) -> Option<Self> {
        if let Some(fmt) = Self::detect_magic(bytes) {
            return Some(fmt);
        }
        let mime = content_type?
            .split(';')
            .next()?
            .trim()
            .to_ascii_lowercase();
        match mime.as_str() {
            "audio/wav" | "audio/x-wav" | "audio/wave" => Some(Self::Wav),
            "audio/ogg" | "audio/opus" | "application/ogg" => Some(Self::OggOpus),
            "audio/mp4" | "audio/m4a" | "audio/x-m4a" | "audio/aac" => Some(Self::M4a),
            _ => None,
        }
    }

    pub fn from_path(path: &Path) -> Self {
        match path
            .extension()
            .and_then(|e| e.to_str())
            .map(|e| e.to_ascii_lowercase())
            .as_deref()
        {
            Some("opus" | "ogg") => Self::OggOpus,
            Some("m4a" | "mp4") => Self::M4a,
            _ => Self::Wav,
        }
    }
}

/// Decodes raw WAV, Ogg Opus, or M4A/AAC bytes into 16 kHz mono `f32` samples in `[-1.0, 1.0]`.
pub fn decode_audio_bytes_16khz_mono(
    bytes: &[u8],
    content_type: Option<&str>,
) -> Result<Vec<f32>, PipelineError> {
    match AudioFormat::detect(content_type, bytes) {
        Some(AudioFormat::Wav) => decode_wav_reader_16khz_mono(WavReader::new(Cursor::new(bytes))?),
        Some(fmt @ (AudioFormat::OggOpus | AudioFormat::M4a)) => {
            let tmp = tempfile::Builder::new()
                .prefix("murmur-decode-")
                .suffix(&format!(".{}", fmt.extension()))
                .tempfile()?;
            std::fs::write(tmp.path(), bytes)?;
            decode_compressed_16khz_mono(tmp.path())
        }
        None => Err(PipelineError::UnsupportedFormat(
            "unrecognized audio format (expected WAV, Ogg Opus, or M4A)".to_string(),
        )),
    }
}

/// Decodes a WAV, Ogg Opus, or M4A/AAC file into 16 kHz mono `f32` samples in `[-1.0, 1.0]`.
pub fn decode_audio_16khz_mono(path: &Path) -> Result<Vec<f32>, PipelineError> {
    use std::io::Read;

    let mut header = [0_u8; 12];
    let n = std::fs::File::open(path)?.read(&mut header)?;
    match AudioFormat::detect_magic(&header[..n]) {
        Some(AudioFormat::Wav) => decode_wav_16khz_mono(path),
        Some(AudioFormat::OggOpus | AudioFormat::M4a) => decode_compressed_16khz_mono(path),
        None => Err(PipelineError::UnsupportedFormat(
            "unrecognized audio format (expected WAV, Ogg Opus, or M4A)".to_string(),
        )),
    }
}

/// Maximum decoded audio duration accepted from compressed uploads (36 minutes at 16 kHz,
/// matching the 64 MiB WAV upload cap and preventing decompression-bomb OOMs).
pub const MAX_DECODED_SAMPLES: usize = (TARGET_SAMPLE_RATE as usize) * 36 * 60;

fn decode_compressed_16khz_mono(path: &Path) -> Result<Vec<f32>, PipelineError> {
    use std::io::Read;
    use std::process::Stdio;

    match Command::new("ffmpeg")
        .args(["-v", "error", "-i"])
        .arg(path)
        .args([
            "-ar",
            &TARGET_SAMPLE_RATE.to_string(),
            "-ac",
            "1",
            "-f",
            "f32le",
            "pipe:1",
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
    {
        Ok(mut child) => {
            let max_bytes = MAX_DECODED_SAMPLES * 4;
            let mut raw = Vec::new();
            let stdout = child.stdout.take().ok_or_else(|| {
                PipelineError::UnsupportedFormat("failed to capture ffmpeg stdout".to_string())
            })?;
            stdout
                .take((max_bytes + 4) as u64)
                .read_to_end(&mut raw)?;

            if raw.len() > max_bytes {
                let _ = child.kill();
                let _ = child.wait();
                return Err(PipelineError::UnsupportedFormat(
                    "decoded audio exceeds maximum allowed duration".to_string(),
                ));
            }

            let status = child.wait()?;
            if !status.success() {
                let mut stderr = String::new();
                if let Some(mut err_pipe) = child.stderr.take() {
                    let _ = err_pipe.read_to_string(&mut stderr);
                }
                return Err(PipelineError::UnsupportedFormat(format!(
                    "ffmpeg decode failed: {}",
                    stderr.trim()
                )));
            }
            let (chunks, rem) = raw.as_chunks::<4>();
            if !rem.is_empty() {
                return Err(PipelineError::UnsupportedFormat(
                    "ffmpeg returned misaligned f32le PCM output".to_string(),
                ));
            }
            let samples = chunks.iter().map(|b| f32::from_le_bytes(*b)).collect();
            Ok(samples)
        }
        Err(err) if err.kind() == std::io::ErrorKind::NotFound && cfg!(target_os = "macos") => {
            // macOS fallback when ffmpeg is not installed.
            let tmp = tempfile::Builder::new()
                .prefix("murmur-afconvert-")
                .suffix(".wav")
                .tempfile()?;
            let status = Command::new("afconvert")
                .args([
                    "-f",
                    "WAVE",
                    "-d",
                    &format!("LEI16@{TARGET_SAMPLE_RATE}"),
                    "-c",
                    "1",
                ])
                .arg(path)
                .arg(tmp.path())
                .output()?;
            if !status.status.success() {
                let stderr = String::from_utf8_lossy(&status.stderr);
                return Err(PipelineError::UnsupportedFormat(format!(
                    "afconvert decode failed (install ffmpeg for full Opus/M4A support): {}",
                    stderr.trim()
                )));
            }
            let max_wav_bytes = (MAX_DECODED_SAMPLES as u64) * 2 + 1024;
            if std::fs::metadata(tmp.path())?.len() > max_wav_bytes {
                return Err(PipelineError::UnsupportedFormat(
                    "decoded audio exceeds maximum allowed duration".to_string(),
                ));
            }
            decode_wav_16khz_mono(tmp.path())
        }
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
            Err(PipelineError::UnsupportedFormat(
                "ffmpeg not found; install ffmpeg to decode Opus/M4A clips".to_string(),
            ))
        }
        Err(err) => Err(PipelineError::Io(err)),
    }
}

/// Decodes a 16 kHz mono WAV file into normalized `f32` samples in `[-1.0, 1.0]`.
pub fn decode_wav_16khz_mono(path: &Path) -> Result<Vec<f32>, PipelineError> {
    decode_wav_reader_16khz_mono(WavReader::open(path)?)
}

fn decode_wav_reader_16khz_mono<R: std::io::Read>(
    reader: WavReader<R>,
) -> Result<Vec<f32>, PipelineError> {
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

        let started = Instant::now();

        // Single configured language: force it directly with zero detection overhead.
        if let [only_lang] = self.allowed_languages.as_slice() {
            let (stdout, _) = self.run_whisper(&temp_path, only_lang)?;
            eprintln!(
                "[whisper-cli] lang={only_lang} (forced) elapsed_ms={} chars={}",
                started.elapsed().as_millis(),
                stdout.len()
            );
            return Ok(stdout);
        }

        let (stdout, stderr) = self.run_whisper(&temp_path, "auto")?;
        let detected = parse_detected_language(&stderr);

        // If auto-detection drifted outside the allowed subset (e.g. French/Portuguese/Welsh
        // instead of Catalan/Spanish/English), re-transcribe with the primary allowed language.
        if let Some(primary) = self.allowed_languages.first()
            && let Some(det) = detected.as_deref()
            && !self.allowed_languages.iter().any(|l| l == det)
        {
            let (fallback_stdout, _) = self.run_whisper(&temp_path, primary)?;
            eprintln!(
                "[whisper-cli] lang=auto detected={det} drifted->retry={primary} elapsed_ms={} chars={}",
                started.elapsed().as_millis(),
                fallback_stdout.len()
            );
            return Ok(fallback_stdout);
        }

        eprintln!(
            "[whisper-cli] lang=auto detected={} elapsed_ms={} chars={}",
            detected.as_deref().unwrap_or("unknown"),
            started.elapsed().as_millis(),
            stdout.len()
        );
        Ok(stdout)
    }
}

/// Normalizes any Whisper language name or ISO-639-1 code (e.g. `"catalan"` -> `"ca"`,
/// `"dutch"` -> `"nl"`, `"spanish"` -> `"es"`) so `whisper-server`'s `verbose_json`
/// `language` field matches `MURMUR_WHISPER_LANGUAGES` codes.
pub fn normalize_whisper_language(raw: &str) -> String {
    match raw.trim().to_ascii_lowercase().as_str() {
        "english" => "en",
        "chinese" => "zh",
        "german" => "de",
        "spanish" | "castilian" => "es",
        "russian" => "ru",
        "korean" => "ko",
        "french" => "fr",
        "japanese" => "ja",
        "portuguese" => "pt",
        "turkish" => "tr",
        "polish" => "pl",
        "catalan" | "valencian" => "ca",
        "dutch" | "flemish" => "nl",
        "arabic" => "ar",
        "swedish" => "sv",
        "italian" => "it",
        "indonesian" => "id",
        "hindi" => "hi",
        "finnish" => "fi",
        "vietnamese" => "vi",
        "hebrew" => "he",
        "ukrainian" => "uk",
        "greek" => "el",
        "malay" => "ms",
        "czech" => "cs",
        "romanian" | "moldavian" | "moldovan" => "ro",
        "danish" => "da",
        "hungarian" => "hu",
        "tamil" => "ta",
        "norwegian" => "no",
        "thai" => "th",
        "urdu" => "ur",
        "croatian" => "hr",
        "bulgarian" => "bg",
        "lithuanian" => "lt",
        "latin" => "la",
        "maori" => "mi",
        "malayalam" => "ml",
        "welsh" => "cy",
        "slovak" => "sk",
        "telugu" => "te",
        "persian" => "fa",
        "latvian" => "lv",
        "bengali" => "bn",
        "serbian" => "sr",
        "azerbaijani" => "az",
        "slovenian" => "sl",
        "kannada" => "kn",
        "estonian" => "et",
        "macedonian" => "mk",
        "breton" => "br",
        "basque" => "eu",
        "icelandic" => "is",
        "armenian" => "hy",
        "nepali" => "ne",
        "mongolian" => "mn",
        "bosnian" => "bs",
        "kazakh" => "kk",
        "albanian" => "sq",
        "swahili" => "sw",
        "galician" => "gl",
        "marathi" => "mr",
        "punjabi" | "panjabi" => "pa",
        "sinhala" | "sinhalese" => "si",
        "khmer" => "km",
        "shona" => "sn",
        "yoruba" => "yo",
        "somali" => "so",
        "afrikaans" => "af",
        "occitan" => "oc",
        "georgian" => "ka",
        "belarusian" => "be",
        "tajik" => "tg",
        "sindhi" => "sd",
        "gujarati" => "gu",
        "amharic" => "am",
        "yiddish" => "yi",
        "lao" => "lo",
        "uzbek" => "uz",
        "faroese" => "fo",
        "haitian creole" | "haitian" => "ht",
        "pashto" | "pushto" => "ps",
        "turkmen" => "tk",
        "nynorsk" => "nn",
        "maltese" => "mt",
        "sanskrit" => "sa",
        "luxembourgish" | "letzeburgesch" => "lb",
        "myanmar" | "burmese" => "my",
        "tibetan" => "bo",
        "tagalog" => "tl",
        "malagasy" => "mg",
        "assamese" => "as",
        "tatar" => "tt",
        "hawaiian" => "haw",
        "lingala" => "ln",
        "hausa" => "ha",
        "bashkir" => "ba",
        "javanese" => "jw",
        "sundanese" => "su",
        "cantonese" => "yue",
        other => other,
    }
    .to_string()
}

/// Encodes normalized `[-1.0, 1.0]` 16 kHz mono PCM samples into in-memory 16-bit WAV bytes.
fn encode_wav_16khz_mono(pcm_16khz: &[f32]) -> Result<Vec<u8>, PipelineError> {
    let mut cursor = Cursor::new(Vec::with_capacity(44 + pcm_16khz.len() * 2));
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: TARGET_SAMPLE_RATE,
        bits_per_sample: 16,
        sample_format: SampleFormat::Int,
    };
    {
        let mut writer = hound::WavWriter::new(&mut cursor, spec)?;
        for &sample in pcm_16khz {
            let clamped = (sample.clamp(-1.0, 1.0) * i16::MAX as f32) as i16;
            writer.write_sample(clamped)?;
        }
        writer.finalize()?;
    }
    Ok(cursor.into_inner())
}

#[derive(Debug, Deserialize)]
struct WhisperServerResponse {
    text: String,
    #[serde(default)]
    language: Option<String>,
}

/// Persistent `whisper-server` HTTP backend (`brew install whisper-cpp`) that keeps the model
/// resident in RAM/Metal across clips for sub-second turn-by-turn transcription.
#[derive(Debug, Clone)]
pub struct WhisperServerTranscriber {
    client: reqwest::blocking::Client,
    endpoint: String,
    pub allowed_languages: Vec<String>,
    pub initial_prompt: Option<String>,
}

impl WhisperServerTranscriber {
    pub fn new(server_url: impl AsRef<str>) -> Result<Self, PipelineError> {
        let base = server_url.as_ref().trim().trim_end_matches('/');
        if base.is_empty() {
            return Err(PipelineError::Transcription(
                "whisper-server URL must not be empty".to_string(),
            ));
        }
        let endpoint = if base.ends_with("/inference") {
            base.to_string()
        } else {
            format!("{base}/inference")
        };
        let client = reqwest::blocking::Client::builder()
            .connect_timeout(Duration::from_secs(5))
            .timeout(Duration::from_secs(120))
            .build()
            .map_err(|e| PipelineError::Transcription(e.to_string()))?;

        Ok(Self {
            client,
            endpoint,
            allowed_languages: DEFAULT_ALLOWED_LANGUAGES
                .iter()
                .map(|s| (*s).to_string())
                .collect(),
            initial_prompt: None,
        })
    }

    pub fn with_allowed_languages(mut self, languages: Vec<String>) -> Self {
        self.allowed_languages = languages;
        self
    }

    pub fn with_initial_prompt(mut self, prompt: Option<String>) -> Self {
        self.initial_prompt = prompt.filter(|p| !p.trim().is_empty());
        self
    }

    fn post_inference(
        &self,
        wav_bytes: &[u8],
        language: &str,
    ) -> Result<WhisperServerResponse, PipelineError> {
        let file_part = reqwest::blocking::multipart::Part::bytes(wav_bytes.to_vec())
            .file_name("clip.wav")
            .mime_str("audio/wav")
            .map_err(|e| PipelineError::Transcription(e.to_string()))?;

        let mut form = reqwest::blocking::multipart::Form::new()
            .part("file", file_part)
            .text("response_format", "verbose_json")
            .text("language", language.to_string());

        if let Some(prompt) = &self.initial_prompt {
            form = form.text("prompt", prompt.clone());
        }

        let response = self
            .client
            .post(&self.endpoint)
            .multipart(form)
            .send()
            .map_err(|e| PipelineError::Transcription(format!("whisper-server request failed: {e}")))?;

        let status = response.status();
        if !status.is_success() {
            let body = response.text().unwrap_or_default();
            return Err(PipelineError::Transcription(format!(
                "whisper-server returned {status}: {}",
                body.trim()
            )));
        }

        response
            .json::<WhisperServerResponse>()
            .map_err(|e| PipelineError::Transcription(format!("invalid whisper-server JSON: {e}")))
    }
}

impl Transcriber for WhisperServerTranscriber {
    fn transcribe(&self, pcm_16khz: &[f32]) -> Result<String, PipelineError> {
        let started = Instant::now();
        let wav_bytes = encode_wav_16khz_mono(pcm_16khz)?;

        if let [only_lang] = self.allowed_languages.as_slice() {
            let resp = self.post_inference(&wav_bytes, only_lang)?;
            let text = resp.text.trim().to_string();
            eprintln!(
                "[whisper-server] lang={only_lang} (forced) elapsed_ms={} chars={}",
                started.elapsed().as_millis(),
                text.len()
            );
            return Ok(text);
        }

        let resp = self.post_inference(&wav_bytes, "auto")?;
        let detected = resp
            .language
            .as_deref()
            .map(normalize_whisper_language)
            .filter(|s| !s.is_empty());

        if let Some(primary) = self.allowed_languages.first()
            && let Some(det) = detected.as_deref()
            && !self.allowed_languages.iter().any(|l| l == det)
        {
            let fallback = self.post_inference(&wav_bytes, primary)?;
            let text = fallback.text.trim().to_string();
            eprintln!(
                "[whisper-server] lang=auto detected={det} drifted->retry={primary} elapsed_ms={} chars={}",
                started.elapsed().as_millis(),
                text.len()
            );
            return Ok(text);
        }

        let text = resp.text.trim().to_string();
        eprintln!(
            "[whisper-server] lang=auto detected={} elapsed_ms={} chars={}",
            detected.as_deref().unwrap_or("unknown"),
            started.elapsed().as_millis(),
            text.len()
        );
        Ok(text)
    }
}

/// Timed text segment returned by the Python ASR sidecar (`POST /transcribe`).
#[derive(Debug, Clone, Deserialize)]
pub struct AsrSegment {
    pub start: f64,
    pub end: f64,
    pub text: String,
}

/// JSON response returned by the Python ASR sidecar (`POST /transcribe`).
#[derive(Debug, Clone, Deserialize)]
pub struct AsrResponse {
    pub text: String,
    #[serde(default)]
    pub language: Option<String>,
    #[serde(default)]
    pub language_probability: Option<f64>,
    #[serde(default)]
    pub segments: Vec<AsrSegment>,
}

/// HTTP client for the local Python `faster-whisper` ASR sidecar (`MURMUR_ASR_URL`).
#[derive(Debug, Clone)]
pub struct HttpAsrTranscriber {
    client: reqwest::blocking::Client,
    endpoint: String,
    pub allowed_languages: Vec<String>,
    pub initial_prompt: Option<String>,
    pub lang_min_secs: f32,
    pub lang_min_prob: f32,
    last_language: Arc<Mutex<Option<PreviousLanguage>>>,
}

impl HttpAsrTranscriber {
    pub fn new(server_url: impl AsRef<str>) -> Result<Self, PipelineError> {
        let base = server_url.as_ref().trim().trim_end_matches('/');
        if base.is_empty() {
            return Err(PipelineError::Transcription(
                "ASR sidecar URL must not be empty".to_string(),
            ));
        }
        let endpoint = if base.ends_with("/transcribe") {
            base.to_string()
        } else {
            format!("{base}/transcribe")
        };
        let client = reqwest::blocking::Client::builder()
            .connect_timeout(Duration::from_secs(5))
            .timeout(Duration::from_secs(120))
            .build()
            .map_err(|e| PipelineError::Transcription(e.to_string()))?;

        let defaults = LanguagePolicy::default();
        Ok(Self {
            client,
            endpoint,
            allowed_languages: DEFAULT_ALLOWED_LANGUAGES
                .iter()
                .map(|s| (*s).to_string())
                .collect(),
            initial_prompt: None,
            lang_min_secs: defaults.min_secs,
            lang_min_prob: defaults.min_prob,
            last_language: Arc::new(Mutex::new(None)),
        })
    }

    pub fn with_allowed_languages(mut self, languages: Vec<String>) -> Self {
        self.allowed_languages = languages;
        self
    }

    pub fn with_initial_prompt(mut self, prompt: Option<String>) -> Self {
        self.initial_prompt = prompt.filter(|p| !p.trim().is_empty());
        self
    }

    pub fn with_language_thresholds(mut self, min_secs: f32, min_prob: f32) -> Self {
        self.lang_min_secs = min_secs;
        self.lang_min_prob = min_prob;
        self
    }

    fn language_policy(&self) -> LanguagePolicy {
        LanguagePolicy {
            allowed: self.allowed_languages.clone(),
            min_secs: self.lang_min_secs,
            min_prob: self.lang_min_prob,
            ..LanguagePolicy::default()
        }
    }

    pub fn post_transcribe(
        &self,
        wav_bytes: &[u8],
        language: Option<&str>,
    ) -> Result<AsrResponse, PipelineError> {
        self.post_transcribe_with_allowed(wav_bytes, language, &self.allowed_languages)
    }

    fn post_transcribe_with_allowed(
        &self,
        wav_bytes: &[u8],
        language: Option<&str>,
        allowed_languages: &[String],
    ) -> Result<AsrResponse, PipelineError> {
        let mut req = self
            .client
            .post(&self.endpoint)
            .header(reqwest::header::CONTENT_TYPE, "audio/wav")
            .body(wav_bytes.to_vec());

        let mut query: Vec<(&str, String)> = Vec::new();
        if let Some(lang) = language.filter(|l| !l.is_empty() && *l != "auto") {
            query.push(("language", lang.to_string()));
        } else if !allowed_languages.is_empty() {
            query.push(("languages", allowed_languages.join(",")));
        }
        if let Some(prompt) = self.initial_prompt.as_deref() {
            query.push(("prompt", prompt.to_string()));
        }
        if !query.is_empty() {
            req = req.query(&query);
        }

        let response = req
            .send()
            .map_err(|e| PipelineError::Transcription(format!("ASR sidecar request failed: {e}")))?;

        let status = response.status();
        if !status.is_success() {
            let body = response.text().unwrap_or_default();
            return Err(PipelineError::Transcription(format!(
                "ASR sidecar returned {status}: {}",
                body.trim()
            )));
        }

        response
            .json::<AsrResponse>()
            .map_err(|e| PipelineError::Transcription(format!("invalid ASR sidecar JSON: {e}")))
    }

    fn transcribe_stateless(
        &self,
        pcm_16khz: &[f32],
        language_hint: Option<&str>,
        allowed_languages: &[String],
    ) -> Result<TranscriptionResult, PipelineError> {
        let started = Instant::now();
        let wav_bytes = encode_wav_16khz_mono(pcm_16khz)?;
        let allowed = if allowed_languages.is_empty() {
            self.allowed_languages.clone()
        } else {
            allowed_languages.to_vec()
        };
        let policy = LanguagePolicy {
            allowed,
            min_secs: self.lang_min_secs,
            min_prob: self.lang_min_prob,
            ..LanguagePolicy::default()
        };
        let duration_secs = pcm_16khz.len() as f32 / TARGET_SAMPLE_RATE as f32;
        let now = Utc::now();
        let prev = language_hint.map(|lang| PreviousLanguage {
            language: lang.to_string(),
            at: now,
        });

        if let [only_lang] = policy.allowed.as_slice() {
            let resp = self.post_transcribe_with_allowed(&wav_bytes, Some(only_lang), &policy.allowed)?;
            let text = resp.text.trim().to_string();
            eprintln!(
                "[asr-sidecar] lang={only_lang} (forced) elapsed_ms={} chars={}",
                started.elapsed().as_millis(),
                text.len()
            );
            return Ok(TranscriptionResult {
                text,
                language: Some(only_lang.clone()),
                language_probability: None,
            });
        }

        // Short clip: skip auto-detection and force inherited or primary language directly.
        if duration_secs < policy.min_secs {
            let decision =
                decide_language(&policy, duration_secs, None, None, prev.as_ref(), now);
            let resp = self.post_transcribe_with_allowed(
                &wav_bytes,
                Some(&decision.language),
                &policy.allowed,
            )?;
            let text = resp.text.trim().to_string();
            eprintln!(
                "[asr-sidecar] short={duration_secs:.2}s lang={} ({:?}) elapsed_ms={} chars={}",
                decision.language,
                decision.source,
                started.elapsed().as_millis(),
                text.len()
            );
            return Ok(TranscriptionResult {
                text,
                language: Some(decision.language),
                language_probability: None,
            });
        }

        let resp = self.post_transcribe_with_allowed(&wav_bytes, None, &policy.allowed)?;
        let detected = resp
            .language
            .as_deref()
            .map(normalize_whisper_language)
            .filter(|s| !s.is_empty());
        let prob = resp.language_probability.map(|p| p as f32);
        let decision = decide_language(
            &policy,
            duration_secs,
            detected.as_deref(),
            prob,
            prev.as_ref(),
            now,
        );

        let final_text = if detected.as_deref() != Some(decision.language.as_str()) {
            let fallback = self.post_transcribe_with_allowed(
                &wav_bytes,
                Some(&decision.language),
                &policy.allowed,
            )?;
            fallback.text.trim().to_string()
        } else {
            resp.text.trim().to_string()
        };

        eprintln!(
            "[asr-sidecar] lang={} ({:?}, det={}, p={:.2}) elapsed_ms={} chars={}",
            decision.language,
            decision.source,
            detected.as_deref().unwrap_or("unknown"),
            prob.unwrap_or(0.0),
            started.elapsed().as_millis(),
            final_text.len()
        );
        Ok(TranscriptionResult {
            text: final_text,
            language: Some(decision.language),
            language_probability: (decision.source == LanguageSource::Detected)
                .then_some(prob)
                .flatten(),
        })
    }
}

impl Transcriber for HttpAsrTranscriber {
    fn transcribe(&self, pcm_16khz: &[f32]) -> Result<String, PipelineError> {
        Ok(self.transcribe_with_language(pcm_16khz)?.0)
    }

    fn transcribe_with_language(
        &self,
        pcm_16khz: &[f32],
    ) -> Result<(String, Option<String>), PipelineError> {
        self.transcribe_with_language_at(pcm_16khz, Utc::now())
    }

    fn transcribe_with_language_at(
        &self,
        pcm_16khz: &[f32],
        clip_time: DateTime<Utc>,
    ) -> Result<(String, Option<String>), PipelineError> {
        let started = Instant::now();
        let wav_bytes = encode_wav_16khz_mono(pcm_16khz)?;
        let policy = self.language_policy();
        let duration_secs = pcm_16khz.len() as f32 / TARGET_SAMPLE_RATE as f32;
        let prev = self.last_language.lock().ok().and_then(|g| g.clone());

        if let [only_lang] = policy.allowed.as_slice() {
            let resp = self.post_transcribe(&wav_bytes, Some(only_lang))?;
            let text = resp.text.trim().to_string();
            eprintln!(
                "[asr-sidecar] lang={only_lang} (forced) elapsed_ms={} chars={}",
                started.elapsed().as_millis(),
                text.len()
            );
            return Ok((text, Some(only_lang.clone())));
        }

        // Short clip: skip auto-detection and force inherited or primary language directly.
        if duration_secs < policy.min_secs {
            let decision =
                decide_language(&policy, duration_secs, None, None, prev.as_ref(), clip_time);
            let resp = self.post_transcribe(&wav_bytes, Some(&decision.language))?;
            let text = resp.text.trim().to_string();
            if let Ok(mut guard) = self.last_language.lock() {
                *guard = Some(PreviousLanguage {
                    language: decision.language.clone(),
                    at: clip_time,
                });
            }
            eprintln!(
                "[asr-sidecar] short={duration_secs:.2}s lang={} ({:?}) elapsed_ms={} chars={}",
                decision.language,
                decision.source,
                started.elapsed().as_millis(),
                text.len()
            );
            return Ok((text, Some(decision.language)));
        }

        let resp = self.post_transcribe(&wav_bytes, None)?;
        let detected = resp
            .language
            .as_deref()
            .map(normalize_whisper_language)
            .filter(|s| !s.is_empty());
        let prob = resp.language_probability.map(|p| p as f32);
        let decision = decide_language(
            &policy,
            duration_secs,
            detected.as_deref(),
            prob,
            prev.as_ref(),
            clip_time,
        );

        let final_text = if detected.as_deref() != Some(decision.language.as_str()) {
            let fallback = self.post_transcribe(&wav_bytes, Some(&decision.language))?;
            fallback.text.trim().to_string()
        } else {
            resp.text.trim().to_string()
        };

        if let Ok(mut guard) = self.last_language.lock() {
            *guard = Some(PreviousLanguage {
                language: decision.language.clone(),
                at: clip_time,
            });
        }

        eprintln!(
            "[asr-sidecar] lang={} ({:?}, det={}, p={:.2}) elapsed_ms={} chars={}",
            decision.language,
            decision.source,
            detected.as_deref().unwrap_or("unknown"),
            prob.unwrap_or(0.0),
            started.elapsed().as_millis(),
            final_text.len()
        );
        Ok((final_text, Some(decision.language)))
    }

    fn transcribe_with_hint(
        &self,
        pcm_16khz: &[f32],
        language_hint: Option<&str>,
        allowed_languages: &[String],
    ) -> Result<TranscriptionResult, PipelineError> {
        self.transcribe_stateless(pcm_16khz, language_hint, allowed_languages)
    }
}

/// Orchestrates clip extraction via [`InProcessEngine`] and SQLite persistence / retention cleanup.
pub struct PipelineProcessor<V, T, E> {
    engine: InProcessEngine<V, T, E>,
}

impl<V, T, E> PipelineProcessor<V, T, E>
where
    V: VoiceActivityDetector,
    T: Transcriber,
    E: SpeakerEmbedder,
{
    pub fn new(vad: V, transcriber: T, embedder: E) -> Self {
        Self {
            engine: InProcessEngine::new(vad, transcriber, embedder),
        }
    }

    pub fn with_diarizer(mut self, diarizer: Arc<dyn Diarizer>) -> Self {
        self.engine = self.engine.with_diarizer(diarizer);
        self
    }

    /// Decodes an audio clip (WAV/Opus/M4A), runs VAD, and extracts `(text, embedding)` pairs without holding DB locks.
    pub fn extract_segments(
        &self,
        audio_path: &Path,
    ) -> Result<Vec<(String, Embedding)>, PipelineError> {
        let (segments, _) = self.extract_diarized_segments_with_stats(audio_path)?;
        Ok(segments
            .into_iter()
            .map(|s| (s.text, s.embedding))
            .collect())
    }

    /// Like `extract_segments`, also returning decoded `AudioStats` (duration, RMS, peak).
    pub fn extract_segments_with_stats(
        &self,
        audio_path: &Path,
    ) -> Result<(Vec<(String, Embedding)>, AudioStats), PipelineError> {
        let (segments, stats) = self.extract_diarized_segments_with_stats(audio_path)?;
        Ok((
            segments
                .into_iter()
                .map(|s| (s.text, s.embedding))
                .collect(),
            stats,
        ))
    }

    /// Decodes an audio clip, runs VAD + diarization, and extracts segments with optional clip offsets.
    pub fn extract_diarized_segments_with_stats(
        &self,
        audio_path: &Path,
    ) -> Result<(Vec<ExtractedSegment>, AudioStats), PipelineError> {
        self.extract_diarized_segments_with_stats_at(audio_path, Utc::now())
    }

    /// Like `extract_diarized_segments_with_stats`, delegating all audio processing to [`Engine::process`].
    pub fn extract_diarized_segments_with_stats_at(
        &self,
        audio_path: &Path,
        _clip_time: DateTime<Utc>,
    ) -> Result<(Vec<ExtractedSegment>, AudioStats), PipelineError> {
        let audio_bytes = std::fs::read(audio_path)?;
        let output = self.engine.process(EngineInput {
            audio_bytes,
            content_type: None,
            options: EngineOptions::default(),
        })?;
        let stats = AudioStats {
            duration_secs: output.audio.duration_secs,
            rms: output.audio.rms,
            peak: output.audio.peak,
        };
        let items = if output.is_speech {
            output
                .turns
                .into_iter()
                .map(|t| {
                    let embedding = t.embedding.ok_or_else(|| {
                        PipelineError::Embedding(
                            "engine returned turn without embedding".to_string(),
                        )
                    })?;
                    Ok(ExtractedSegment {
                        text: t.text,
                        embedding,
                        start_secs: Some(t.start_secs),
                        end_secs: Some(t.end_secs),
                        language: t.language,
                    })
                })
                .collect::<Result<Vec<_>, PipelineError>>()?
        } else {
            Vec::new()
        };
        Ok((items, stats))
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
    fn compute_audio_stats_reports_duration_rms_and_peak() {
        let empty = compute_audio_stats(&[]);
        assert_eq!(empty.duration_secs, 0.0);
        assert_eq!(empty.rms, 0.0);
        assert_eq!(empty.peak, 0.0);

        let samples = vec![0.5_f32, -0.5, 0.5, -0.5];
        let stats = compute_audio_stats(&samples);
        assert!((stats.duration_secs - (4.0 / TARGET_SAMPLE_RATE as f32)).abs() < 1e-6);
        assert!((stats.rms - 0.5).abs() < 1e-6);
        assert!((stats.peak - 0.5).abs() < 1e-6);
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
    fn normalize_whisper_language_maps_full_names_and_codes() {
        assert_eq!(normalize_whisper_language("Catalan"), "ca");
        assert_eq!(normalize_whisper_language("spanish"), "es");
        assert_eq!(normalize_whisper_language("ENGLISH"), "en");
        assert_eq!(normalize_whisper_language("dutch"), "nl");
        assert_eq!(normalize_whisper_language("Cantonese"), "yue");
        assert_eq!(normalize_whisper_language("ca"), "ca");
        assert_eq!(normalize_whisper_language("French"), "fr");
    }

    #[test]
    fn whisper_server_response_requires_text_field() {
        assert!(serde_json::from_str::<WhisperServerResponse>("{}").is_err());
        let ok: WhisperServerResponse =
            serde_json::from_str(r#"{"text":"Bon dia","language":"catalan"}"#).unwrap();
        assert_eq!(ok.text, "Bon dia");
    }

    #[test]
    fn whisper_server_transcriber_handles_accepted_and_drifted_languages() {
        use std::io::{Read, Write};
        use std::net::TcpListener;
        use std::sync::{Arc, Mutex};

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let seen_langs = Arc::new(Mutex::new(Vec::<String>::new()));
        let seen_clone = seen_langs.clone();

        let server = std::thread::spawn(move || {
            for _ in 0..3 {
                let (mut stream, _) = listener.accept().unwrap();
                let mut raw = Vec::new();
                let mut chunk = [0_u8; 4096];
                let mut expected_total: Option<usize> = None;
                loop {
                    let n = stream.read(&mut chunk).unwrap();
                    if n == 0 {
                        break;
                    }
                    raw.extend_from_slice(&chunk[..n]);
                    if expected_total.is_none()
                        && let Some(header_end) =
                            raw.windows(4).position(|w| w == b"\r\n\r\n")
                    {
                        let headers = String::from_utf8_lossy(&raw[..header_end]);
                        let content_len = headers
                            .lines()
                            .find_map(|line| {
                                let (k, v) = line.split_once(':')?;
                                k.eq_ignore_ascii_case("content-length")
                                    .then(|| v.trim().parse::<usize>().ok())
                                    .flatten()
                            })
                            .unwrap_or(0);
                        expected_total = Some(header_end + 4 + content_len);
                    }
                    if let Some(total) = expected_total
                        && raw.len() >= total
                    {
                        break;
                    }
                }
                let req = String::from_utf8_lossy(&raw);
                let lang = req
                    .split("name=\"language\"\r\n\r\n")
                    .nth(1)
                    .and_then(|s| s.split("\r\n").next())
                    .unwrap_or("")
                    .to_string();
                let call_idx = {
                    let mut guard = seen_clone.lock().unwrap();
                    guard.push(lang.clone());
                    guard.len()
                };

                // Call 1: auto -> drifts to French (triggers retry call 2 with "ca").
                // Call 3: auto -> accepted "spanish" (no retry).
                let body = match call_idx {
                    1 => r#"{"text":"Bonjour mauvais","language":"french"}"#,
                    2 => r#"{"text":"Bon dia en catala","language":"catalan"}"#,
                    _ => r#"{"text":"Buenos dias","language":"spanish"}"#,
                };
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    body.len(),
                    body
                );
                stream.write_all(resp.as_bytes()).unwrap();
            }
        });

        let transcriber = WhisperServerTranscriber::new(format!("http://{addr}"))
            .unwrap()
            .with_allowed_languages(vec!["ca".into(), "es".into(), "en".into()]);

        let first = transcriber.transcribe(&vec![0.1_f32; 1600]).unwrap();
        assert_eq!(first, "Bon dia en catala");

        let second = transcriber.transcribe(&vec![0.1_f32; 1600]).unwrap();
        assert_eq!(second, "Buenos dias");

        server.join().unwrap();
        assert_eq!(
            *seen_langs.lock().unwrap(),
            vec!["auto", "ca", "auto"]
        );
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

    #[test]
    fn audio_format_detects_wav_opus_and_m4a() {
        assert_eq!(
            AudioFormat::detect(None, b"RIFF\x24\x00\x00\x00WAVEfmt "),
            Some(AudioFormat::Wav)
        );
        assert_eq!(
            AudioFormat::detect(None, b"OggS\x00\x02\x00\x00"),
            Some(AudioFormat::OggOpus)
        );
        assert_eq!(
            AudioFormat::detect(None, b"\x00\x00\x00\x20ftypM4A "),
            Some(AudioFormat::M4a)
        );
        assert_eq!(
            AudioFormat::detect(Some("audio/ogg; codecs=opus"), b""),
            Some(AudioFormat::OggOpus)
        );
        assert_eq!(
            AudioFormat::detect(Some("audio/mp4"), b""),
            Some(AudioFormat::M4a)
        );
        assert_eq!(AudioFormat::detect(None, b"not-audio"), None);
    }

    #[test]
    fn decode_audio_16khz_mono_decodes_m4a_fixture_to_expected_sample_count() {
        let fixture = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/tone_1s.m4a");
        let pcm = decode_audio_16khz_mono(&fixture).unwrap();
        assert!(
            (15_000..=17_500).contains(&pcm.len()),
            "expected ~16000 samples for 1s fixture, got {}",
            pcm.len()
        );
        let stats = compute_audio_stats(&pcm);
        assert!(stats.rms > 0.05, "expected non-silent tone, rms={}", stats.rms);
    }

    #[test]
    fn decode_audio_16khz_mono_rejects_unrecognized_bytes() {
        let dir = tempfile::tempdir().unwrap();
        let bad = dir.path().join("bad.bin");
        std::fs::write(&bad, b"not-an-audio-file").unwrap();
        let err = decode_audio_16khz_mono(&bad).unwrap_err();
        assert!(matches!(err, PipelineError::UnsupportedFormat(_)));
    }

    #[test]
    fn http_asr_transcriber_sends_wav_and_parses_response() {
        use std::io::{Read, Write};
        use std::net::TcpListener;
        use std::sync::{Arc, Mutex};

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let seen_requests = Arc::new(Mutex::new(Vec::<(String, String, bool)>::new()));
        let seen_clone = seen_requests.clone();

        let server = std::thread::spawn(move || {
            let responses = [
                r#"{"text":"Bon dia","language":"ca","language_probability":0.94,"segments":[{"start":0.0,"end":0.1,"text":"Bon dia"}]}"#,
            ];
            for body_json in responses {
                let (mut stream, _) = listener.accept().unwrap();
                let mut raw = Vec::new();
                let mut chunk = [0_u8; 4096];
                let mut expected_total: Option<usize> = None;
                let mut header_end_pos = 0usize;
                loop {
                    let n = stream.read(&mut chunk).unwrap();
                    if n == 0 {
                        break;
                    }
                    raw.extend_from_slice(&chunk[..n]);
                    if expected_total.is_none()
                        && let Some(pos) = raw.windows(4).position(|w| w == b"\r\n\r\n")
                    {
                        header_end_pos = pos + 4;
                        let headers = String::from_utf8_lossy(&raw[..pos]);
                        let content_len = headers
                            .lines()
                            .find_map(|l| {
                                let (k, v) = l.split_once(':')?;
                                k.eq_ignore_ascii_case("content-length")
                                    .then(|| v.trim().parse::<usize>().ok())?
                            })
                            .unwrap_or(0);
                        expected_total = Some(header_end_pos + content_len);
                    }
                    if let Some(total) = expected_total
                        && raw.len() >= total
                    {
                        break;
                    }
                }
                let head = String::from_utf8_lossy(&raw[..header_end_pos]);
                let first_line = head.lines().next().unwrap_or("").to_string();
                let content_type = head
                    .lines()
                    .find_map(|l| {
                        let (k, v) = l.split_once(':')?;
                        k.eq_ignore_ascii_case("content-type")
                            .then(|| v.trim().to_ascii_lowercase())
                    })
                    .unwrap_or_default();
                let body = &raw[header_end_pos..];
                let is_wav = body.len() >= 12 && &body[0..4] == b"RIFF" && &body[8..12] == b"WAVE";
                seen_clone
                    .lock()
                    .unwrap()
                    .push((first_line, content_type, is_wav));

                let reply = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    body_json.len(),
                    body_json
                );
                stream.write_all(reply.as_bytes()).unwrap();
            }
        });

        let transcriber = HttpAsrTranscriber::new(format!("http://{addr}")).unwrap();
        let text = transcriber.transcribe(&vec![0.1_f32; 1600]).unwrap();
        assert_eq!(text, "Bon dia");

        server.join().unwrap();
        let reqs = seen_requests.lock().unwrap();
        assert_eq!(reqs.len(), 1);
        assert!(reqs[0].0.starts_with("POST /transcribe"));
        assert_eq!(reqs[0].1, "audio/wav");
        assert!(reqs[0].2, "expected RIFF/WAVE payload");
    }

    #[test]
    fn http_asr_transcriber_with_hint_handles_short_low_conf_and_high_conf_clips() {
        use std::io::{Read, Write};
        use std::net::TcpListener;
        use std::sync::{Arc, Mutex};

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let seen_paths = Arc::new(Mutex::new(Vec::<String>::new()));
        let seen_clone = seen_paths.clone();

        let server = std::thread::spawn(move || {
            let responses = [
                // 1. Short clip with hint="es" -> forced ?language=es
                r#"{"text":"Vale","language":"es","language_probability":1.0,"segments":[]}"#,
                // 2. Long clip auto-detect -> low prob (0.40 < 0.60)
                r#"{"text":"Noise","language":"en","language_probability":0.40,"segments":[]}"#,
                // 3. Long clip retry with hint="es"
                r#"{"text":"Retried in Spanish","language":"es","language_probability":1.0,"segments":[]}"#,
                // 4. Long clip auto-detect -> high prob (0.92 >= 0.60), accepted without retry
                r#"{"text":"Bon dia a tothom","language":"ca","language_probability":0.92,"segments":[]}"#,
            ];
            for body_json in responses {
                let (mut stream, _) = listener.accept().unwrap();
                let mut raw = Vec::new();
                let mut chunk = [0_u8; 4096];
                let mut expected_total: Option<usize> = None;
                let mut header_end_pos = 0usize;
                loop {
                    let n = stream.read(&mut chunk).unwrap();
                    if n == 0 {
                        break;
                    }
                    raw.extend_from_slice(&chunk[..n]);
                    if expected_total.is_none()
                        && let Some(pos) = raw.windows(4).position(|w| w == b"\r\n\r\n")
                    {
                        header_end_pos = pos + 4;
                        let headers = String::from_utf8_lossy(&raw[..pos]);
                        let content_len = headers
                            .lines()
                            .find_map(|l| {
                                let (k, v) = l.split_once(':')?;
                                k.eq_ignore_ascii_case("content-length")
                                    .then(|| v.trim().parse::<usize>().ok())?
                            })
                            .unwrap_or(0);
                        expected_total = Some(header_end_pos + content_len);
                    }
                    if let Some(total) = expected_total
                        && raw.len() >= total
                    {
                        break;
                    }
                }
                let head = String::from_utf8_lossy(&raw[..header_end_pos]);
                let first_line = head.lines().next().unwrap_or("").to_string();
                seen_clone.lock().unwrap().push(first_line);

                let reply = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    body_json.len(),
                    body_json
                );
                stream.write_all(reply.as_bytes()).unwrap();
            }
        });

        let transcriber = HttpAsrTranscriber::new(format!("http://{addr}")).unwrap();
        let allowed = vec!["ca".to_string(), "es".to_string(), "en".to_string()];

        // 1. Short clip (0.5 s < 3.0 s) forces the hint directly without auto-detect.
        let short_res = transcriber
            .transcribe_with_hint(&vec![0.1_f32; 8_000], Some("es"), &allowed)
            .unwrap();
        assert_eq!(short_res.text, "Vale");
        assert_eq!(short_res.language.as_deref(), Some("es"));
        assert_eq!(short_res.language_probability, None);

        // 2. Long clip (3.5 s) with low-confidence detection retries with the hint.
        let low_conf = transcriber
            .transcribe_with_hint(&vec![0.1_f32; 56_000], Some("es"), &allowed)
            .unwrap();
        assert_eq!(low_conf.text, "Retried in Spanish");
        assert_eq!(low_conf.language.as_deref(), Some("es"));
        assert_eq!(low_conf.language_probability, None);

        // 3. Long clip (3.5 s) with high-confidence detection accepts directly and reports probability.
        let high_conf = transcriber
            .transcribe_with_hint(&vec![0.1_f32; 56_000], Some("es"), &allowed)
            .unwrap();
        assert_eq!(high_conf.text, "Bon dia a tothom");
        assert_eq!(high_conf.language.as_deref(), Some("ca"));
        assert!((high_conf.language_probability.unwrap() - 0.92).abs() < 1e-4);

        server.join().unwrap();
        let paths = seen_paths.lock().unwrap();
        assert_eq!(paths.len(), 4);
        assert!(paths[0].starts_with("POST /transcribe?language=es "));
        assert!(paths[1].starts_with("POST /transcribe?languages=ca%2Ces%2Cen "));
        assert!(paths[2].starts_with("POST /transcribe?language=es "));
        assert!(paths[3].starts_with("POST /transcribe?languages=ca%2Ces%2Cen "));
    }

    #[test]
    fn fake_diarizer_splits_clip_into_turns_resolves_overlaps_and_drops_short_turns() {
        struct FakeDiarizer;
        impl Diarizer for FakeDiarizer {
            fn diarize(&self, _pcm_16khz: &[f32]) -> Result<Vec<SpeakerTurn>, PipelineError> {
                Ok(vec![
                    SpeakerTurn {
                        start_secs: 0.0,
                        end_secs: 2.0,
                        local_label: "SPEAKER_00".into(),
                    },
                    // Overlaps [1.5, 2.0] with longer first turn -> trimmed to [2.0, 3.0].
                    SpeakerTurn {
                        start_secs: 1.5,
                        end_secs: 3.0,
                        local_label: "SPEAKER_01".into(),
                    },
                    // Too short (< 0.5 s) -> dropped.
                    SpeakerTurn {
                        start_secs: 3.1,
                        end_secs: 3.4,
                        local_label: "SPEAKER_00".into(),
                    },
                ])
            }
        }

        struct LengthTagTranscriber;
        impl Transcriber for LengthTagTranscriber {
            fn transcribe(&self, pcm_16khz: &[f32]) -> Result<String, PipelineError> {
                Ok(format!("samples={}", pcm_16khz.len()))
            }
        }

        struct MeanSignEmbedder;
        impl SpeakerEmbedder for MeanSignEmbedder {
            fn extract_embedding(&self, pcm_16khz: &[f32]) -> Result<Embedding, PipelineError> {
                let mean = pcm_16khz.iter().copied().sum::<f32>() / pcm_16khz.len().max(1) as f32;
                if mean >= 0.0 {
                    Ok(vec![1.0, 0.0, 0.0])
                } else {
                    Ok(vec![0.0, 1.0, 0.0])
                }
            }
        }

        let dir = tempfile::tempdir().unwrap();
        let wav_path = dir.path().join("two_turns.wav");
        // 4 seconds: first 2 s positive DC (+0.2), next 2 s negative DC (-0.2).
        let mut samples = vec![0.2_f32; 2 * TARGET_SAMPLE_RATE as usize];
        samples.extend(vec![-0.2_f32; 2 * TARGET_SAMPLE_RATE as usize]);
        write_test_wav(&wav_path, &samples);

        let processor = PipelineProcessor::new(
            WholeClipVad::default(),
            LengthTagTranscriber,
            MeanSignEmbedder,
        )
        .with_diarizer(Arc::new(FakeDiarizer));

        let (segments, _) = processor
            .extract_diarized_segments_with_stats(&wav_path)
            .unwrap();
        assert_eq!(segments.len(), 2);
        assert_eq!(segments[0].text, "samples=32000");
        assert_eq!(segments[0].start_secs, Some(0.0));
        assert_eq!(segments[0].end_secs, Some(2.0));
        assert_eq!(segments[0].embedding, vec![1.0, 0.0, 0.0]);

        assert_eq!(segments[1].text, "samples=16000");
        assert_eq!(segments[1].start_secs, Some(2.0));
        assert_eq!(segments[1].end_secs, Some(3.0));
        assert_eq!(segments[1].embedding, vec![0.0, 1.0, 0.0]);
    }

    #[test]
    fn resolve_non_overlapping_turns_handles_chained_three_turn_overlap() {
        let turns = vec![
            SpeakerTurn {
                start_secs: 0.0,
                end_secs: 6.0,
                local_label: "A".into(),
            },
            SpeakerTurn {
                start_secs: 4.0,
                end_secs: 7.0,
                local_label: "B".into(),
            },
            SpeakerTurn {
                start_secs: 5.0,
                end_secs: 8.0,
                local_label: "C".into(),
            },
        ];
        let resolved = resolve_non_overlapping_turns(&turns, 10.0, 0.5);
        for pair in resolved.windows(2) {
            assert!(
                pair[0].end_secs <= pair[1].start_secs,
                "turns still overlap: {:?} vs {:?}",
                pair[0],
                pair[1]
            );
        }
        assert_eq!(resolved.len(), 2);
        assert_eq!((resolved[0].start_secs, resolved[0].end_secs), (0.0, 6.0));
        assert_eq!((resolved[1].start_secs, resolved[1].end_secs), (6.0, 8.0));
    }
}
