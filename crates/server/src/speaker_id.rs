//! Speaker identification post-processor (`speaker_id`) using sliding windows + WeSpeaker ONNX.

use std::f32::consts::PI;
use std::io::Write;
use std::path::Path;
use std::process::{Command, Stdio};
use std::sync::{Arc, Mutex};

use murmur_core::clip::AudioFormat;
use murmur_core::speaker::{
    DetectedVoice, Embedding, HOP_SECS, INTRA_CLIP_MERGE_THRESHOLD, MIN_SPEECH_SECS,
    SINGLE_VOICE_MAX_SECS, WINDOW_SECS, cluster_window_embeddings, normalize_embedding,
};
use ort::environment::Environment;
use ort::session::Session;
use ort::value::Tensor;
use rustfft::FftPlanner;
use rustfft::num_complex::Complex;

use crate::db::SqliteStore;
use crate::processor::{ClipContext, PostProcessor};
use crate::storage::StoredAudio;

const SAMPLE_RATE: usize = 16_000;
const FRAME_LEN: usize = 400; // 25 ms at 16 kHz
const FRAME_HOP: usize = 160; // 10 ms at 16 kHz
const FFT_SIZE: usize = 512;
const NUM_MEL_BINS: usize = 80;

/// Abstraction for extracting participating voice embeddings from raw clip audio.
pub trait VoiceExtractor: Send + Sync + 'static {
    fn extract_voices(&self, audio: &StoredAudio) -> Result<Vec<DetectedVoice>, String>;
}

/// WeSpeaker CAM++ ONNX extractor (`feats: [1, T, 80]` -> `embs: [1, 512]`) with sliding windows.
pub struct WeSpeakerOnnxExtractor {
    _env: Environment,
    session: Mutex<Session>,
    window_merge_threshold: f32,
}

impl WeSpeakerOnnxExtractor {
    pub fn load(model_path: impl AsRef<Path>, window_merge_threshold: f32) -> Result<Self, String> {
        let env = ort::init()
            .build()
            .map_err(|e| format!("failed to initialize ONNX Runtime environment: {e}"))?;
        let session = Session::builder(&env)
            .map_err(|e| format!("failed to create ONNX session builder: {e}"))?
            .with_intra_threads(2)
            .map_err(|e| format!("failed to set ONNX threads: {e}"))?
            .commit_from_file(model_path.as_ref())
            .map_err(|e| {
                format!(
                    "failed to load ONNX speaker model `{}`: {e}",
                    model_path.as_ref().display()
                )
            })?;
        Ok(Self {
            _env: env,
            session: Mutex::new(session),
            window_merge_threshold,
        })
    }

    fn run_embedding(&self, samples: &[f32]) -> Result<Embedding, String> {
        let frames = compute_fbank_80(samples);
        if frames.len() < 10 {
            return Err("window too short for fbank extraction".to_string());
        }
        let num_frames = frames.len();
        let mut flat = Vec::with_capacity(num_frames * NUM_MEL_BINS);
        for frame in frames {
            flat.extend_from_slice(&frame);
        }

        let input = Tensor::from_array(([1usize, num_frames, NUM_MEL_BINS], flat))
            .map_err(|e| format!("failed to build ONNX input tensor: {e}"))?;
        let mut session = self
            .session
            .lock()
            .map_err(|_| "ONNX session lock poisoned".to_string())?;
        let outputs = session
            .run(ort::inputs![input])
            .map_err(|e| format!("ONNX inference failed: {e}"))?;
        let (_, emb_slice) = outputs[0]
            .try_extract_tensor::<f32>()
            .map_err(|e| format!("failed to extract ONNX embedding tensor: {e}"))?;
        normalize_embedding(emb_slice).map_err(|e| e.to_string())
    }
}

impl VoiceExtractor for WeSpeakerOnnxExtractor {
    fn extract_voices(&self, audio: &StoredAudio) -> Result<Vec<DetectedVoice>, String> {
        let samples = decode_to_pcm16k_mono(audio)?;
        let duration_secs = samples.len() as f32 / SAMPLE_RATE as f32;
        if duration_secs < MIN_SPEECH_SECS {
            return Ok(Vec::new());
        }

        let window_samples = (WINDOW_SECS * SAMPLE_RATE as f32) as usize;
        let hop_samples = (HOP_SECS * SAMPLE_RATE as f32) as usize;
        let single_max_samples = (SINGLE_VOICE_MAX_SECS * SAMPLE_RATE as f32) as usize;

        let mut windows: Vec<(f32, f32, Embedding)> = Vec::new();
        if samples.len() <= single_max_samples {
            let emb = self.run_embedding(&samples)?;
            windows.push((0.0, duration_secs, emb));
        } else {
            let mut offset = 0usize;
            while offset < samples.len() {
                let end = (offset + window_samples).min(samples.len());
                if end - offset < (MIN_SPEECH_SECS * SAMPLE_RATE as f32) as usize {
                    break;
                }
                let slice = &samples[offset..end];
                if rms(slice) >= 0.005 {
                    let emb = self.run_embedding(slice)?;
                    windows.push((
                        offset as f32 / SAMPLE_RATE as f32,
                        end as f32 / SAMPLE_RATE as f32,
                        emb,
                    ));
                }
                if end == samples.len() {
                    break;
                }
                offset += hop_samples;
            }
        }

        if windows.is_empty() {
            return Ok(Vec::new());
        }

        cluster_window_embeddings(&windows, self.window_merge_threshold.min(INTRA_CLIP_MERGE_THRESHOLD))
            .map_err(|e| e.to_string())
    }
}

/// Post-processor that identifies and clusters participating speakers in each stored clip.
pub struct SpeakerIdProcessor {
    extractor: Arc<dyn VoiceExtractor>,
    match_threshold: f32,
    suggestion_threshold: f32,
}

impl SpeakerIdProcessor {
    pub const NAME: &'static str = "speaker_id";

    pub fn new(
        extractor: Arc<dyn VoiceExtractor>,
        match_threshold: f32,
        suggestion_threshold: f32,
    ) -> Self {
        Self {
            extractor,
            match_threshold,
            suggestion_threshold,
        }
    }
}

impl PostProcessor for SpeakerIdProcessor {
    fn name(&self) -> &'static str {
        Self::NAME
    }

    fn process(&self, ctx: &ClipContext, store: &Mutex<SqliteStore>) -> Result<(), String> {
        let voices = self.extractor.extract_voices(&ctx.audio)?;
        let mut guard = store
            .lock()
            .map_err(|_| "store lock poisoned".to_string())?;
        guard
            .replace_clip_participants(
                &ctx.clip.id,
                &voices,
                self.match_threshold,
                self.suggestion_threshold,
            )
            .map_err(|e| e.to_string())?;
        Ok(())
    }
}

fn rms(samples: &[f32]) -> f32 {
    if samples.is_empty() {
        return 0.0;
    }
    let sum_sq: f64 = samples.iter().map(|&s| f64::from(s) * f64::from(s)).sum();
    (sum_sq / samples.len() as f64).sqrt() as f32
}

/// Decodes WAV natively (if 16 kHz mono) or delegates compressed audio (Opus/M4A/other WAV) to `ffmpeg`.
fn decode_to_pcm16k_mono(audio: &StoredAudio) -> Result<Vec<f32>, String> {
    if AudioFormat::detect(Some(&audio.content_type), &audio.bytes) == Some(AudioFormat::Wav)
        && let Ok(mut reader) = hound::WavReader::new(std::io::Cursor::new(&audio.bytes))
    {
        let spec = reader.spec();
        if spec.channels == 1 && spec.sample_rate == SAMPLE_RATE as u32 {
            let samples: Result<Vec<f32>, _> = match spec.sample_format {
                hound::SampleFormat::Int => reader
                    .samples::<i16>()
                    .map(|s| s.map(|v| v as f32 / 32768.0))
                    .collect(),
                hound::SampleFormat::Float => reader.samples::<f32>().collect(),
            };
            if let Ok(pcm) = samples {
                return Ok(pcm);
            }
        }
    }

    // shortcut: shells out to `ffmpeg` for Opus/M4A decoding; upgrade to pure-Rust decoder if bundling without ffmpeg.
    // Write to a temp file rather than piping stdin so large clips (>64 KiB) never deadlock against ffmpeg stdout.
    let mut tmp = tempfile::NamedTempFile::new()
        .map_err(|e| format!("failed to create temp file for ffmpeg decode: {e}"))?;
    tmp.write_all(&audio.bytes)
        .map_err(|e| format!("failed to write temp audio file: {e}"))?;
    tmp.flush()
        .map_err(|e| format!("failed to flush temp audio file: {e}"))?;

    let output = Command::new("ffmpeg")
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
        ])
        .arg(tmp.path())
        .args([
            "-f",
            "f32le",
            "-ac",
            "1",
            "-ar",
            "16000",
            "pipe:1",
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .map_err(|e| format!("failed to run ffmpeg for audio decoding: {e}"))?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(format!("ffmpeg decode failed: {}", stderr.trim()));
    }

    let (chunks, _) = output.stdout.as_chunks::<4>();
    let samples: Vec<f32> = chunks.iter().map(|&b| f32::from_le_bytes(b)).collect();
    Ok(samples)
}

/// Computes Kaldi/WeSpeaker-compatible 80-dim log-Mel filterbank features with per-window CMN.
pub fn compute_fbank_80(samples: &[f32]) -> Vec<[f32; NUM_MEL_BINS]> {
    if samples.len() < FRAME_LEN {
        return Vec::new();
    }

    let num_frames = 1 + (samples.len() - FRAME_LEN) / FRAME_HOP;
    // Kaldi Povey window: (0.5 - 0.5 * cos(2*pi*i/(N-1)))^0.85, matching torchaudio/WeSpeaker.
    let window: Vec<f32> = (0..FRAME_LEN)
        .map(|i| {
            let hann = 0.5 - 0.5 * (2.0 * PI * i as f32 / (FRAME_LEN - 1) as f32).cos();
            hann.max(0.0).powf(0.85)
        })
        .collect();
    let mel_bank = build_mel_filterbank(SAMPLE_RATE, FFT_SIZE, NUM_MEL_BINS, 20.0, 7600.0);

    let mut planner = FftPlanner::<f32>::new();
    let fft = planner.plan_fft_forward(FFT_SIZE);
    let mut fft_buf = vec![Complex::new(0.0_f32, 0.0_f32); FFT_SIZE];
    let spec_len = FFT_SIZE / 2 + 1;
    let mut power = vec![0.0_f32; spec_len];

    let mut features = Vec::with_capacity(num_frames);

    for f in 0..num_frames {
        let start = f * FRAME_HOP;
        let frame = &samples[start..start + FRAME_LEN];

        // Scale to Kaldi int16 range ([-32768, 32767]) so quiet speech never hits the log floor.
        let mean = (frame.iter().sum::<f32>() / FRAME_LEN as f32) * 32768.0;
        let mut prev = frame[0] * 32768.0 - mean;
        for (i, &s) in frame.iter().enumerate() {
            let centered = s * 32768.0 - mean;
            let pre = if i == 0 {
                centered * (1.0 - 0.97)
            } else {
                centered - 0.97 * prev
            };
            prev = centered;
            fft_buf[i] = Complex::new(pre * window[i], 0.0);
        }
        for slot in &mut fft_buf[FRAME_LEN..FFT_SIZE] {
            *slot = Complex::new(0.0, 0.0);
        }

        fft.process(&mut fft_buf);
        for (k, p) in power.iter_mut().enumerate() {
            *p = fft_buf[k].norm_sqr();
        }

        let mut mel_frame = [0.0_f32; NUM_MEL_BINS];
        for (m, weights) in mel_bank.iter().enumerate() {
            let energy: f32 = weights.iter().map(|&(bin, w)| power[bin] * w).sum();
            mel_frame[m] = energy.max(1e-10).ln();
        }
        features.push(mel_frame);
    }

    // Per-utterance Cepstral Mean Normalization (CMN) as expected by WeSpeaker CAM++.
    let mut col_mean = [0.0_f64; NUM_MEL_BINS];
    for frame in &features {
        for (m, &v) in frame.iter().enumerate() {
            col_mean[m] += f64::from(v);
        }
    }
    let inv_n = 1.0 / features.len() as f64;
    for mean in &mut col_mean {
        *mean *= inv_n;
    }
    for frame in &mut features {
        for (m, v) in frame.iter_mut().enumerate() {
            *v = (f64::from(*v) - col_mean[m]) as f32;
        }
    }

    features
}

fn hz_to_mel(hz: f32) -> f32 {
    1127.0 * (1.0 + hz / 700.0).ln()
}

fn mel_to_hz(mel: f32) -> f32 {
    700.0 * ((mel / 1127.0).exp() - 1.0)
}

fn build_mel_filterbank(
    sample_rate: usize,
    fft_size: usize,
    num_bins: usize,
    low_freq: f32,
    high_freq: f32,
) -> Vec<Vec<(usize, f32)>> {
    let low_mel = hz_to_mel(low_freq);
    let high_mel = hz_to_mel(high_freq);
    let mel_points: Vec<f32> = (0..=num_bins + 1)
        .map(|i| low_mel + (high_mel - low_mel) * (i as f32) / ((num_bins + 1) as f32))
        .collect();
    let hz_points: Vec<f32> = mel_points.into_iter().map(mel_to_hz).collect();
    let bin_hz = sample_rate as f32 / fft_size as f32;
    let spec_len = fft_size / 2 + 1;

    (0..num_bins)
        .map(|m| {
            let left = hz_points[m];
            let center = hz_points[m + 1];
            let right = hz_points[m + 2];
            let mut weights = Vec::new();
            for k in 0..spec_len {
                let freq = k as f32 * bin_hz;
                let w = if freq >= left && freq <= center && center > left {
                    (freq - left) / (center - left)
                } else if freq > center && freq <= right && right > center {
                    (right - freq) / (right - center)
                } else {
                    0.0
                };
                if w > 0.0 {
                    weights.push((k, w));
                }
            }
            weights
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fbank_produces_expected_frame_count_and_zero_mean_cmn() {
        // 1 second of 440 Hz sine at 16 kHz -> 98 frames (1 + (16000 - 400) / 160).
        let samples: Vec<f32> = (0..SAMPLE_RATE)
            .map(|i| 0.25 * (2.0 * PI * 440.0 * i as f32 / SAMPLE_RATE as f32).sin())
            .collect();
        let feats = compute_fbank_80(&samples);
        assert_eq!(feats.len(), 98);
        let mean_bin0: f32 = feats.iter().map(|f| f[0]).sum::<f32>() / feats.len() as f32;
        assert!(mean_bin0.abs() < 1e-4, "expected CMN mean ~0, got {mean_bin0}");
    }
}
