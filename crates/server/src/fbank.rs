//! Pure-Rust Kaldi-compatible 80-bin Mel Filterbank (Fbank) extractor for WeSpeaker ONNX models.

use std::f32::consts::PI;

use rustfft::FftPlanner;
use rustfft::num_complex::Complex;

pub const SAMPLE_RATE: usize = 16_000;
pub const FRAME_LENGTH: usize = 400; // 25 ms at 16 kHz
pub const FRAME_SHIFT: usize = 160; // 10 ms at 16 kHz
pub const FFT_SIZE: usize = 512;
pub const NUM_MEL_BINS: usize = 80;
const LOW_FREQ_HZ: f32 = 20.0;
const HIGH_FREQ_HZ: f32 = 8_000.0;
const PREEMPH_COEFF: f32 = 0.97;
const LOG_ENERGY_FLOOR: f32 = 1.1920929e-7; // f32::EPSILON

fn hz_to_mel(hz: f32) -> f32 {
    1127.0 * (1.0 + hz / 700.0).ln()
}

/// Builds 80 triangular HTK mel-scale filterbank weights over `FFT_SIZE / 2 + 1` FFT bins.
fn build_mel_filterbank() -> Vec<Vec<(usize, f32)>> {
    let num_fft_bins = FFT_SIZE / 2;
    let fft_bin_width = SAMPLE_RATE as f32 / FFT_SIZE as f32;
    let mel_low = hz_to_mel(LOW_FREQ_HZ);
    let mel_high = hz_to_mel(HIGH_FREQ_HZ);
    let mel_delta = (mel_high - mel_low) / (NUM_MEL_BINS + 1) as f32;

    let mut filters = Vec::with_capacity(NUM_MEL_BINS);
    for bin in 0..NUM_MEL_BINS {
        let left_mel = mel_low + bin as f32 * mel_delta;
        let center_mel = mel_low + (bin + 1) as f32 * mel_delta;
        let right_mel = mel_low + (bin + 2) as f32 * mel_delta;

        let mut weights = Vec::new();
        for fft_bin in 0..num_fft_bins {
            let freq = fft_bin_width * fft_bin as f32;
            let mel = hz_to_mel(freq);
            if mel > left_mel && mel < right_mel {
                let weight = if mel <= center_mel {
                    (mel - left_mel) / (center_mel - left_mel)
                } else {
                    (right_mel - mel) / (right_mel - center_mel)
                };
                if weight > 0.0 {
                    weights.push((fft_bin, weight));
                }
            }
        }
        filters.push(weights);
    }
    filters
}

fn hamming_window(len: usize) -> Vec<f32> {
    let denom = (len.saturating_sub(1)).max(1) as f32;
    (0..len)
        .map(|n| 0.54 - 0.46 * (2.0 * PI * n as f32 / denom).cos())
        .collect()
}

/// Extracts Kaldi-compatible 80-bin log-mel Fbank features with per-utterance Cepstral Mean
/// Normalization (CMN) from 16 kHz mono PCM samples in `[-1.0, 1.0]`.
///
/// Returns `(num_frames, flat_features)` laid out as `[num_frames, 80]`.
pub fn extract_kaldi_fbank(pcm_16khz: &[f32]) -> (usize, Vec<f32>) {
    if pcm_16khz.is_empty() {
        return (0, Vec::new());
    }

    // Pad very short clips (< 25 ms) to one full frame so ONNX inference always gets T >= 1.
    let padded: Vec<f32>;
    let signal: &[f32] = if pcm_16khz.len() < FRAME_LENGTH {
        padded = pcm_16khz
            .iter()
            .copied()
            .chain(std::iter::repeat_n(0.0, FRAME_LENGTH - pcm_16khz.len()))
            .collect();
        &padded
    } else {
        pcm_16khz
    };

    let num_frames = (signal.len() - FRAME_LENGTH) / FRAME_SHIFT + 1;
    let window = hamming_window(FRAME_LENGTH);
    let mel_filters = build_mel_filterbank();

    let mut planner = FftPlanner::<f32>::new();
    let fft = planner.plan_fft_forward(FFT_SIZE);
    let mut fft_buf = vec![Complex::new(0.0_f32, 0.0_f32); FFT_SIZE];
    let mut power = vec![0.0_f32; FFT_SIZE / 2];

    let mut features = vec![0.0_f32; num_frames * NUM_MEL_BINS];
    let mut bin_sums = vec![0.0_f64; NUM_MEL_BINS];

    for frame_idx in 0..num_frames {
        let start = frame_idx * FRAME_SHIFT;
        let slice = &signal[start..start + FRAME_LENGTH];

        // Scale to Kaldi int16 range and remove per-frame DC offset.
        let mean = slice.iter().map(|&s| s * 32_768.0).sum::<f32>() / FRAME_LENGTH as f32;

        // Pre-emphasis + Hamming window into zero-padded FFT buffer.
        let mut prev = slice[0] * 32_768.0 - mean;
        for i in 0..FRAME_LENGTH {
            let cur = slice[i] * 32_768.0 - mean;
            let preemph = if i == 0 {
                cur - PREEMPH_COEFF * cur
            } else {
                cur - PREEMPH_COEFF * prev
            };
            prev = cur;
            fft_buf[i] = Complex::new(preemph * window[i], 0.0);
        }
        for slot in &mut fft_buf[FRAME_LENGTH..FFT_SIZE] {
            *slot = Complex::new(0.0, 0.0);
        }

        fft.process(&mut fft_buf);

        for (bin, c) in fft_buf.iter().take(FFT_SIZE / 2).enumerate() {
            power[bin] = c.re * c.re + c.im * c.im;
        }

        let row_offset = frame_idx * NUM_MEL_BINS;
        for (m, weights) in mel_filters.iter().enumerate() {
            let mut energy = 0.0_f32;
            for &(fft_bin, w) in weights {
                energy += power[fft_bin] * w;
            }
            let log_e = energy.max(LOG_ENERGY_FLOOR).ln();
            features[row_offset + m] = log_e;
            bin_sums[m] += log_e as f64;
        }
    }

    // Per-utterance Cepstral Mean Normalization (CMN) as required by WeSpeaker models.
    let inv_frames = 1.0 / num_frames as f64;
    for m in 0..NUM_MEL_BINS {
        let bin_mean = (bin_sums[m] * inv_frames) as f32;
        for frame_idx in 0..num_frames {
            features[frame_idx * NUM_MEL_BINS + m] -= bin_mean;
        }
    }

    (num_frames, features)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_pcm_produces_zero_frames() {
        let (frames, feats) = extract_kaldi_fbank(&[]);
        assert_eq!(frames, 0);
        assert!(feats.is_empty());
    }

    #[test]
    fn one_second_tone_produces_expected_frames_and_zero_mean_cmn() {
        let pcm: Vec<f32> = (0..SAMPLE_RATE)
            .map(|i| 0.3 * (2.0 * PI * 440.0 * i as f32 / SAMPLE_RATE as f32).sin())
            .collect();
        let (frames, feats) = extract_kaldi_fbank(&pcm);
        assert_eq!(frames, (SAMPLE_RATE - FRAME_LENGTH) / FRAME_SHIFT + 1);
        assert_eq!(feats.len(), frames * NUM_MEL_BINS);
        assert!(feats.iter().all(|v| v.is_finite()));

        for m in 0..NUM_MEL_BINS {
            let mean: f32 = (0..frames).map(|t| feats[t * NUM_MEL_BINS + m]).sum::<f32>()
                / frames as f32;
            assert!(mean.abs() < 1e-4, "mel bin {m} mean after CMN was {mean}");
        }
    }

    #[test]
    fn short_clip_under_one_frame_is_zero_padded_safely() {
        let (frames, feats) = extract_kaldi_fbank(&[0.1_f32; 100]);
        assert_eq!(frames, 1);
        assert_eq!(feats.len(), NUM_MEL_BINS);
    }

    #[test]
    fn fbank_separates_low_and_high_frequency_tones_into_expected_mel_bins() {
        // 0.25 s of 440 Hz followed by 0.25 s of 3000 Hz so CMN preserves contrast across time.
        let half = SAMPLE_RATE / 4;
        let mut pcm = Vec::with_capacity(half * 2);
        for i in 0..half {
            pcm.push(0.5 * (2.0 * PI * 440.0 * i as f32 / SAMPLE_RATE as f32).sin());
        }
        for i in 0..half {
            pcm.push(0.5 * (2.0 * PI * 3000.0 * i as f32 / SAMPLE_RATE as f32).sin());
        }

        let (frames, feats) = extract_kaldi_fbank(&pcm);
        assert!(frames >= 40);

        // Find dominant mel bin in an interior low-tone frame (t=10) vs high-tone frame (t=frames-10).
        let peak_bin = |t: usize| -> usize {
            let row = &feats[t * NUM_MEL_BINS..(t + 1) * NUM_MEL_BINS];
            row.iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap()
                .0
        };
        let low_bin = peak_bin(10);
        let high_bin = peak_bin(frames - 10);

        // HTK mel scale over 20..8000 Hz (80 bins): 440 Hz maps near bin ~15, 3000 Hz near bin ~52.
        assert!(
            (12..=19).contains(&low_bin),
            "440 Hz peaked at unexpected mel bin {low_bin}"
        );
        assert!(
            (48..=56).contains(&high_bin),
            "3000 Hz peaked at unexpected mel bin {high_bin}"
        );
    }
}
