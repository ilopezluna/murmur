//! Local ONNX Runtime speaker embedding extractor (WeSpeaker CAM++ / ResNet34-LM).

use std::path::Path;
use std::sync::Mutex;

use murmur_core::speaker::Embedding;
use ort::environment::Environment;
use ort::session::Session;
use ort::value::Tensor;

use crate::fbank::{NUM_MEL_BINS, extract_kaldi_fbank};
use crate::pipeline::{PipelineError, SpeakerEmbedder};

/// Calibrated default cosine-similarity thresholds for WeSpeaker ONNX embeddings.
pub const ONNX_DEFAULT_MATCH_THRESHOLD: f32 = 0.55;
pub const ONNX_DEFAULT_SUGGESTION_THRESHOLD: f32 = 0.40;

/// Extracts L2-normalized speaker voice embeddings locally using a WeSpeaker ONNX model
/// (e.g., `wespeaker_en_voxceleb_CAM++.onnx`).
pub struct OnnxSpeakerEmbedder {
    _env: Environment,
    session: Mutex<Session>,
}

impl OnnxSpeakerEmbedder {
    pub fn from_file(model_path: &Path) -> Result<Self, PipelineError> {
        let env = ort::init()
            .build()
            .map_err(|e| PipelineError::Embedding(format!("failed to init ort environment: {e}")))?;
        let session = Session::builder(&env)
            .map_err(|e| PipelineError::Embedding(format!("failed to create ort builder: {e}")))?
            .with_intra_threads(4)
            .map_err(|e| PipelineError::Embedding(format!("failed to set ort threads: {e}")))?
            .commit_from_file(model_path)
            .map_err(|e| {
                PipelineError::Embedding(format!(
                    "failed to load speaker ONNX model {}: {e}",
                    model_path.display()
                ))
            })?;

        Ok(Self {
            _env: env,
            session: Mutex::new(session),
        })
    }
}

fn l2_normalize(mut vec: Vec<f32>) -> Result<Vec<f32>, PipelineError> {
    let norm = vec.iter().map(|&v| v * v).sum::<f32>().sqrt();
    if !norm.is_finite() || norm == 0.0 {
        return Err(PipelineError::Embedding(
            "ONNX model returned zero or non-finite speaker embedding".to_string(),
        ));
    }
    for v in &mut vec {
        *v /= norm;
    }
    Ok(vec)
}

impl SpeakerEmbedder for OnnxSpeakerEmbedder {
    fn extract_embedding(&self, pcm_16khz: &[f32]) -> Result<Embedding, PipelineError> {
        let (num_frames, features) = extract_kaldi_fbank(pcm_16khz);
        if num_frames == 0 {
            return Err(PipelineError::Embedding(
                "cannot extract speaker embedding from empty audio".to_string(),
            ));
        }

        let input_tensor = Tensor::from_array(([1usize, num_frames, NUM_MEL_BINS], features))
            .map_err(|e| PipelineError::Embedding(format!("failed to build fbank tensor: {e}")))?;

        let mut session = self
            .session
            .lock()
            .map_err(|_| PipelineError::Embedding("ONNX session lock poisoned".to_string()))?;

        let outputs = session
            .run(ort::inputs![input_tensor])
            .map_err(|e| PipelineError::Embedding(format!("ONNX speaker inference failed: {e}")))?;

        let (_shape, raw_slice) = outputs[0]
            .try_extract_tensor::<f32>()
            .map_err(|e| PipelineError::Embedding(format!("failed to extract embedding tensor: {e}")))?;

        l2_normalize(raw_slice.to_vec())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn l2_normalize_scales_to_unit_length_and_rejects_zero() {
        let unit = l2_normalize(vec![3.0, 4.0]).unwrap();
        assert!((unit[0] - 0.6).abs() < 1e-6);
        assert!((unit[1] - 0.8).abs() < 1e-6);

        assert!(l2_normalize(vec![0.0, 0.0]).is_err());
        assert!(l2_normalize(vec![f32::NAN, 1.0]).is_err());
    }

    #[test]
    #[ignore = "requires MURMUR_SPEAKER_MODEL and MURMUR_EVAL_CLIPS_DIR"]
    fn calibrate_onnx_embedder_on_real_clips() {
        use std::time::Instant;
        use murmur_core::speaker::cosine_similarity;
        use crate::pipeline::decode_wav_16khz_mono;

        let model = std::env::var("MURMUR_SPEAKER_MODEL").expect("set MURMUR_SPEAKER_MODEL");
        let dir = std::env::var("MURMUR_EVAL_CLIPS_DIR").expect("set MURMUR_EVAL_CLIPS_DIR");
        let embedder = OnnxSpeakerEmbedder::from_file(Path::new(&model)).unwrap();

        let mut wavs: Vec<_> = std::fs::read_dir(dir)
            .unwrap()
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("wav"))
            .collect();
        wavs.sort();
        wavs.reverse();
        wavs.truncate(10);

        let mut embs = Vec::new();
        for p in &wavs {
            let pcm = decode_wav_16khz_mono(p).unwrap();
            let t0 = Instant::now();
            let emb = embedder.extract_embedding(&pcm).unwrap();
            let ms = t0.elapsed().as_millis();
            println!(
                "clip={} dur={:.2}s dim={} elapsed={}ms",
                p.file_name().unwrap().to_string_lossy(),
                pcm.len() as f32 / 16_000.0,
                emb.len(),
                ms
            );
            embs.push((p.file_name().unwrap().to_string_lossy().into_owned(), emb));
        }

        println!("\nPairwise cosine similarities (top 10 recent clips):");
        for i in 0..embs.len() {
            let mut row = format!("[{i:02}] ");
            for j in 0..embs.len() {
                let sim = cosine_similarity(&embs[i].1, &embs[j].1);
                row.push_str(&format!("{sim:5.2} "));
            }
            println!("{row}");
        }
    }
}
