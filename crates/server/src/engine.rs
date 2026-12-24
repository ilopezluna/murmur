//! Stateless audio processing engine boundary and HTTP client implementation.
//!
//! Contract specification: `docs/engine-contract.md`.

use std::sync::Mutex;
use std::time::{Duration, Instant};

use murmur_core::speaker::Embedding;
use serde::{Deserialize, Serialize};

use crate::pipeline::{DEFAULT_ALLOWED_LANGUAGES, PipelineError};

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

/// Single diarized speech turn produced by the engine.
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
            "engine returned an empty embedding".to_string(),
        ));
    }
    if embedding.iter().any(|v| !v.is_finite()) {
        return Err(PipelineError::Embedding(
            "engine returned a non-finite value in embedding".to_string(),
        ));
    }
    Ok(())
}

pub fn validate_engine_output(output: &EngineOutput) -> Result<(), PipelineError> {
    if output.schema_version != ENGINE_SCHEMA_VERSION {
        return Err(PipelineError::Engine(format!(
            "unsupported engine schema_version {} (expected {ENGINE_SCHEMA_VERSION})",
            output.schema_version
        )));
    }
    for turn in &output.turns {
        validate_embedding(&turn.embedding)?;
    }
    Ok(())
}

/// Stateless audio processing boundary: raw audio bytes in -> structured data out.
pub trait Engine: Send + Sync {
    fn process(&self, input: EngineInput) -> Result<EngineOutput, PipelineError>;
}

/// HTTP client calling the stateless Python audio engine (`POST /process`).
#[derive(Debug, Clone)]
pub struct HttpEngine {
    client: reqwest::blocking::Client,
    endpoint: String,
}

impl HttpEngine {
    pub fn new(server_url: impl AsRef<str>) -> Result<Self, PipelineError> {
        let base = server_url.as_ref().trim().trim_end_matches('/');
        if base.is_empty() {
            return Err(PipelineError::Engine(
                "engine URL must not be empty".to_string(),
            ));
        }
        let endpoint = if base.ends_with("/process") {
            base.to_string()
        } else {
            format!("{base}/process")
        };
        let client = reqwest::blocking::Client::builder()
            .connect_timeout(Duration::from_secs(5))
            .timeout(Duration::from_secs(300))
            .build()
            .map_err(|e| PipelineError::Engine(e.to_string()))?;
        Ok(Self { client, endpoint })
    }
}

impl Engine for HttpEngine {
    fn process(&self, input: EngineInput) -> Result<EngineOutput, PipelineError> {
        let started = Instant::now();
        let content_type = input
            .content_type
            .as_deref()
            .unwrap_or("application/octet-stream");

        let mut req = self
            .client
            .post(&self.endpoint)
            .header(reqwest::header::CONTENT_TYPE, content_type)
            .body(input.audio_bytes);

        let mut query: Vec<(&str, String)> = Vec::new();
        if let Some(hint) = input.options.language_hint.as_deref().filter(|s| !s.is_empty()) {
            query.push(("language_hint", hint.to_string()));
        }
        if !input.options.allowed_languages.is_empty() {
            query.push((
                "allowed_languages",
                input.options.allowed_languages.join(","),
            ));
        }
        if !query.is_empty() {
            req = req.query(&query);
        }

        let response = req
            .send()
            .map_err(|e| PipelineError::Engine(format!("engine request failed: {e}")))?;

        let status = response.status();
        if !status.is_success() {
            let body = response.text().unwrap_or_default();
            return Err(PipelineError::Engine(format!(
                "engine returned {status}: {}",
                body.trim()
            )));
        }

        let output: EngineOutput = response
            .json()
            .map_err(|e| PipelineError::Engine(format!("invalid engine JSON: {e}")))?;
        validate_engine_output(&output)?;

        let total_chars: usize = output.turns.iter().map(|t| t.text.chars().count()).sum();
        let log_transcripts = matches!(
            std::env::var("MURMUR_LOG_TRANSCRIPTS").as_deref(),
            Ok("1") | Ok("true") | Ok("TRUE")
        );
        if log_transcripts {
            let preview: String = output
                .turns
                .first()
                .map(|t| t.text.chars().take(80).collect())
                .unwrap_or_else(|| "<empty/skipped>".to_string());
            eprintln!(
                "[engine] duration={:.2}s rms={:.4} peak={:.4} segments={} chars={} elapsed_ms={} preview={:?}",
                output.audio.duration_secs,
                output.audio.rms,
                output.audio.peak,
                output.turns.len(),
                total_chars,
                started.elapsed().as_millis(),
                preview
            );
        } else {
            eprintln!(
                "[engine] duration={:.2}s rms={:.4} peak={:.4} segments={} chars={} elapsed_ms={}",
                output.audio.duration_secs,
                output.audio.rms,
                output.audio.peak,
                output.turns.len(),
                total_chars,
                started.elapsed().as_millis(),
            );
        }

        Ok(output)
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
    use std::io::{Read, Write};
    use std::net::TcpListener;
    use std::path::PathBuf;

    use super::*;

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
    fn validate_engine_output_rejects_bad_schema_and_embeddings() {
        let mut out = EngineOutput {
            schema_version: 99,
            audio: AudioInfo {
                duration_secs: 1.0,
                rms: 0.1,
                peak: 0.3,
            },
            is_speech: true,
            turns: vec![],
        };
        assert!(matches!(
            validate_engine_output(&out),
            Err(PipelineError::Engine(_))
        ));

        out.schema_version = ENGINE_SCHEMA_VERSION;
        for bad in [vec![], vec![0.5, f32::NAN], vec![0.5, f32::INFINITY]] {
            out.turns = vec![Turn {
                start_secs: 0.0,
                end_secs: 1.0,
                speaker_local: "SPEAKER_00".into(),
                text: "hola".into(),
                language: None,
                language_probability: None,
                embedding: bad,
            }];
            assert!(matches!(
                validate_engine_output(&out),
                Err(PipelineError::Embedding(_))
            ));
        }
    }

    #[test]
    fn http_engine_rejects_empty_url() {
        assert!(matches!(
            HttpEngine::new("   "),
            Err(PipelineError::Engine(_))
        ));
    }

    #[test]
    fn http_engine_posts_audio_and_parses_v1_response() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();

        let expected = EngineOutput {
            schema_version: ENGINE_SCHEMA_VERSION,
            audio: AudioInfo {
                duration_secs: 2.0,
                rms: 0.2,
                peak: 0.5,
            },
            is_speech: true,
            turns: vec![Turn {
                start_secs: 0.0,
                end_secs: 2.0,
                speaker_local: "SPEAKER_00".into(),
                text: "bon dia".into(),
                language: None,
                language_probability: None,
                embedding: vec![0.6, 0.8],
            }],
        };
        let resp_body = serde_json::to_string(&expected).unwrap();

        let handle = std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let mut buf = [0_u8; 4096];
            let n = stream.read(&mut buf).unwrap();
            let req = String::from_utf8_lossy(&buf[..n]).into_owned();
            let response = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                resp_body.len(),
                resp_body
            );
            stream.write_all(response.as_bytes()).unwrap();
            req
        });

        let engine = HttpEngine::new(format!("http://{addr}")).unwrap();
        let actual = engine
            .process(EngineInput {
                audio_bytes: b"RIFF0000WAVE".to_vec(),
                content_type: Some("audio/wav".to_string()),
                options: EngineOptions {
                    language_hint: Some("ca".to_string()),
                    allowed_languages: vec!["ca".to_string(), "es".to_string()],
                },
            })
            .unwrap();

        let req = handle.join().unwrap();
        assert!(req.starts_with("POST /process?language_hint=ca&allowed_languages=ca%2Ces HTTP/1.1"));
        assert_eq!(actual, expected);
    }
}
