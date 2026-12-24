//! CLI binary `murmur-reprocess`: re-runs the audio pipeline over stored clips into a copy DB.

use std::sync::Arc;

use murmur_server::config::{
    allowed_languages_from_env, build_audio_store_from_env, build_engine_from_env,
    data_dir_from_env, speaker_thresholds_from_env,
};
use murmur_server::engine::{Engine, EngineInput, EngineOutput};
use murmur_server::pipeline::PipelineError;
use murmur_server::reprocess::{USAGE, parse_cli_args, run_reprocess};

struct DryRunEngine;

impl Engine for DryRunEngine {
    fn process(&self, _input: EngineInput) -> Result<EngineOutput, PipelineError> {
        unreachable!("engine must not be called during --dry-run")
    }
}

fn main() {
    let cfg = match parse_cli_args(std::env::args()) {
        Ok(Some(cfg)) => cfg,
        Ok(None) => {
            eprintln!("{USAGE}");
            std::process::exit(0);
        }
        Err(err) => {
            eprintln!("error: {err}\n\n{USAGE}");
            std::process::exit(2);
        }
    };

    let data_dir = data_dir_from_env();
    let allowed_languages = allowed_languages_from_env();
    let (match_threshold, suggestion_threshold) = speaker_thresholds_from_env();

    // Build engine before creating the Tokio runtime so reqwest::blocking never panics on drop.
    let engine: Arc<dyn Engine> = if cfg.dry_run {
        Arc::new(DryRunEngine)
    } else {
        match build_engine_from_env(&allowed_languages) {
            Ok(engine) => engine,
            Err(msg) => {
                eprintln!("[reprocess] error: {msg}");
                std::process::exit(1);
            }
        }
    };

    let runtime = tokio::runtime::Runtime::new().expect("failed to create tokio runtime");
    let audio_store = match build_audio_store_from_env(&data_dir, runtime.handle().clone()) {
        Ok(store) => store,
        Err(msg) => {
            eprintln!("[reprocess] error: {msg}");
            std::process::exit(1);
        }
    };

    let mut stderr = std::io::stderr();
    if let Err(err) = run_reprocess(
        &cfg,
        engine.as_ref(),
        audio_store.as_ref(),
        &allowed_languages,
        match_threshold,
        suggestion_threshold,
        &mut stderr,
    ) {
        eprintln!("[reprocess] error: {err}");
        std::process::exit(1);
    }
}
