//! Extensible, parallel, idempotent background post-processing framework.
//!
//! Each registered [`PostProcessor`] runs in its own independent worker task, claiming pending
//! clips via the `clip_jobs` table (`PRIMARY KEY (clip_id, processor)`). Adding a new post-process
//! only requires implementing [`PostProcessor`] and registering it in [`ProcessorHub`].

use std::sync::{Arc, Mutex};
use std::time::Duration;

use murmur_core::clip::Clip;
use tokio::sync::Notify;

use crate::db::SqliteStore;
use crate::storage::{AudioStore, StoredAudio};

const MAX_JOB_ATTEMPTS: i64 = 3;
const POLL_INTERVAL: Duration = Duration::from_secs(30);

/// Input passed to each [`PostProcessor`].
pub struct ClipContext {
    pub clip: Clip,
    pub audio: StoredAudio,
}

/// Contract for any asynchronous, idempotent post-process over stored audio clips.
pub trait PostProcessor: Send + Sync + 'static {
    /// Unique stable processor identifier persisted in `clip_jobs.processor`.
    fn name(&self) -> &'static str;

    /// Executes the post-process for a single clip. Must be idempotent if called more than once
    /// for the same `ctx.clip.id`.
    fn process(&self, ctx: &ClipContext, store: &Mutex<SqliteStore>) -> Result<(), String>;
}

/// Coordinates independent parallel background workers for all registered [`PostProcessor`]s.
#[derive(Clone, Default)]
pub struct ProcessorHub {
    notifiers: Vec<Arc<Notify>>,
}

impl ProcessorHub {
    /// Spawns one independent background worker task per registered processor.
    pub fn spawn(
        processors: Vec<Arc<dyn PostProcessor>>,
        store: Arc<Mutex<SqliteStore>>,
        audio_store: Arc<dyn AudioStore>,
    ) -> Self {
        let mut notifiers = Vec::with_capacity(processors.len());
        for processor in processors {
            let notify = Arc::new(Notify::new());
            notifiers.push(notify.clone());
            let store_clone = store.clone();
            let audio_clone = audio_store.clone();
            tokio::spawn(async move {
                run_worker_loop(processor, store_clone, audio_clone, notify).await;
            });
        }
        Self { notifiers }
    }

    /// Wakes all processor workers immediately after a new clip is ingested.
    pub fn notify_all(&self) {
        for notify in &self.notifiers {
            notify.notify_one();
        }
    }
}

async fn run_worker_loop(
    processor: Arc<dyn PostProcessor>,
    store: Arc<Mutex<SqliteStore>>,
    audio_store: Arc<dyn AudioStore>,
    notify: Arc<Notify>,
) {
    let proc_name = processor.name();
    eprintln!("[processor:{proc_name}] worker started");

    loop {
        loop {
            let p = processor.clone();
            let s = store.clone();
            let a = audio_store.clone();
            let did_work = tokio::task::spawn_blocking(move || run_one_job(p.as_ref(), &s, a.as_ref()))
                .await
                .unwrap_or(false);
            if !did_work {
                break;
            }
        }

        tokio::select! {
            _ = notify.notified() => {}
            _ = tokio::time::sleep(POLL_INTERVAL) => {}
        }
    }
}

/// Claims and runs at most one pending job for `processor`. Returns `true` if a job was attempted.
pub fn run_one_job(
    processor: &dyn PostProcessor,
    store: &Mutex<SqliteStore>,
    audio_store: &dyn AudioStore,
) -> bool {
    let proc_name = processor.name();
    let claimed = {
        let Ok(mut guard) = store.lock() else {
            return false;
        };
        match guard.claim_next_job(proc_name, MAX_JOB_ATTEMPTS) {
            Ok(job) => job,
            Err(err) => {
                eprintln!("[processor:{proc_name}] failed to claim job: {err}");
                return false;
            }
        }
    };

    let Some(stored) = claimed else {
        return false;
    };

    let clip_id = stored.clip.id.clone();
    let audio = match audio_store.get(&clip_id, Some(&stored.storage_key)) {
        Ok(audio) => audio,
        Err(err) => {
            let msg = format!("failed to load clip audio: {err}");
            eprintln!("[processor:{proc_name}] clip_id={clip_id} error: {msg}");
            if let Ok(guard) = store.lock() {
                let _ = guard.mark_job_failed(&clip_id, proc_name, &msg);
            }
            return true;
        }
    };

    let ctx = ClipContext {
        clip: stored.clip,
        audio,
    };

    match processor.process(&ctx, store) {
        Ok(()) => {
            if let Ok(guard) = store.lock() {
                let _ = guard.mark_job_done(&clip_id, proc_name);
            }
            eprintln!("[processor:{proc_name}] clip_id={clip_id} done");
        }
        Err(err) => {
            eprintln!("[processor:{proc_name}] clip_id={clip_id} failed: {err}");
            if let Ok(guard) = store.lock() {
                let _ = guard.mark_job_failed(&clip_id, proc_name, &err);
            }
        }
    }

    true
}
