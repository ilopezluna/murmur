use chrono::{DateTime, Duration, Utc};
use cucumber::{World, given, then, when};
use murmur_core::retention::{ClipRecord, RetentionEvaluation, RetentionPolicy};
use murmur_core::speaker::{Embedding, SpeakerRegistry};

#[derive(Debug, World)]
pub struct MurmurWorld {
    registry: SpeakerRegistry,
    retention_policy: RetentionPolicy,
    clips: Vec<ClipRecord>,
    now: DateTime<Utc>,
    retention_eval: Option<RetentionEvaluation>,
    delete_immediately: bool,
}

impl Default for MurmurWorld {
    fn default() -> Self {
        Self {
            registry: SpeakerRegistry::default(),
            retention_policy: RetentionPolicy::default(),
            clips: Vec::new(),
            now: Utc::now(),
            retention_eval: None,
            delete_immediately: false,
        }
    }
}

/// Deterministic test vectors representing distinct and similar voices.
fn voice_embedding(name: &str) -> Embedding {
    match name {
        "A" => vec![1.0, 0.0, 0.0],
        "A_similar" => vec![0.96, 0.28, 0.0],    // cos ~ 0.96 (>= 0.80 match)
        "A_borderline" => vec![0.72, 0.69, 0.0], // cos ~ 0.72 (0.65..0.80 suggestion)
        "B" => vec![0.0, 1.0, 0.0],            // cos = 0.0 (different speaker)
        other => panic!("unknown test voice `{other}`"),
    }
}

#[given("an empty speaker registry")]
fn empty_registry(world: &mut MurmurWorld) {
    world.registry = SpeakerRegistry::default();
}

#[when(regex = r#"^a speech segment arrives from voice "([^"]+)" saying "([^"]+)"$"#)]
fn segment_arrives(world: &mut MurmurWorld, voice: String, text: String) {
    world
        .registry
        .ingest_segment(text, voice_embedding(&voice))
        .expect("valid test embedding");
}

#[when(regex = r#"^I label "([^"]+)" as "([^"]+)"$"#)]
fn label_cluster(world: &mut MurmurWorld, cluster_id: String, name: String) {
    world
        .registry
        .label_cluster(&cluster_id, name)
        .expect("cluster should exist");
}

#[then(regex = r#"^segment (\d+) is attributed to "([^"]+)"$"#)]
fn segment_attributed(world: &mut MurmurWorld, segment_id: usize, expected: String) {
    let (label, suggestion) = world
        .registry
        .segment_attribution(segment_id)
        .expect("segment should exist");
    assert_eq!(label, expected);
    assert_eq!(suggestion, None);
}

#[then(regex = r#"^segment (\d+) is attributed to "([^"]+)" with suggestion "([^"]+)"$"#)]
fn segment_attributed_with_suggestion(
    world: &mut MurmurWorld,
    segment_id: usize,
    expected_label: String,
    expected_suggestion: String,
) {
    let (label, suggestion) = world
        .registry
        .segment_attribution(segment_id)
        .expect("segment should exist");
    assert_eq!(label, expected_label);
    assert_eq!(suggestion, Some(expected_suggestion.as_str()));
}

#[given(regex = r"^audio retention is enabled with a (\d+) day limit$")]
fn retention_enabled(world: &mut MurmurWorld, days: i64) {
    world.retention_policy = RetentionPolicy {
        enabled: true,
        max_age_days: days,
    };
    world.clips.clear();
}

#[given("audio retention is disabled")]
fn retention_disabled(world: &mut MurmurWorld) {
    world.retention_policy.enabled = false;
}

#[given(regex = r"^a clip was recorded (\d+) days ago$")]
fn clip_recorded_days_ago(world: &mut MurmurWorld, days: i64) {
    let id = format!("clip-{}", world.clips.len() + 1);
    world.clips.push(ClipRecord {
        id,
        recorded_at: world.now - Duration::days(days),
    });
}

#[when("the retention policy is evaluated")]
fn evaluate_retention(world: &mut MurmurWorld) {
    world.retention_eval = Some(world.retention_policy.evaluate(&world.clips, world.now));
}

#[when("a clip is transcribed")]
fn clip_transcribed(world: &mut MurmurWorld) {
    world.delete_immediately = world.retention_policy.should_delete_immediately();
}

#[then(regex = r"^(\d+) clip is expired$")]
fn expired_count(world: &mut MurmurWorld, expected: usize) {
    let eval = world.retention_eval.as_ref().expect("evaluated");
    assert_eq!(eval.expired_ids.len(), expected);
}

#[then(regex = r"^(\d+) clip is retained$")]
fn retained_count(world: &mut MurmurWorld, expected: usize) {
    let eval = world.retention_eval.as_ref().expect("evaluated");
    assert_eq!(eval.retained_ids.len(), expected);
}

#[then("its audio file should be deleted immediately")]
fn deleted_immediately(world: &mut MurmurWorld) {
    assert!(world.delete_immediately);
}

#[tokio::main]
async fn main() {
    MurmurWorld::run("tests/features").await;
}
