use chrono::{DateTime, Duration, NaiveDate, Utc};
use cucumber::{World, given, then, when};
use murmur_core::conversation::{
    Conversation, ConversationSegment, DEFAULT_CONVERSATION_GAP_SECS,
    group_into_conversations_with_gap, local_day_bounds,
};
use murmur_core::language::{
    LanguageDecision, LanguagePolicy, LanguageSource, PreviousLanguage, decide_language,
};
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
    conversation_gap_secs: i64,
    conv_segments: Vec<ConversationSegment>,
    conversations: Vec<Conversation>,
    lang_policy: LanguagePolicy,
    prev_lang: Option<PreviousLanguage>,
    lang_decision: Option<LanguageDecision>,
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
            conversation_gap_secs: DEFAULT_CONVERSATION_GAP_SECS,
            conv_segments: Vec::new(),
            conversations: Vec::new(),
            lang_policy: LanguagePolicy::default(),
            prev_lang: None,
            lang_decision: None,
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

#[given(regex = r"^a conversation gap limit of (\d+) seconds$")]
fn set_conversation_gap(world: &mut MurmurWorld, secs: i64) {
    world.conversation_gap_secs = secs;
    world.conv_segments.clear();
    world.conversations.clear();
}

#[given(
    regex = r#"^a clip at "([^"]+)" lasting (\d+) seconds by "([^"]+)" saying "([^"]+)"$"#
)]
fn add_conversation_clip(
    world: &mut MurmurWorld,
    ts: String,
    secs: i64,
    speaker: String,
    text: String,
) {
    let captured_at = DateTime::parse_from_rfc3339(&ts)
        .expect("valid RFC3339 timestamp")
        .with_timezone(&Utc);
    let id = world.conv_segments.len() + 1;
    world.conv_segments.push(ConversationSegment {
        id,
        cluster_id: speaker.clone(),
        speaker_label: speaker,
        suggested_name: None,
        text,
        captured_at,
        duration_ms: secs * 1000,
        clip_id: Some(format!("clip-{id}")),
    });
}

#[when("clips are grouped into conversations")]
fn run_conversation_grouping(world: &mut MurmurWorld) {
    world.conversations =
        group_into_conversations_with_gap(&world.conv_segments, world.conversation_gap_secs);
}

#[when(
    regex = r#"^filtering clips for local date "([^"]+)" with timezone offset (-?\d+) minutes$"#
)]
fn filter_and_group_for_local_date(world: &mut MurmurWorld, date_str: String, tz_offset: i32) {
    let date = NaiveDate::parse_from_str(&date_str, "%Y-%m-%d").expect("valid date");
    let (start, end) = local_day_bounds(date, tz_offset).expect("valid day bounds");
    let filtered: Vec<ConversationSegment> = world
        .conv_segments
        .iter()
        .filter(|s| s.captured_at >= start && s.captured_at < end)
        .cloned()
        .collect();
    world.conversations = group_into_conversations_with_gap(&filtered, world.conversation_gap_secs);
}

#[then(regex = r"^there (?:is|are) (\d+) conversations?$")]
fn check_conversation_count(world: &mut MurmurWorld, expected: usize) {
    assert_eq!(world.conversations.len(), expected);
}

#[then(regex = r"^conversation (\d+) has (\d+) segments and (\d+) participants$")]
fn check_conversation_counts(
    world: &mut MurmurWorld,
    conv_idx: usize,
    seg_count: usize,
    part_count: usize,
) {
    let conv = &world.conversations[conv_idx - 1];
    assert_eq!(conv.segments.len(), seg_count);
    assert_eq!(conv.participants.len(), part_count);
}

#[then(regex = r#"^conversation (\d+) starts with "([^"]+)" and ends with "([^"]+)"$"#)]
fn check_conversation_order(
    world: &mut MurmurWorld,
    conv_idx: usize,
    first_text: String,
    last_text: String,
) {
    let conv = &world.conversations[conv_idx - 1];
    assert_eq!(conv.segments.first().unwrap().text, first_text);
    assert_eq!(conv.segments.last().unwrap().text, last_text);
}

#[given(
    regex = r#"^allowed languages "([^"]+)" with min duration ([0-9.]+) s and min prob ([0-9.]+)$"#
)]
fn set_language_policy(world: &mut MurmurWorld, langs: String, min_secs: f32, min_prob: f32) {
    world.lang_policy = LanguagePolicy {
        allowed: langs
            .split(',')
            .map(|s| s.trim().to_ascii_lowercase())
            .filter(|s| !s.is_empty())
            .collect(),
        min_secs,
        min_prob,
        ..LanguagePolicy::default()
    };
    world.prev_lang = None;
    world.lang_decision = None;
}

#[given(regex = r#"^the previous clip was in "([^"]+)" (\d+) seconds ago$"#)]
fn set_previous_clip_language(world: &mut MurmurWorld, lang: String, secs_ago: i64) {
    world.prev_lang = Some(PreviousLanguage {
        language: lang,
        at: world.now - Duration::seconds(secs_ago),
    });
}

#[when(
    regex = r#"^a clip of ([0-9.]+) seconds is detected as "([^"]+)" with probability ([0-9.]+)$"#
)]
fn evaluate_language_decision(
    world: &mut MurmurWorld,
    duration_secs: f32,
    detected: String,
    prob: f32,
) {
    world.lang_decision = Some(decide_language(
        &world.lang_policy,
        duration_secs,
        Some(&detected),
        Some(prob),
        world.prev_lang.as_ref(),
        world.now,
    ));
}

#[then(regex = r#"^the chosen language is "([^"]+)" from "([^"]+)"$"#)]
fn assert_language_decision(world: &mut MurmurWorld, expected_lang: String, expected_src: String) {
    let dec = world.lang_decision.as_ref().expect("decision computed");
    assert_eq!(dec.language, expected_lang);
    let src = match expected_src.as_str() {
        "detected" => LanguageSource::Detected,
        "inherited" => LanguageSource::Inherited,
        "primary" => LanguageSource::Primary,
        other => panic!("unknown language source `{other}`"),
    };
    assert_eq!(dec.source, src);
}

#[tokio::main]
async fn main() {
    MurmurWorld::run("tests/features").await;
}
