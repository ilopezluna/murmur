use chrono::{DateTime, NaiveDate, Utc};
use cucumber::{World, given, then, when};
use murmur_core::clip::{
    AudioFormat, ByteRange, local_day_bounds, parse_http_range, validate_clip_id,
};
use murmur_core::speaker::{
    DEFAULT_MATCH_THRESHOLD, DetectedVoice, Embedding, MatchOutcome, SpeakerRegistry,
    cluster_window_embeddings,
};

#[derive(Debug, Default, World)]
pub struct MurmurWorld {
    clip_id_valid: Option<bool>,
    detected_format: Option<AudioFormat>,
    day_bounds: Option<(DateTime<Utc>, DateTime<Utc>)>,
    parsed_range: Option<Result<ByteRange, String>>,
    registry: SpeakerRegistry,
    last_match: Option<MatchOutcome>,
    detected_voices: Vec<DetectedVoice>,
}

fn test_embedding(name: &str) -> Embedding {
    match name {
        "A" => vec![1.0, 0.0, 0.0],
        "A_similar" => vec![0.96, 0.28, 0.0],    // cos ~ 0.96 (>= 0.55)
        "A_borderline" => vec![0.45, 0.0, 0.89], // cos ~ 0.45 (0.40..0.55 suggestion)
        "B" => vec![0.0, 1.0, 0.0],              // cos = 0.0
        other => panic!("unknown test embedding `{other}`"),
    }
}

#[when(regex = r#"^I validate clip id "([^"]*)"$"#)]
fn step_validate_clip_id(world: &mut MurmurWorld, raw: String) {
    world.clip_id_valid = Some(validate_clip_id(&raw).is_ok());
}

#[then("clip id validation succeeds")]
fn step_clip_id_ok(world: &mut MurmurWorld) {
    assert_eq!(world.clip_id_valid, Some(true));
}

#[then("clip id validation fails")]
fn step_clip_id_err(world: &mut MurmurWorld) {
    assert_eq!(world.clip_id_valid, Some(false));
}

#[when(regex = r#"^I detect audio format from magic bytes "([^"]*)"$"#)]
fn step_detect_format(world: &mut MurmurWorld, magic: String) {
    world.detected_format = AudioFormat::detect(None, magic.as_bytes());
}

#[then(regex = r#"^the detected audio format is "([^"]+)"$"#)]
fn step_assert_format(world: &mut MurmurWorld, expected_mime: String) {
    let fmt = world.detected_format.expect("format should be detected");
    assert_eq!(fmt.content_type(), expected_mime);
}

#[then("audio format detection fails")]
fn step_assert_format_none(world: &mut MurmurWorld) {
    assert_eq!(world.detected_format, None);
}

#[when(
    regex = r#"^I compute local day bounds for "([^"]+)" with timezone offset (-?\d+) minutes$"#
)]
fn step_local_day_bounds(world: &mut MurmurWorld, date_str: String, tz_offset: i32) {
    let date = NaiveDate::parse_from_str(&date_str, "%Y-%m-%d").expect("valid date");
    world.day_bounds = local_day_bounds(date, tz_offset);
}

#[then(regex = r#"^the UTC range starts at "([^"]+)" and ends at "([^"]+)"$"#)]
fn step_assert_day_bounds(world: &mut MurmurWorld, expected_start: String, expected_end: String) {
    let (start, end) = world.day_bounds.expect("day bounds should exist");
    let exp_start = DateTime::parse_from_rfc3339(&expected_start)
        .unwrap()
        .with_timezone(&Utc);
    let exp_end = DateTime::parse_from_rfc3339(&expected_end)
        .unwrap()
        .with_timezone(&Utc);
    assert_eq!(start, exp_start);
    assert_eq!(end, exp_end);
}

#[when(regex = r#"^I parse HTTP Range "([^"]+)" for a (\d+) byte audio clip$"#)]
fn step_parse_range(world: &mut MurmurWorld, header: String, total_len: u64) {
    world.parsed_range = Some(parse_http_range(&header, total_len).map_err(|e| e.to_string()));
}

#[then(regex = r#"^the byte range is (\d+) to (\d+) inclusive$"#)]
fn step_assert_range(world: &mut MurmurWorld, start: u64, end: u64) {
    let range = world
        .parsed_range
        .as_ref()
        .expect("range parsed")
        .as_ref()
        .expect("range should succeed");
    assert_eq!(range.start, start);
    assert_eq!(range.end, end);
}

#[then("range parsing fails")]
fn step_assert_range_err(world: &mut MurmurWorld) {
    assert!(
        world
            .parsed_range
            .as_ref()
            .expect("range parsed")
            .is_err()
    );
}

#[given("an empty speaker registry")]
fn step_empty_registry(world: &mut MurmurWorld) {
    world.registry = SpeakerRegistry::default();
    world.last_match = None;
}

#[when(regex = r#"^a voice arrives with embedding "([^"]+)"$"#)]
fn step_voice_arrives(world: &mut MurmurWorld, name: String) {
    world.last_match = Some(
        world
            .registry
            .match_or_create(test_embedding(&name))
            .expect("valid test embedding"),
    );
}

#[when(regex = r#"^I label speaker "([^"]+)" as "([^"]+)"$"#)]
fn step_label_speaker(world: &mut MurmurWorld, cluster_id: String, name: String) {
    world
        .registry
        .label_or_merge(&cluster_id, &name)
        .expect("cluster should exist");
}

#[then(regex = r#"^the match decision assigns speaker "([^"]+)" with no suggestion$"#)]
fn step_assert_match_no_suggestion(world: &mut MurmurWorld, expected: String) {
    let outcome = world.last_match.as_ref().expect("match computed");
    assert_eq!(outcome.speaker_label, expected);
    assert_eq!(outcome.suggested_name, None);
}

#[then(regex = r#"^the match decision assigns speaker "([^"]+)" with suggestion "([^"]+)"$"#)]
fn step_assert_match_with_suggestion(
    world: &mut MurmurWorld,
    expected_label: String,
    expected_suggestion: String,
) {
    let outcome = world.last_match.as_ref().expect("match computed");
    assert_eq!(outcome.speaker_label, expected_label);
    assert_eq!(outcome.suggested_name.as_deref(), Some(expected_suggestion.as_str()));
}

#[then(regex = r#"^the registry contains (\d+) speaker named "([^"]+)" with (\d+) samples$"#)]
fn step_assert_merged_speaker(
    world: &mut MurmurWorld,
    count: usize,
    name: String,
    samples: usize,
) {
    let matching: Vec<_> = world
        .registry
        .clusters()
        .iter()
        .filter(|c| c.label() == name)
        .collect();
    assert_eq!(matching.len(), count);
    assert_eq!(matching[0].sample_count, samples);
}

#[when(regex = r#"^a clip has sliding windows with embeddings "([^"]+)"$"#)]
fn step_sliding_windows(world: &mut MurmurWorld, list: String) {
    let windows: Vec<(f32, f32, Embedding)> = list
        .split(',')
        .enumerate()
        .map(|(i, name)| {
            let start = i as f32 * 1.25;
            (start, start + 2.5, test_embedding(name.trim()))
        })
        .collect();
    world.detected_voices =
        cluster_window_embeddings(&windows, DEFAULT_MATCH_THRESHOLD).expect("valid windows");
}

#[then(regex = r#"^sliding-window clustering detects (\d+) distinct voices$"#)]
fn step_assert_detected_voices(world: &mut MurmurWorld, expected: usize) {
    assert_eq!(world.detected_voices.len(), expected);
}

#[tokio::main]
async fn main() {
    MurmurWorld::run("tests/features").await;
}
