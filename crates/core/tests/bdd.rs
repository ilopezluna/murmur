use chrono::{DateTime, NaiveDate, Utc};
use cucumber::{World, then, when};
use murmur_core::clip::{
    AudioFormat, ByteRange, local_day_bounds, parse_http_range, validate_clip_id,
};

#[derive(Debug, Default, World)]
pub struct MurmurWorld {
    clip_id_valid: Option<bool>,
    detected_format: Option<AudioFormat>,
    day_bounds: Option<(DateTime<Utc>, DateTime<Utc>)>,
    parsed_range: Option<Result<ByteRange, String>>,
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

#[tokio::main]
async fn main() {
    MurmurWorld::run("tests/features").await;
}
