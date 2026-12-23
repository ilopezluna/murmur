//! Deterministic conversation grouping and local-day boundary logic.

use chrono::{DateTime, Duration, FixedOffset, NaiveDate, TimeZone, Utc};
use serde::{Deserialize, Serialize};

/// Default maximum silence gap (seconds) between consecutive clips in the same conversation.
pub const DEFAULT_CONVERSATION_GAP_SECS: i64 = 90;

/// Single timestamped transcript segment eligible for conversation grouping.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConversationSegment {
    pub id: usize,
    pub cluster_id: String,
    pub speaker_label: String,
    pub suggested_name: Option<String>,
    pub text: String,
    pub captured_at: DateTime<Utc>,
    pub duration_ms: i64,
    pub clip_id: Option<String>,
}

impl ConversationSegment {
    pub fn end_at(&self) -> DateTime<Utc> {
        let clamped_ms = self.duration_ms.clamp(0, 86_400_000);
        self.captured_at
            .checked_add_signed(Duration::milliseconds(clamped_ms))
            .unwrap_or(self.captured_at)
    }
}

/// Distinct speaker participating in a conversation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConversationParticipant {
    pub cluster_id: String,
    pub speaker_label: String,
}

/// A chronologically ordered group of nearby segments forming one conversation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Conversation {
    pub started_at: DateTime<Utc>,
    pub ended_at: DateTime<Utc>,
    pub participants: Vec<ConversationParticipant>,
    pub segments: Vec<ConversationSegment>,
}

/// Computes the half-open UTC interval `[start, end)` for a local calendar day at `tz_offset_minutes`.
///
/// `tz_offset_minutes` is minutes east of UTC (e.g. `+120` for UTC+2, `-120` for UTC-2).
pub fn local_day_bounds(
    date: NaiveDate,
    tz_offset_minutes: i32,
) -> Option<(DateTime<Utc>, DateTime<Utc>)> {
    if !(-840..=840).contains(&tz_offset_minutes) {
        return None;
    }
    let offset = FixedOffset::east_opt(tz_offset_minutes * 60)?;
    let start_naive = date.and_hms_opt(0, 0, 0)?;
    let start_local = offset.from_local_datetime(&start_naive).single()?;
    let start_utc = start_local.with_timezone(&Utc);
    let end_utc = start_utc + Duration::days(1);
    Some((start_utc, end_utc))
}

/// Groups segments into conversations using `DEFAULT_CONVERSATION_GAP_SECS` (90 s).
pub fn group_into_conversations(segments: &[ConversationSegment]) -> Vec<Conversation> {
    group_into_conversations_with_gap(segments, DEFAULT_CONVERSATION_GAP_SECS)
}

/// Groups segments into conversations where consecutive clips separated by `<= max_gap_secs`
/// (between the end of the previous clip and the start of the next) stay in the same conversation.
pub fn group_into_conversations_with_gap(
    segments: &[ConversationSegment],
    max_gap_secs: i64,
) -> Vec<Conversation> {
    if segments.is_empty() {
        return Vec::new();
    }

    let mut ordered = segments.to_vec();
    ordered.sort_by_key(|s| (s.captured_at, s.id));

    let max_gap = Duration::seconds(max_gap_secs.max(0));
    let mut conversations: Vec<Conversation> = Vec::new();

    for seg in ordered {
        let seg_end = seg.end_at();
        let joins_previous = conversations
            .last()
            .is_some_and(|conv| seg.captured_at - conv.ended_at <= max_gap);

        if joins_previous {
            let conv = conversations.last_mut().expect("checked above");
            if seg_end > conv.ended_at {
                conv.ended_at = seg_end;
            }
            if !conv
                .participants
                .iter()
                .any(|p| p.cluster_id == seg.cluster_id)
            {
                conv.participants.push(ConversationParticipant {
                    cluster_id: seg.cluster_id.clone(),
                    speaker_label: seg.speaker_label.clone(),
                });
            }
            conv.segments.push(seg);
        } else {
            let participant = ConversationParticipant {
                cluster_id: seg.cluster_id.clone(),
                speaker_label: seg.speaker_label.clone(),
            };
            conversations.push(Conversation {
                started_at: seg.captured_at,
                ended_at: seg_end,
                participants: vec![participant],
                segments: vec![seg],
            });
        }
    }

    conversations
}
