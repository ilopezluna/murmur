Feature: Conversation grouping from timestamped clips
  Clips captured close in time belong to the same conversation so a user can
  replay their day conversation by conversation.

  Scenario: Clips with a gap just under the limit stay in one conversation
    Given a conversation gap limit of 90 seconds
    And a clip at "2026-06-01T10:00:00Z" lasting 10 seconds by "Speaker A" saying "Hello"
    And a clip at "2026-06-01T10:01:39Z" lasting 5 seconds by "Speaker B" saying "Hi there"
    When clips are grouped into conversations
    Then there is 1 conversation
    And conversation 1 has 2 segments and 2 participants

  Scenario: Clips with a gap just over the limit split into two conversations
    Given a conversation gap limit of 90 seconds
    And a clip at "2026-06-01T10:00:00Z" lasting 10 seconds by "Speaker A" saying "Hello"
    And a clip at "2026-06-01T10:01:41Z" lasting 5 seconds by "Speaker B" saying "Later"
    When clips are grouped into conversations
    Then there are 2 conversations
    And conversation 1 has 1 segments and 1 participants
    And conversation 2 has 1 segments and 1 participants

  Scenario: Single clip forms one conversation
    Given a conversation gap limit of 90 seconds
    And a clip at "2026-06-01T12:00:00Z" lasting 4 seconds by "Speaker A" saying "Note to self"
    When clips are grouped into conversations
    Then there is 1 conversation
    And conversation 1 has 1 segments and 1 participants

  Scenario: Unordered clips are sorted chronologically before grouping
    Given a conversation gap limit of 90 seconds
    And a clip at "2026-06-01T10:01:00Z" lasting 5 seconds by "Speaker B" saying "Second"
    And a clip at "2026-06-01T10:00:00Z" lasting 5 seconds by "Speaker A" saying "First"
    When clips are grouped into conversations
    Then there is 1 conversation
    And conversation 1 starts with "First" and ends with "Second"

  Scenario: Clips crossing UTC midnight belong to the same local day in the requested timezone
    Given a conversation gap limit of 90 seconds
    And a clip at "2026-06-01T22:30:00Z" lasting 10 seconds by "Speaker A" saying "Late evening"
    And a clip at "2026-06-02T00:30:00Z" lasting 10 seconds by "Speaker A" saying "Still same day in UTC-2"
    When filtering clips for local date "2026-06-01" with timezone offset -120 minutes
    Then there are 2 conversations
