Feature: Audio clip validation and local day queries

  Scenario: Valid clip identifiers are accepted
    When I validate clip id "2026-12-26T10-30-00.123Z_abc-123"
    Then clip id validation succeeds

  Scenario: Path traversal and invalid clip identifiers are rejected
    When I validate clip id "../secret"
    Then clip id validation fails

  Scenario: Supported audio formats are detected from magic bytes
    When I detect audio format from magic bytes "OggS"
    Then the detected audio format is "audio/ogg"

  Scenario: Unknown audio payload without valid MIME is rejected
    When I detect audio format from magic bytes "garbage"
    Then audio format detection fails

  Scenario: Local calendar day bounds respect client timezone offset
    When I compute local day bounds for "2026-12-26" with timezone offset 60 minutes
    Then the UTC range starts at "2026-12-25T23:00:00Z" and ends at "2026-12-26T23:00:00Z"
