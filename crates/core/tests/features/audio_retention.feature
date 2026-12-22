Feature: Audio retention and user-controlled storage
  As a privacy-conscious user
  I want audio retention to expire after 30 days and be disableable at any time

  Scenario: Clips older than 30 days are marked for expiration
    Given audio retention is enabled with a 30 day limit
    And a clip was recorded 31 days ago
    And a clip was recorded 5 days ago
    When the retention policy is evaluated
    Then 1 clip is expired
    And 1 clip is retained

  Scenario: Disabling audio storage discards clips immediately after transcription
    Given audio retention is disabled
    When a clip is transcribed
    Then its audio file should be deleted immediately
