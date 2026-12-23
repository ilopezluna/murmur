Feature: Language identification strategy
  Short clips and low-confidence detections fall back to recent conversation
  language or the primary language so Whisper does not drift on brief utterances.

  Scenario: Short clip inherits language of previous clip
    Given allowed languages "ca,es,en" with min duration 3.0 s and min prob 0.6
    And the previous clip was in "es" 45 seconds ago
    When a clip of 1.8 seconds is detected as "en" with probability 0.95
    Then the chosen language is "es" from "inherited"

  Scenario: Long clip with high confidence uses its own detection
    Given allowed languages "ca,es,en" with min duration 3.0 s and min prob 0.6
    And the previous clip was in "es" 30 seconds ago
    When a clip of 4.5 seconds is detected as "en" with probability 0.88
    Then the chosen language is "en" from "detected"

  Scenario: No previous clip falls back to primary language
    Given allowed languages "ca,es,en" with min duration 3.0 s and min prob 0.6
    When a clip of 1.5 seconds is detected as "es" with probability 0.90
    Then the chosen language is "ca" from "primary"

  Scenario: Low confidence clip falls back to primary when previous clip is expired
    Given allowed languages "ca,es,en" with min duration 3.0 s and min prob 0.6
    And the previous clip was in "es" 180 seconds ago
    When a clip of 5.0 seconds is detected as "en" with probability 0.45
    Then the chosen language is "ca" from "primary"
