Feature: Speaker clustering, auto-labeling, suggestions, and sliding-window separation

  Scenario: Unknown voice creates a cluster and matches similar future audio
    Given an empty speaker registry
    When a voice arrives with embedding "A"
    Then the match decision assigns speaker "Unknown #1" with no suggestion
    When a voice arrives with embedding "A_similar"
    Then the match decision assigns speaker "Unknown #1" with no suggestion

  Scenario: Labeling an unknown speaker auto-labels future clips and suggests borderline ones
    Given an empty speaker registry
    When a voice arrives with embedding "A"
    And I label speaker "Unknown #1" as "Alice"
    When a voice arrives with embedding "A_similar"
    Then the match decision assigns speaker "Alice" with no suggestion
    When a voice arrives with embedding "A_borderline"
    Then the match decision assigns speaker "Unknown #2" with suggestion "Alice"

  Scenario: Distinct voice creates a separate unknown speaker
    Given an empty speaker registry
    When a voice arrives with embedding "A"
    And a voice arrives with embedding "B"
    Then the match decision assigns speaker "Unknown #2" with no suggestion

  Scenario: Labeling an unknown speaker with an existing name merges both clusters
    Given an empty speaker registry
    When a voice arrives with embedding "A"
    And I label speaker "Unknown #1" as "Alice"
    And a voice arrives with embedding "B"
    And I label speaker "Unknown #2" as "Alice"
    Then the registry contains 1 speaker named "Alice" with 2 samples

  Scenario: Sliding-window embeddings from two different voices in one clip separate into two participants
    When a clip has sliding windows with embeddings "A,A_similar,B,B"
    Then sliding-window clustering detects 2 distinct voices

  Scenario: Labeled speaker takes priority over an unknown cluster when both meet the threshold
    Given an empty speaker registry
    When a voice arrives with embedding "A"
    And I label speaker "Unknown #1" as "Alice"
    And a voice arrives with embedding "A_borderline"
    And a voice arrives with embedding "A_similar"
    Then the match decision assigns speaker "Alice" with no suggestion
