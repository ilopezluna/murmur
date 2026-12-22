Feature: Speaker clustering and identification
  As a user reviewing my daily transcripts
  I want unknown voices to be grouped consistently and recognized once I label them

  Scenario: Grouping unknown voices into consistent clusters
    Given an empty speaker registry
    When a speech segment arrives from voice "A" saying "Bon dia"
    And a speech segment arrives from voice "A_similar" saying "Com va?"
    And a speech segment arrives from voice "B" saying "Everything good"
    Then segment 1 is attributed to "Unknown #1"
    And segment 2 is attributed to "Unknown #1"
    And segment 3 is attributed to "Unknown #2"

  Scenario: Labeling an unknown cluster retroactively updates past and future segments
    Given an empty speaker registry
    When a speech segment arrives from voice "A" saying "Ens veiem a les cinc"
    And a speech segment arrives from voice "A_similar" saying "Porta el portàtil"
    And I label "Unknown #1" as "Daniela"
    And a speech segment arrives from voice "A_similar" saying "Ja soc aquí"
    Then segment 1 is attributed to "Daniela"
    And segment 2 is attributed to "Daniela"
    And segment 3 is attributed to "Daniela"

  Scenario: Medium-similarity voice produces a suggestion for confirmation
    Given an empty speaker registry
    When a speech segment arrives from voice "A" saying "Hola"
    And I label "Unknown #1" as "Daniela"
    And a speech segment arrives from voice "A_borderline" saying "Fins demà"
    Then segment 2 is attributed to "Unknown #2" with suggestion "Daniela"
