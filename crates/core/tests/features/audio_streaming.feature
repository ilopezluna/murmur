Feature: HTTP Range parsing for audio streaming

  Scenario: Closed byte range is parsed accurately
    When I parse HTTP Range "bytes=0-99" for a 1000 byte audio clip
    Then the byte range is 0 to 99 inclusive

  Scenario: Open-ended byte range extends to end of clip
    When I parse HTTP Range "bytes=500-" for a 1000 byte audio clip
    Then the byte range is 500 to 999 inclusive

  Scenario: Suffix byte range returns trailing bytes
    When I parse HTTP Range "bytes=-200" for a 1000 byte audio clip
    Then the byte range is 800 to 999 inclusive

  Scenario: Range end beyond clip size is clamped to last byte
    When I parse HTTP Range "bytes=900-5000" for a 1000 byte audio clip
    Then the byte range is 900 to 999 inclusive

  Scenario: Range starting past end of clip is unsatisfiable
    When I parse HTTP Range "bytes=1000-1200" for a 1000 byte audio clip
    Then range parsing fails
