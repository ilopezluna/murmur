# Speaker-Matching Threshold Calibration

Procedure and tracking notes for issue #35.

## Current Defaults

With the local ONNX speaker embedder (`MURMUR_SPEAKER_MODEL`, default model `wespeaker_en_voxceleb_CAM++.onnx`), `murmur-server` uses:

- `MURMUR_SPEAKER_MATCH_THRESHOLD = 0.55`
- `MURMUR_SPEAKER_SUGGESTION_THRESHOLD = 0.40`

These defaults are **unchanged** until measured on sufficient real labelled data (`>= 3` labelled speakers, `>= 20` segments each).

## Recalibration Procedure

1. Ensure per-turn diarization (#34) and per-segment embedding storage (`segments.embedding_json`) are active and collect labelled segments across at least 3 distinct speakers (`speaker A`, `speaker B`, `speaker C`, >= 20 segments each).
2. Run the evaluation script locally against your private SQLite database (never commit `data/` or real names):

```sh
python3 scripts/eval_speakers.py --db ./data/murmur.db
```

3. Inspect the printed report:
   - Anonymized segment counts per speaker (`speaker A`, `speaker B`, ...)
   - Same-speaker vs. different-speaker cosine similarity distributions and 0.1-wide histograms
   - Threshold minimizing `FA + FR`
   - Equal Error Rate (`EER`) and its operating threshold
   - Thresholds achieving `<= 1% FAR` (candidate for `MURMUR_SPEAKER_MATCH_THRESHOLD`) and `<= 5% FAR` (candidate for `MURMUR_SPEAKER_SUGGESTION_THRESHOLD`)
4. Test candidate thresholds via env vars before changing code defaults:

```sh
MURMUR_SPEAKER_MATCH_THRESHOLD=<value> \
MURMUR_SPEAKER_SUGGESTION_THRESHOLD=<value> \
  cargo run -p murmur-server
```

5. If the data justifies updating the defaults (`>= 3` labelled speakers, `>= 20` segments each), update `ONNX_DEFAULT_MATCH_THRESHOLD` / `ONNX_DEFAULT_SUGGESTION_THRESHOLD` in `crates/server/src/embedder.rs` and verify `crates/core/tests/features/speaker_identification.feature` passes.

## Model Notes (Not Integrated)

- **Current**: `wespeaker_en_voxceleb_CAM++.onnx` — lightweight ONNX model trained on English VoxCeleb. Fast on CPU on an Apple Silicon laptop, but domain/language mismatch (Catalan/Spanish conversational audio, short turns) can compress the margin between same-speaker and different-speaker similarities.
- **Alternatives to evaluate later if EER remains high**:
  - **WeSpeaker multilingual / VoxBlink2-trained CAM++**: same architecture and feature frontend (80-bin fbank), broader language and speaker diversity.
  - **WeSpeaker ERes2Net / ERes2NetV2**: stronger short-utterance accuracy at slightly higher CPU cost per turn.
