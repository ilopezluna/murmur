# ASR benchmark — Catalan golden set (2026-12-23)

Comparison table for issue #31. This document reports numbers only: nothing in the server changed.

> **Preliminary baseline, not a model decision.** 20 clips, and the references were written by
> correcting the output of the current model (`large-v3-turbo`), which biases the comparison in its
> favour (see Caveats). Re-run on a larger, independently transcribed golden set before drawing
> conclusions.

## Setup

- **Hardware:** Apple M1 Pro, 16 GB RAM, macOS 26.4.1 (arm64). CPU-only for faster-whisper.
- **whisper.cpp 1.9.6** (`whisper-cli`, Homebrew build; Metal + BLAS backends active, i.e. the GPU is
  used — this is also how the live server runs), flags `-bs 5 -nt --suppress-nst`, `-l {ca,es,auto}`.
- **faster-whisper 1.2.1** (CTranslate2 4.9.4, PyAV 18.1.1, Python 3.12.16),
  `WhisperModel(model, device="cpu", compute_type="int8")`, `transcribe(wav, language=…, beam_size=5,
  vad_filter=False)`.
- **WER:** the existing `word_error_rate()` in `scripts/eval_clips.py`, unchanged (case- and
  punctuation-insensitive word-level Levenshtein).
- **Golden set:** `data/golden_set.jsonl`, **20 clips**, 118.3 s of audio total (mean 5.9 s, one clip
  27.8 s), labels: 9 `good` / 11 `bad`, **no `noise` clips**. Recorded on a phone in a noisy environment,
  so speech is overlapping and mixed Catalan/Spanish.
- **Per-language label split:** every row carries `expected_lang: "ca"` even though about half of the
  clips are Spanish. `review_ui.py` already stores that field (language selector in the review UI);
  it is simply not being set per clip, so the per-label breakdown is a single bucket and adds nothing
  until the golden set is relabelled. The `eval_clips.py` summary prints the split anyway.

## Commands

```bash
# whisper.cpp candidates
python3 scripts/eval_clips.py --golden data/golden_set.jsonl --backend whisper-cli \
  --model ./models/ggml-large-v3-turbo.bin --langs auto,ca,es --out turbo.jsonl

# faster-whisper candidates (venv with scripts/requirements-eval.txt)
python3 scripts/eval_clips.py --golden data/golden_set.jsonl --backend faster-whisper \
  --model projecte-aina/faster-whisper-large-v3-ca-3catparla --langs auto,ca,es --out aina.jsonl

# Controls: same backend (faster-whisper) with large-v3-turbo, and with a Catalan initial prompt
python3 scripts/eval_clips.py --golden data/golden_set.jsonl --backend faster-whisper \
  --model Systran/faster-whisper-large-v3-turbo --langs auto,ca,es --out fw-turbo.jsonl

python3 scripts/eval_clips.py --golden data/golden_set.jsonl --backend faster-whisper \
  --model Systran/faster-whisper-large-v3-turbo --langs auto,ca,es \
  --prompt "Bon dia, avui parlem en català." --out fw-turbo-prompt.jsonl
```

`--backend faster-whisper --model` takes a Hugging Face id or a local CTranslate2 directory;
`--backend whisper-cli --model` keeps taking a GGML file path. Existing whisper-cli behaviour is
unchanged (same flags, same output format).

The fifth, optional candidate (a commercial API with Catalan support, e.g. ElevenLabs Scribe) was
**not** run: no API key is available in the environment.

## Results

WER is over the 20 labelled clips (11 `bad` + 9 `good`); `auto` means language detection.
`RTF` = processing seconds / audio seconds, computed from the same runs as `s/clip`.

| model | lang | mean WER | median WER | s/clip | RTF | empty outputs |
|---|---|---:|---:|---:|---:|---:|
| `ggml-large-v3-turbo` (whisper.cpp, current) | auto | **35.9 %** | 22.9 % | 2.26 | 0.38 | 0 |
| `ggml-large-v3-turbo` (whisper.cpp, current) | ca | **36.3 %** | 29.2 % | 1.53 | 0.26 | 0 |
| `ggml-large-v3-turbo` (whisper.cpp, current) | es | 56.0 % | 70.8 % | 1.48 | 0.25 | 0 |
| `ggml-large-v3` (whisper.cpp) | auto | 60.8 % | 47.9 % | 3.52 | 0.59 | 0 |
| `ggml-large-v3` (whisper.cpp) | ca | 49.6 % | 53.6 % | 2.61 | 0.44 | 0 |
| `ggml-large-v3` (whisper.cpp) | es | 61.8 % | 69.0 % | 2.58 | 0.44 | 0 |
| `projecte-aina/faster-whisper-large-v3-ca-3catparla` | auto | 52.7 % | 40.2 % | 7.31 | 1.24 | 0 |
| `projecte-aina/faster-whisper-large-v3-ca-3catparla` | ca | 59.5 % | 50.0 % | 4.60 | 0.78 | 0 |
| `projecte-aina/faster-whisper-large-v3-ca-3catparla` | es | 54.3 % | 50.0 % | 4.09 | 0.69 | 0 |
| `BSC-LT/faster-whisper-bsc-large-v3-cat` | auto | 142.4 % | 75.0 % | 10.84 | 1.83 | 0 |
| `BSC-LT/faster-whisper-bsc-large-v3-cat` | ca | 57.4 % | 62.5 % | 7.74 | 1.31 | 0 |
| `BSC-LT/faster-whisper-bsc-large-v3-cat` | es | 63.2 % | 69.0 % | 5.37 | 0.91 | 0 |

WER above 100 % means the model emitted more words than the reference has (a 5-word reference answered
with a longer, unrelated sentence), which is what the raw ratio does; it is the same function the script
already used, so the numbers stay comparable with earlier runs.

## Reading the timings

- `whisper-cli` starts a process per clip, so every measurement includes model load: intercept of a
  linear fit on a 0.2 s silent clip is **1.44 s** for turbo and **2.02 s** for large-v3. Fitting
  elapsed vs. clip duration, the decode itself is ≈0.02× real time for turbo and ≈0.10× for large-v3
  (Metal build, model in page cache) — the 27.8 s clip takes 2.12 s wall, 0.71 s CPU.
- The live server uses `whisper-server` with the model loaded once, so its per-clip cost is the
  decode-only part, not `s/clip` × 20.
- `faster-whisper` loads the model once, but pads every clip to a 30 s encoder window: per-clip cost
  is essentially **constant** regardless of clip length (≈3.5 s for the Aina model, ≈8 s for the BSC
  one). A 1 s memo costs the same as a 27 s memo.
- The speed columns are therefore **Metal/GPU vs. CPU int8**, not model-for-model: the issue asked
  for `device="cpu", compute_type="int8"`, which is the safe Apple Silicon default. CTranslate2 also
  ships an experimental MPS backend that could change this ordering; untested here.

## Observations

1. The current baseline wins on this set: `ggml-large-v3-turbo` scores 36.3 % (ca) / 35.9 % (auto), and
   it is also the fastest.
2. The bigger non-turbo `ggml-large-v3` is *worse* here (49.6 % ca, 60.8 % auto) and its detection is
   the worst offender in `auto`: 4 of 20 clips came back in Hebrew/Turkish/Hindi/Cyrillic.
3. Both Catalan fine-tunes lose to the baseline on this set (57.4 % and 59.5 % at `ca`). They also emit
   **no punctuation and no capitalisation** (documented behaviour, "plain text without punctuation"),
   which is a visible regression for the app. Forcing `es` still transcribes Spanish acceptably
   (a short Spanish sentence comes out with a few word errors), so the loss is
   not a language gate: on this noisy conversational audio the Catalan fine-tunes are simply worse than the
   multilingual baseline.
4. Language auto-detection is unreliable on 1–3 s clips in every model — `turbo` guessed
   es 9 / ca 6 / en 1 / el 1 / ru 1 / id 1 / fr 1; the BSC model, being Catalan-only, guessed ca 19 /
   en 1. Forcing `ca` barely moves turbo's WER (36.3 % vs 35.9 % auto) and removes the foreign-script
   garbage; forcing `ca` hurts Spanish clips badly (56.0 % at forced `es` is the mirror image), so a
   Catalan-first default with `es` as the fallback is the sane configuration.
5. No model produced an empty output on any clip; the "empty outputs" column is 0 everywhere.

## Recommendation

1. **Keep `ggml-large-v3-turbo` on whisper.cpp for now.** Nothing here is strong enough to justify a
   switch, and it needs no new runtime.
2. **Do not rule out the Catalan fine-tunes.** They were trained on clean broadcast speech and this set
   is noisy and overlapping; the comparison is also biased towards turbo (see Caveats).
3. **Build a larger golden set first** (>= 100 clips, independent transcription, `expected_lang` per
   clip) and re-run the commands above. The tooling is the whole procedure.

## Caveats

- **Anchoring bias:** references were produced in `review_ui.py` by correcting the stored transcript
  (the output of `large-v3-turbo`). The 9 `good` clips are that output accepted as-is, so turbo scores
  0 % WER on them by construction.
- 20 labelled clips (118 s total) — **indicative only**, not statistically meaningful; a single clip
  moves the mean by ~2 WER points.
- The reference transcripts are human-written `expected_text` from `review_ui.py`; the same reviewer
  wrote both good and bad verdicts, and several `bad` rows are single-word corrections of the stored
  transcript, which the WER then double-counts (one substitution in a 3-word sentence is 33 %).
- Timings were taken with the murmur dev server running (idle) on the same machine.
- `scripts/requirements-eval.txt` pins `av<19`: PyAV 19 dropped the `metadata_errors` kwarg that
  faster-whisper 1.2.1 still passes to `av.open()`, so a bare `pip install faster-whisper` produces
  `TypeError` on every clip.
