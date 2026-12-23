#!/usr/bin/env python3
"""Compare stored murmur transcripts against a stronger Whisper model or forced languages.

Reads recent (clip_id, file_path, stored_text) rows from murmur's SQLite database,
computes audio stats (duration, RMS, peak) for each retained WAV, and optionally
re-transcribes each clip with `whisper-cli` across one or more language settings
(e.g. `auto,ca,es`) to pinpoint whether errors come from audio capture, VAD, language
detection, or model size.

Example:
  python3 scripts/eval_clips.py \
    --db ./data/murmur.db \
    --model ./models/ggml-large-v3.bin \
    --langs auto,ca,es \
    --limit 15 \
    --out eval-report.jsonl
"""

from __future__ import annotations

import argparse
import json
import math
import re
import shutil
import sqlite3
import statistics
import struct
import subprocess
import sys
import tempfile
import time
import wave
from pathlib import Path
from typing import cast

DETECTED_LANG_RE = re.compile(r"auto-detected language:\s*([a-zA-Z0-9_-]+)(?:\s*\(p\s*=\s*([0-9.]+)\))?")
WORD_TOKEN_RE = re.compile(r"[^\wÀ-ÿ']+", re.UNICODE)


def normalize_words(text: str) -> list[str]:
    cleaned = WORD_TOKEN_RE.sub(" ", text.lower()).strip()
    return [w for w in cleaned.split() if w]


def word_error_rate(reference: str, hypothesis: str) -> float:
    ref = normalize_words(reference)
    hyp = normalize_words(hypothesis)
    if not ref:
        return 0.0 if not hyp else 1.0
    prev = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, start=1):
        curr = [i] + [0] * len(hyp)
        for j, h in enumerate(hyp, start=1):
            cost = 0 if r == h else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[-1] / len(ref)


def load_golden_clips(golden_path: Path, limit: int | None) -> list[dict[str, object]]:
    records: list[dict[str, object]] = []
    with golden_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            records.append(json.loads(line))
    return records[:limit] if limit is not None else records


def _decode_to_pcm16_16khz(path: Path) -> bytes | None:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        proc = subprocess.run(
            [ffmpeg, "-v", "error", "-i", str(path), "-ar", "16000", "-ac", "1", "-f", "s16le", "pipe:1"],
            capture_output=True,
            check=False,
        )
        return proc.stdout if proc.returncode == 0 else None
    afconvert = shutil.which("afconvert")
    if afconvert:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=True) as tmp:
            proc = subprocess.run(
                [afconvert, "-f", "WAVE", "-d", "LEI16@16000", "-c", "1", str(path), tmp.name],
                capture_output=True,
                check=False,
            )
            if proc.returncode != 0:
                return None
            raw_wav = Path(tmp.name).read_bytes()
            idx = raw_wav.find(b"data")
            if idx != -1 and idx + 8 <= len(raw_wav):
                size = struct.unpack_from("<I", raw_wav, idx + 4)[0]
                return raw_wav[idx + 8 : idx + 8 + size]
    return None


def wav_stats(path: Path) -> dict[str, object]:
    try:
        with wave.open(str(path), "rb") as wf:
            channels = wf.getnchannels()
            sampwidth = wf.getsampwidth()
            framerate = wf.getframerate()
            nframes = wf.getnframes()
            raw = wf.readframes(nframes)
    except wave.Error:
        pcm = _decode_to_pcm16_16khz(path)
        if pcm is None:
            return {
                "duration_s": 0.0,
                "rms": None,
                "peak": None,
                "sample_rate": 0,
                "channels": 0,
                "bits_per_sample": 0,
            }
        channels, sampwidth, framerate = 1, 2, 16000
        nframes = len(pcm) // 2
        raw = pcm

    duration_s = round(nframes / framerate, 2) if framerate else 0.0
    if nframes == 0 or framerate == 0:
        return {
            "duration_s": duration_s,
            "rms": 0.0,
            "peak": 0.0,
            "sample_rate": framerate,
            "channels": channels,
            "bits_per_sample": sampwidth * 8,
        }

    total_samples = len(raw) // sampwidth if sampwidth else 0
    if sampwidth == 1:
        samples = ((b - 128) / 128.0 for b in raw)
    elif sampwidth == 2:
        samples = (s / 32768.0 for s in struct.unpack(f"<{total_samples}h", raw))
    elif sampwidth == 3:
        samples = (
            int.from_bytes(raw[i : i + 3], "little", signed=True) / 8388608.0
            for i in range(0, total_samples * 3, 3)
        )
    elif sampwidth == 4:
        samples = (s / 2147483648.0 for s in struct.unpack(f"<{total_samples}i", raw))
    else:
        return {
            "duration_s": duration_s,
            "rms": None,
            "peak": None,
            "sample_rate": framerate,
            "channels": channels,
            "bits_per_sample": sampwidth * 8,
        }

    sum_sq = 0.0
    peak = 0.0
    for norm in samples:
        a = abs(norm)
        if a > peak:
            peak = a
        sum_sq += norm * norm
    rms = math.sqrt(sum_sq / total_samples) if total_samples else 0.0
    return {
        "duration_s": duration_s,
        "rms": round(rms, 4),
        "peak": round(peak, 4),
        "sample_rate": framerate,
        "channels": channels,
        "bits_per_sample": sampwidth * 8,
    }


def run_whisper(
    binary: str,
    model: Path,
    wav_path: Path,
    lang: str,
    beam_size: int,
    prompt: str | None,
) -> dict[str, object]:
    cmd = [
        binary,
        "-m",
        str(model),
        "-l",
        lang,
        "-bs",
        str(beam_size),
        "-nt",
        "--suppress-nst",
    ]
    if prompt:
        cmd.extend(["--prompt", prompt])
    cmd.extend(["-f", str(wav_path)])

    t0 = time.monotonic()
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    elapsed_ms = int((time.monotonic() - t0) * 1000)

    detected = None
    prob = None
    match = DETECTED_LANG_RE.search(proc.stderr)
    if match:
        detected = match.group(1).lower()
        prob = float(match.group(2)) if match.group(2) else None

    if proc.returncode != 0:
        return {
            "error": proc.stderr.strip() or f"exit code {proc.returncode}",
            "elapsed_ms": elapsed_ms,
        }

    return {
        "text": proc.stdout.strip(),
        "detected_language": detected,
        "detected_prob": prob,
        "elapsed_ms": elapsed_ms,
    }


def run_faster_whisper(
    model,
    wav_path: Path,
    lang: str,
    beam_size: int,
    prompt: str | None = None,
) -> dict[str, object]:
    t0 = time.monotonic()
    kwargs: dict[str, object] = {
        "language": None if lang == "auto" else lang,
        "beam_size": beam_size,
        "vad_filter": False,
    }
    if prompt:
        kwargs["initial_prompt"] = prompt
    segments, info = model.transcribe(str(wav_path), **kwargs)
    text = " ".join(seg.text.strip() for seg in segments).strip()
    elapsed_ms = int((time.monotonic() - t0) * 1000)
    return {
        "text": text,
        "detected_language": str(info.language).lower() if info.language else None,
        "detected_prob": round(float(info.language_probability), 4)
        if info.language_probability is not None
        else None,
        "elapsed_ms": elapsed_ms,
    }


def load_recent_clips(db_path: Path, limit: int) -> list[dict[str, object]]:
    conn = sqlite3.connect(str(db_path))
    try:
        rows = conn.execute(
            """
            SELECT ac.id, ac.file_path, ac.recorded_at,
                   GROUP_CONCAT(seg.text, ' | ') AS stored_text
            FROM audio_clips ac
            LEFT JOIN segments seg ON seg.clip_id = ac.id
            WHERE ac.pending_deletion = 0
            GROUP BY ac.id, ac.file_path, ac.recorded_at
            ORDER BY ac.recorded_at DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
    finally:
        conn.close()

    return [
        {
            "clip_id": r[0],
            "file_path": r[1],
            "recorded_at": r[2],
            "stored_text": r[3] or "",
        }
        for r in rows
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate stored murmur audio clips with Whisper.")
    parser.add_argument("--db", type=Path, default=Path("./data/murmur.db"), help="Path to murmur.db")
    parser.add_argument(
        "--golden",
        type=Path,
        default=None,
        help="Optional golden_set.jsonl (from review_ui.py) to evaluate and compute WER",
    )
    parser.add_argument(
        "--backend",
        choices=["whisper-cli", "faster-whisper"],
        default="whisper-cli",
        help="Transcription backend (default: whisper-cli; faster-whisper needs scripts/requirements-eval.txt)",
    )
    parser.add_argument(
        "--model",
        default="./models/ggml-large-v3.bin",
        help="GGML model path for whisper-cli, or a faster-whisper model id / local dir "
        "(e.g. projecte-aina/faster-whisper-large-v3-ca-3catparla)",
    )
    parser.add_argument("--whisper-bin", default="whisper-cli", help="whisper-cli binary name or path")
    parser.add_argument(
        "--langs",
        default="auto,ca,es",
        help="Comma-separated languages to evaluate (default: auto,ca,es)",
    )
    parser.add_argument("--beam-size", type=int, default=5, help="Beam size (both backends)")
    parser.add_argument("--prompt", default=None, help="Optional initial prompt for whisper-cli or faster-whisper")
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Max clips to evaluate (default: 20 for --db, all records for --golden)",
    )
    parser.add_argument(
        "--only-stats",
        action="store_true",
        help="Only print clip audio stats and stored transcripts without running Whisper",
    )
    parser.add_argument("--out", type=Path, default=None, help="Optional JSONL output report path")
    args = parser.parse_args()

    if args.golden is not None:
        if not args.golden.exists():
            print(f"error: golden set not found at {args.golden}", file=sys.stderr)
            return 1
        clips = load_golden_clips(args.golden, args.limit)
    else:
        if not args.db.exists():
            print(f"error: database not found at {args.db}", file=sys.stderr)
            return 1
        clips = load_recent_clips(args.db, args.limit if args.limit is not None else 20)

    if not args.only_stats:
        if args.backend == "whisper-cli":
            if not Path(args.model).exists():
                print(
                    f"error: model not found at {args.model} (pass --model or use --only-stats)",
                    file=sys.stderr,
                )
                return 1
            whisper_model = Path(args.model)
            transcribe = lambda wav, lang: run_whisper(  # noqa: E731
                args.whisper_bin, whisper_model, wav, lang, args.beam_size, args.prompt
            )
        else:
            try:
                from faster_whisper import WhisperModel
            except ImportError:
                print(
                    "error: faster-whisper is not installed "
                    "(pip install -r scripts/requirements-eval.txt, in a venv)",
                    file=sys.stderr,
                )
                return 1

            # shortcut: CPU int8 only (Apple Silicon safe default); add device/compute-type flags if a GPU host appears
            fw_model = WhisperModel(args.model, device="cpu", compute_type="int8")
            transcribe = lambda wav, lang: run_faster_whisper(  # noqa: E731
                fw_model, wav, lang, args.beam_size, args.prompt
            )
    else:
        transcribe = None

    langs = [l.strip() for l in args.langs.split(",") if l.strip()]
    if not clips:
        print("No retained audio clips found.")
        return 0

    ok = evaluate_clips(
        clips=clips,
        langs=langs,
        transcribe=transcribe,
        is_golden=args.golden is not None,
        backend=args.backend,
        model_name=str(args.model),
        only_stats=args.only_stats,
        out_path=args.out,
    )
    if not ok:
        print("error: no clip was transcribed successfully", file=sys.stderr)
        return 1
    if args.out:
        print(f"\nWrote JSONL report to {args.out}")
    return 0


def evaluate_clips(
    clips: list[dict[str, object]],
    langs: list[str],
    transcribe,
    is_golden: bool,
    backend: str,
    model_name: str,
    only_stats: bool,
    out_path: Path | None,
) -> bool:
    wer_totals: dict[str, list[float]] = {lang: [] for lang in langs}
    wer_by_label: dict[tuple[str, str], list[float]] = {}
    wer_by_condition: dict[tuple[str, str], list[float]] = {}
    elapsed_s: dict[str, list[float]] = {lang: [] for lang in langs}
    audio_s: dict[str, float] = {lang: 0.0 for lang in langs}
    empty_outputs: dict[str, int] = {lang: 0 for lang in langs}
    run_errors: dict[str, int] = {lang: 0 for lang in langs}
    noise_false_positives: dict[str, int] = {lang: 0 for lang in langs}
    noise_evaluated: dict[str, int] = {lang: 0 for lang in langs}
    noise_errors: dict[str, int] = {lang: 0 for lang in langs}

    out_file = out_path.open("w", encoding="utf-8") if out_path else None
    try:
        for idx, clip in enumerate(clips, start=1):
            wav_path = Path(str(clip["file_path"]))
            print(f"\n[{idx}/{len(clips)}] {clip['clip_id']}  ({clip['recorded_at']})")
            print(f"  wav:    {wav_path}")
            if not wav_path.exists():
                print("  status: MISSING ON DISK")
                continue

            stats = wav_stats(wav_path)
            if stats["rms"] is None or stats["peak"] is None:
                print(
                    f"  audio:  duration={stats['duration_s']:.2f}s  "
                    f"rms=n/a  peak=n/a (unsupported {stats['bits_per_sample']}-bit WAV)"
                )
            else:
                print(
                    f"  audio:  duration={stats['duration_s']:.2f}s  "
                    f"rms={stats['rms']:.4f}  peak={stats['peak']:.4f}"
                )
            print(f"  stored: {clip.get('stored_text', '')}")
            expected_text = clip.get("expected_text")
            verdict = clip.get("verdict")
            is_blind = bool(clip.get("blind"))
            if verdict or is_blind:
                tag = f"{verdict},blind" if (verdict and is_blind) else (verdict or "blind")
                print(f"  golden: [{tag}] {expected_text or '<silence/noise>'}")

            runs: dict[str, object] = {}
            if not only_stats:
                for lang in langs:
                    try:
                        res = transcribe(wav_path, lang)
                    except Exception as exc:  # a backend failure on one clip must not abort the run
                        res = {"error": str(exc), "elapsed_ms": 0}
                    if "error" in res:
                        runs[lang] = res
                        run_errors[lang] += 1
                        if verdict == "noise":
                            noise_errors[lang] += 1
                        print(f"  {lang:>6}: ERROR ({res['error']})")
                    else:
                        wer_str = ""
                        if verdict == "noise":
                            noise_evaluated[lang] += 1
                            if normalize_words(str(res["text"])):
                                noise_false_positives[lang] += 1
                                wer_str = " [HALLUCINATION]"
                        elif (is_blind or verdict in {"good", "bad"}) and isinstance(expected_text, str):
                            # Always score against expected_text (never treat 'good' as 0% WER).
                            wer = word_error_rate(expected_text, str(res["text"]))
                            res["wer"] = round(wer, 4)
                            wer_totals[lang].append(wer)
                            label = str(clip.get("expected_lang") or "unlabelled")
                            wer_by_label.setdefault((lang, label), []).append(wer)
                            cond = str(clip.get("condition") or "").strip()
                            if cond:
                                wer_by_condition.setdefault((lang, cond), []).append(wer)
                            wer_str = f" [WER={wer * 100:.1f}%]"
                        runs[lang] = res
                        elapsed_s[lang].append(cast(float, res["elapsed_ms"]) / 1000.0)
                        audio_s[lang] += cast(float, stats["duration_s"])
                        if not normalize_words(str(res["text"])):
                            empty_outputs[lang] += 1
                        det = res.get("detected_language")
                        prob = res.get("detected_prob")
                        det_str = f" [det={det} p={prob:.2f}]" if det and prob is not None else (
                            f" [det={det}]" if det else ""
                        )
                        print(f"  {lang:>6}{det_str}{wer_str} ({res['elapsed_ms']}ms): {res['text']}")

            if out_file is not None:
                record = {**clip, "audio": stats, "runs": runs}
                out_file.write(json.dumps(record, ensure_ascii=False) + "\n")
    finally:
        if out_file is not None:
            out_file.close()

    if is_golden and not only_stats:
        print("\n=== Golden Set Summary ===")
        print(f"  backend={backend} model={model_name} clips={len(clips)}")
        for lang in langs:
            scores = wer_totals[lang]
            timings = elapsed_s[lang]
            mean_s = (sum(timings) / len(timings)) if timings else 0.0
            rtf = (sum(timings) / audio_s[lang]) if audio_s[lang] else 0.0
            parts = [
                f"mean WER={sum(scores) / len(scores) * 100.0:.1f}%" if scores else "mean WER=n/a",
                f"median WER={statistics.median(scores) * 100.0:.1f}%" if scores else "median WER=n/a",
                f"n={len(scores)}",
                f"mean={mean_s:.2f}s/clip",
                f"RTF={rtf:.2f}",
                f"empty={empty_outputs[lang]}",
                f"errors={run_errors[lang]}",
            ]
            if noise_evaluated[lang] or noise_errors[lang]:
                parts.append(
                    f"noise hallucinations={noise_false_positives[lang]}/{noise_evaluated[lang]}"
                )
                if noise_errors[lang]:
                    parts.append(f"noise errors={noise_errors[lang]}")
            print(f"  {lang:>6}: {', '.join(parts)}")
        for (lang, label), scores in sorted(wer_by_label.items()):
            avg = sum(scores) / len(scores) * 100.0
            print(f"  {lang:>6}/label={label}: mean WER={avg:.1f}% (n={len(scores)})")
        for (lang, cond), scores in sorted(wer_by_condition.items()):
            avg = sum(scores) / len(scores) * 100.0
            print(f"  {lang:>6}/condition={cond}: mean WER={avg:.1f}% (n={len(scores)})")

    return only_stats or any(elapsed_s.values())


if __name__ == "__main__":
    raise SystemExit(main())
