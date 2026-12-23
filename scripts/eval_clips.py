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
import sqlite3
import struct
import subprocess
import sys
import time
import wave
from pathlib import Path

DETECTED_LANG_RE = re.compile(r"auto-detected language:\s*([a-zA-Z0-9_-]+)(?:\s*\(p\s*=\s*([0-9.]+)\))?")


def wav_stats(path: Path) -> dict[str, object]:
    with wave.open(str(path), "rb") as wf:
        channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        framerate = wf.getframerate()
        nframes = wf.getnframes()
        raw = wf.readframes(nframes)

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
        "--model",
        type=Path,
        default=Path("./models/ggml-large-v3.bin"),
        help="Path to GGML Whisper model for comparison",
    )
    parser.add_argument("--whisper-bin", default="whisper-cli", help="whisper-cli binary name or path")
    parser.add_argument(
        "--langs",
        default="auto,ca,es",
        help="Comma-separated languages to evaluate (default: auto,ca,es)",
    )
    parser.add_argument("--beam-size", type=int, default=5, help="Beam size for whisper-cli")
    parser.add_argument("--prompt", default=None, help="Optional initial prompt for whisper-cli")
    parser.add_argument("--limit", type=int, default=20, help="Number of recent clips to inspect")
    parser.add_argument(
        "--only-stats",
        action="store_true",
        help="Only print clip audio stats and stored transcripts without running Whisper",
    )
    parser.add_argument("--out", type=Path, default=None, help="Optional JSONL output report path")
    args = parser.parse_args()

    if not args.db.exists():
        print(f"error: database not found at {args.db}", file=sys.stderr)
        return 1
    if not args.only_stats and not args.model.exists():
        print(
            f"error: model not found at {args.model} (pass --model or use --only-stats)",
            file=sys.stderr,
        )
        return 1

    langs = [l.strip() for l in args.langs.split(",") if l.strip()]
    clips = load_recent_clips(args.db, args.limit)
    if not clips:
        print("No retained audio clips found in database.")
        return 0

    out_file = args.out.open("w", encoding="utf-8") if args.out else None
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
            print(f"  stored: {clip['stored_text']}")

            runs: dict[str, object] = {}
            if not args.only_stats:
                for lang in langs:
                    res = run_whisper(
                        args.whisper_bin,
                        args.model,
                        wav_path,
                        lang,
                        args.beam_size,
                        args.prompt,
                    )
                    runs[lang] = res
                    if "error" in res:
                        print(f"  {lang:>6}: ERROR ({res['error']})")
                    else:
                        det = res.get("detected_language")
                        prob = res.get("detected_prob")
                        det_str = f" [det={det} p={prob:.2f}]" if det and prob is not None else (
                            f" [det={det}]" if det else ""
                        )
                        print(f"  {lang:>6}{det_str} ({res['elapsed_ms']}ms): {res['text']}")

            if out_file is not None:
                record = {**clip, "audio": stats, "runs": runs}
                out_file.write(json.dumps(record, ensure_ascii=False) + "\n")
    finally:
        if out_file is not None:
            out_file.close()

    if args.out:
        print(f"\nWrote JSONL report to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
