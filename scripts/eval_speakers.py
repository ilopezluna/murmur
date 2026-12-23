#!/usr/bin/env python3
"""Evaluate speaker-embedding cosine thresholds from labelled segments in murmur's SQLite DB.

Computes all same-speaker and different-speaker pairwise cosine similarities using
stored per-segment embeddings (`segments.embedding_json`), anonymizing speaker display
names as `speaker A`, `speaker B`, ... so output never leaks real names.

Example:
  python3 scripts/eval_speakers.py --db ./data/murmur.db
"""

from __future__ import annotations

import argparse
import bisect
import json
import math
import sqlite3
import statistics
import sys
from pathlib import Path


def cosine_similarity(a: list[float], b: list[float]) -> float | None:
    if not a or len(a) != len(b):
        return None
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return None
    return max(-1.0, min(1.0, dot / (na * nb)))


def load_labelled_embeddings(db_path: Path) -> list[tuple[str, list[float]]]:
    """Returns `(anonymized_speaker_id, embedding)` pairs for labelled segments."""
    conn = sqlite3.connect(str(db_path))
    try:
        cols = {row[1] for row in conn.execute("PRAGMA table_info(segments)").fetchall()}
        if "embedding_json" not in cols:
            return []
        rows = conn.execute(
            """
            SELECT spk.display_name, seg.embedding_json
            FROM segments seg
            JOIN speakers spk ON spk.id = seg.cluster_id
            WHERE spk.display_name IS NOT NULL
              AND TRIM(spk.display_name) != ''
              AND seg.embedding_json IS NOT NULL
            ORDER BY seg.id ASC
            """
        ).fetchall()
    finally:
        conn.close()

    anon_map: dict[str, str] = {}
    items: list[tuple[str, list[float]]] = []
    for raw_name, emb_json in rows:
        name = str(raw_name).strip()
        if name not in anon_map:
            idx = len(anon_map)
            label = f"speaker {chr(ord('A') + idx)}" if idx < 26 else f"speaker #{idx + 1}"
            anon_map[name] = label
        try:
            vec = [float(v) for v in json.loads(emb_json)]
        except (TypeError, ValueError, json.JSONDecodeError):
            continue
        if vec:
            items.append((anon_map[name], vec))
    return items


def pairwise_similarities(
    items: list[tuple[str, list[float]]],
) -> tuple[list[float], list[float]]:
    same: list[float] = []
    diff: list[float] = []
    n = len(items)
    for i in range(n):
        spk_i, emb_i = items[i]
        for j in range(i + 1, n):
            spk_j, emb_j = items[j]
            sim = cosine_similarity(emb_i, emb_j)
            if sim is None:
                continue
            if spk_i == spk_j:
                same.append(sim)
            else:
                diff.append(sim)
    return same, diff


def evaluate_thresholds(same: list[float], diff: list[float]) -> dict[str, object]:
    if not same or not diff:
        raise ValueError("need at least one same-speaker pair and one different-speaker pair")

    same_sorted = sorted(same)
    diff_sorted = sorted(diff)
    n_same = len(same_sorted)
    n_diff = len(diff_sorted)

    # Evaluate on a 0.005-step grid plus exact rounded-to-4dp scores so printed `.4f`
    # thresholds match the reported FAR/FRR rates while staying O(P log P).
    candidates = sorted(
        {round(s, 4) for s in same_sorted}
        | {round(s, 4) for s in diff_sorted}
        | {round(i * 0.01, 4) for i in range(-100, 101)}
    )
    best_min_err = (float("inf"), 0.0, 0, 0)  # (fa+fr, threshold, fa, fr)
    best_eer = (float("inf"), 0.0, 0.0)      # (|far-frr|, eer, threshold)
    far_1_pct: tuple[float, float, float] | None = None  # (threshold, far, frr)
    far_5_pct: tuple[float, float, float] | None = None

    for thr in candidates:
        fa = n_diff - bisect.bisect_left(diff_sorted, thr)
        fr = bisect.bisect_left(same_sorted, thr)
        far = fa / n_diff
        frr = fr / n_same

        if (fa + fr) < best_min_err[0]:
            best_min_err = (fa + fr, thr, fa, fr)

        gap = abs(far - frr)
        if gap < best_eer[0]:
            best_eer = (gap, (far + frr) / 2.0, thr)

        if far <= 0.01 and far_1_pct is None:
            far_1_pct = (thr, far, frr)
        if far <= 0.05 and far_5_pct is None:
            far_5_pct = (thr, far, frr)

    return {
        "same_count": n_same,
        "diff_count": n_diff,
        "same_mean": statistics.mean(same_sorted),
        "diff_mean": statistics.mean(diff_sorted),
        "min_error_threshold": best_min_err[1],
        "min_error_fa": best_min_err[2],
        "min_error_fr": best_min_err[3],
        "eer": best_eer[1],
        "eer_threshold": best_eer[2],
        "far_1_pct": far_1_pct,
        "far_5_pct": far_5_pct,
    }


def format_histogram(values: list[float], step: float = 0.1) -> list[str]:
    buckets: dict[int, int] = {}
    for v in values:
        b = max(-10, min(9, int(math.floor(v / step))))
        buckets[b] = buckets.get(b, 0) + 1
    lines = []
    for b in sorted(buckets):
        lo = b * step
        hi = (b + 1) * step
        lines.append(f"  [{lo:+.1f}, {hi:+.1f}): {buckets[b]}")
    return lines


def print_report(items: list[tuple[str, list[float]]]) -> int:
    counts: dict[str, int] = {}
    for spk, _ in items:
        counts[spk] = counts.get(spk, 0) + 1

    print("=== Labelled Speakers (anonymized) ===")
    for spk, cnt in sorted(counts.items()):
        print(f"  {spk}: {cnt} segments")

    same, diff = pairwise_similarities(items)
    if not same or not diff:
        print(
            "Not enough labelled data: need >= 2 labelled speakers with >= 2 segments and stored embeddings.",
            file=sys.stderr,
        )
        return 1

    metrics = evaluate_thresholds(same, diff)
    print("\n=== Pairwise Cosine Similarities ===")
    print(
        f"  same-speaker: n={metrics['same_count']}, mean={metrics['same_mean']:.4f}, "
        f"min={min(same):.4f}, max={max(same):.4f}"
    )
    print(
        f"  diff-speaker: n={metrics['diff_count']}, mean={metrics['diff_mean']:.4f}, "
        f"min={min(diff):.4f}, max={max(diff):.4f}"
    )

    print("\nHistogram (same-speaker):")
    for line in format_histogram(same):
        print(line)
    print("Histogram (diff-speaker):")
    for line in format_histogram(diff):
        print(line)

    print("\n=== Threshold Metrics ===")
    print(
        f"  min(FA+FR): threshold={metrics['min_error_threshold']:.4f} "
        f"(FA={metrics['min_error_fa']}, FR={metrics['min_error_fr']})"
    )
    print(f"  EER:        {metrics['eer'] * 100.0:.2f}% at threshold={metrics['eer_threshold']:.4f}")
    if metrics["far_1_pct"] is not None:
        thr, far, frr = metrics["far_1_pct"]  # type: ignore[misc]
        print(f"  <=1% FAR:   threshold={thr:.4f} (FAR={far * 100:.2f}%, FRR={frr * 100:.2f}%)")
    else:
        print("  <=1% FAR:   n/a")
    if metrics["far_5_pct"] is not None:
        thr, far, frr = metrics["far_5_pct"]  # type: ignore[misc]
        print(f"  <=5% FAR:   threshold={thr:.4f} (FAR={far * 100:.2f}%, FRR={frr * 100:.2f}%)")
    else:
        print("  <=5% FAR:   n/a")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate speaker-matching cosine thresholds.")
    parser.add_argument("--db", type=Path, default=Path("./data/murmur.db"), help="Path to murmur.db")
    args = parser.parse_args()

    if not args.db.exists():
        print(f"error: database not found at {args.db}", file=sys.stderr)
        return 1

    items = load_labelled_embeddings(args.db)
    return print_report(items)


if __name__ == "__main__":
    raise SystemExit(main())
