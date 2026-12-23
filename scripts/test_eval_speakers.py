#!/usr/bin/env python3
"""Synthetic unit tests for scripts/eval_speakers.py (no real DB or voices)."""

from __future__ import annotations

import io
import json
import sqlite3
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import eval_speakers


def create_synthetic_speaker_db(db_path: Path) -> None:
    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute(
            """
            CREATE TABLE speakers (
                id TEXT PRIMARY KEY,
                display_name TEXT,
                centroid_json TEXT NOT NULL,
                sample_count INTEGER NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE segments (
                id INTEGER PRIMARY KEY,
                cluster_id TEXT NOT NULL,
                text TEXT NOT NULL,
                recorded_at TEXT NOT NULL,
                embedding_json TEXT
            )
            """
        )
        speakers = [
            ("c1", "SecretRealNameOne", [1.0, 0.0, 0.0]),
            ("c2", "SecretRealNameTwo", [0.0, 1.0, 0.0]),
            ("c3", None, [0.0, 0.0, 1.0]),  # unlabelled: must be ignored
        ]
        for cid, name, vec in speakers:
            conn.execute(
                "INSERT INTO speakers (id, display_name, centroid_json, sample_count) VALUES (?, ?, ?, 3)",
                (cid, name, json.dumps(vec)),
            )

        seg_rows = [
            (1, "c1", [0.99, 0.14, 0.0]),
            (2, "c1", [0.98, 0.20, 0.0]),
            (3, "c1", [1.00, 0.00, 0.0]),
            (4, "c2", [0.05, 0.99, 0.0]),
            (5, "c2", [0.10, 0.99, 0.0]),
            (6, "c2", [0.00, 1.00, 0.0]),
            (7, "c3", [0.00, 0.00, 1.0]),
        ]
        for sid, cid, emb in seg_rows:
            conn.execute(
                "INSERT INTO segments (id, cluster_id, text, recorded_at, embedding_json) VALUES (?, ?, 'hi', '2026-01-01T00:00:00Z', ?)",
                (sid, cid, json.dumps(emb)),
            )
        conn.commit()
    finally:
        conn.close()


class EvalSpeakersTest(unittest.TestCase):
    def test_synthetic_embeddings_metrics_and_anonymization(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "synthetic.db"
            create_synthetic_speaker_db(db_path)

            items = eval_speakers.load_labelled_embeddings(db_path)
            self.assertEqual(len(items), 6)  # unlabelled c3 excluded

            same, diff = eval_speakers.pairwise_similarities(items)
            self.assertEqual(len(same), 6)   # C(3,2) + C(3,2)
            self.assertEqual(len(diff), 9)   # 3 * 3

            metrics = eval_speakers.evaluate_thresholds(same, diff)
            self.assertEqual(metrics["min_error_fa"], 0)
            self.assertEqual(metrics["min_error_fr"], 0)
            self.assertEqual(metrics["eer"], 0.0)
            self.assertIsNotNone(metrics["far_1_pct"])
            self.assertIsNotNone(metrics["far_5_pct"])

            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = eval_speakers.print_report(items)
            self.assertEqual(rc, 0)
            out = buf.getvalue()
            self.assertIn("speaker A: 3 segments", out)
            self.assertIn("speaker B: 3 segments", out)
            self.assertIn("EER:", out)
            self.assertIn("<=1% FAR:", out)
            self.assertIn("<=5% FAR:", out)
            self.assertNotIn("SecretRealName", out)


if __name__ == "__main__":
    unittest.main()
