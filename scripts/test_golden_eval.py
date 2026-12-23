#!/usr/bin/env python3
"""Synthetic unit tests for golden set v2 tooling (review_ui.py & eval_clips.py)."""

from __future__ import annotations

import io
import json
import sqlite3
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
import wave
from contextlib import redirect_stdout
from http.server import ThreadingHTTPServer
from pathlib import Path

import eval_clips
import review_ui


def write_synthetic_wav(path: Path, duration_s: float = 0.2, rate: int = 16000) -> None:
    nframes = int(duration_s * rate)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(b"\x00\x00" * nframes)


def create_synthetic_db(db_path: Path, clips: list[tuple[str, str, str, str]]) -> None:
    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute(
            """
            CREATE TABLE audio_clips (
                id TEXT PRIMARY KEY,
                file_path TEXT NOT NULL,
                recorded_at TEXT NOT NULL,
                pending_deletion INTEGER NOT NULL DEFAULT 0
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE segments (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                clip_id TEXT NOT NULL,
                text TEXT NOT NULL
            )
            """
        )
        for clip_id, file_path, recorded_at, text in clips:
            conn.execute(
                "INSERT INTO audio_clips (id, file_path, recorded_at, pending_deletion) VALUES (?, ?, ?, 0)",
                (clip_id, file_path, recorded_at),
            )
            conn.execute("INSERT INTO segments (clip_id, text) VALUES (?, ?)", (clip_id, text))
        conn.commit()
    finally:
        conn.close()


class ReviewUiBlindModeTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.wav_path = self.root / "clip1.wav"
        write_synthetic_wav(self.wav_path)
        self.db_path = self.root / "murmur.db"
        create_synthetic_db(
            self.db_path,
            [("clip-1", str(self.wav_path), "2026-01-01T10:00:00Z", "model guess")],
        )
        self.golden_path = self.root / "golden.jsonl"

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _start_server(self, blind: bool):
        golden = review_ui.GoldenStore(self.golden_path)
        server = ThreadingHTTPServer(("127.0.0.1", 0), lambda *a, **kw: None)
        port = server.server_address[1]
        server.RequestHandlerClass = review_ui.make_handler(
            self.db_path, golden, self.root, port, blind=blind
        )
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        return server, port

    def _post_review(self, port: int, payload: dict[str, object]) -> tuple[int, dict[str, object]]:
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/review",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as err:
            return err.code, json.loads(err.read().decode("utf-8"))

    def test_blind_mode_hides_stored_text_and_persists_fields(self) -> None:
        server, port = self._start_server(blind=True)
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/clips?filter=all") as resp:
                data = json.loads(resp.read().decode("utf-8"))
            self.assertEqual(len(data["clips"]), 1)
            self.assertEqual(data["clips"][0]["stored_text"], "")

            # Missing expected_lang must be rejected for non-noise reviews.
            status, err = self._post_review(
                port,
                {
                    "clip_id": "clip-1",
                    "verdict": "good",
                    "expected_text": "bon dia",
                    "expected_lang": "",
                },
            )
            self.assertEqual(status, 400)
            self.assertIn("expected_lang", err["error"])

            # Valid blind review saves blind=True, expected_lang, condition.
            status, saved = self._post_review(
                port,
                {
                    "clip_id": "clip-1",
                    "verdict": "good",
                    "expected_text": "bon dia a tothom",
                    "expected_lang": "mixed",
                    "condition": "overlap",
                },
            )
            self.assertEqual(status, 200)
            self.assertTrue(saved["blind"])
            self.assertEqual(saved["expected_lang"], "mixed")
            self.assertEqual(saved["condition"], "overlap")
            self.assertEqual(saved["expected_text"], "bon dia a tothom")
            self.assertNotIn("stored_text", saved)

            with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/clips?filter=all") as resp:
                after = json.loads(resp.read().decode("utf-8"))
            self.assertNotIn("stored_text", after["clips"][0]["review"])

            lines = [json.loads(l) for l in self.golden_path.read_text(encoding="utf-8").splitlines() if l.strip()]
            self.assertEqual(len(lines), 1)
            self.assertTrue(lines[0]["blind"])
            self.assertEqual(lines[0]["condition"], "overlap")
        finally:
            server.shutdown()
            server.server_close()

    def test_default_mode_shows_stored_text_and_allows_noise_without_lang(self) -> None:
        server, port = self._start_server(blind=False)
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/clips?filter=all") as resp:
                data = json.loads(resp.read().decode("utf-8"))
            self.assertEqual(data["clips"][0]["stored_text"], "model guess")

            status, saved = self._post_review(
                port,
                {
                    "clip_id": "clip-1",
                    "verdict": "noise",
                    "expected_text": "",
                    "expected_lang": "ca",
                    "condition": "noisy",
                },
            )
            self.assertEqual(status, 200)
            self.assertFalse(saved["blind"])
            self.assertEqual(saved["expected_lang"], "none")
            self.assertEqual(saved["condition"], "noisy")
        finally:
            server.shutdown()
            server.server_close()


class EvalClipsGroupedSummaryTest(unittest.TestCase):
    def test_per_lang_and_per_condition_wer_and_blind_uses_expected_text(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            wav1 = root / "c1.wav"
            wav2 = root / "c2.wav"
            wav3 = root / "c3.wav"
            for w in (wav1, wav2, wav3):
                write_synthetic_wav(w)

            clips = [
                {
                    "clip_id": "c1",
                    "file_path": str(wav1),
                    "recorded_at": "2026-01-01T10:00:00Z",
                    "stored_text": "wrong stored text",
                    "verdict": "good",
                    "blind": True,
                    "expected_text": "bon dia",
                    "expected_lang": "ca",
                    "condition": "clean",
                },
                {
                    "clip_id": "c2",
                    "file_path": str(wav2),
                    "recorded_at": "2026-01-01T10:01:00Z",
                    "stored_text": "buenos dias",
                    "verdict": "bad",
                    "blind": True,
                    "expected_text": "hola mundo",
                    "expected_lang": "es",
                    "condition": "noisy",
                },
                {
                    "clip_id": "c3",
                    "file_path": str(wav3),
                    "recorded_at": "2026-01-01T10:02:00Z",
                    "stored_text": "",
                    "verdict": "transcribed",
                    "blind": True,
                    "expected_text": "hello world",
                    "expected_lang": "en",
                    "condition": "overlap",
                },
            ]

            fake_outputs = {
                wav1: "bon dia",       # 0% WER against expected_text ("bon dia"), NOT stored_text
                wav2: "hola amigo",    # 50% WER against "hola mundo"
                wav3: "hello world",   # 0% WER against "hello world"
            }

            def fake_transcribe(wav: Path, lang: str) -> dict[str, object]:
                return {
                    "text": fake_outputs[wav],
                    "detected_language": lang,
                    "detected_prob": 0.99,
                    "elapsed_ms": 100,
                }

            buf = io.StringIO()
            with redirect_stdout(buf):
                ok = eval_clips.evaluate_clips(
                    clips=clips,
                    langs=["auto"],
                    transcribe=fake_transcribe,
                    is_golden=True,
                    backend="synthetic",
                    model_name="fake-model",
                    only_stats=False,
                    out_path=None,
                )
            self.assertTrue(ok)
            out = buf.getvalue()
            self.assertIn("auto/label=ca: mean WER=0.0% (n=1)", out)
            self.assertIn("auto/label=es: mean WER=50.0% (n=1)", out)
            self.assertIn("auto/label=en: mean WER=0.0% (n=1)", out)
            self.assertIn("auto/condition=clean: mean WER=0.0% (n=1)", out)
            self.assertIn("auto/condition=noisy: mean WER=50.0% (n=1)", out)
            self.assertIn("auto/condition=overlap: mean WER=0.0% (n=1)", out)

    def test_run_faster_whisper_forwards_prompt(self) -> None:
        captured: dict[str, object] = {}

        class FakeModel:
            def transcribe(self, path, **kwargs):
                captured.update(kwargs)
                seg = type("Seg", (), {"text": "bon dia"})()
                info = type("Info", (), {"language": "ca", "language_probability": 0.95})()
                return [seg], info

        res = eval_clips.run_faster_whisper(
            FakeModel(), Path("dummy.wav"), "ca", beam_size=5, prompt="Avui parlarem en català."
        )
        self.assertEqual(res["text"], "bon dia")
        self.assertEqual(captured.get("initial_prompt"), "Avui parlarem en català.")


if __name__ == "__main__":
    unittest.main()
