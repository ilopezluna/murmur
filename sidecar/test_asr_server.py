#!/usr/bin/env python3
"""Unit tests for the local ASR sidecar with a stubbed model (no real audio/model)."""

from __future__ import annotations

import io
import json
import threading
import unittest
import urllib.error
import urllib.request
import wave
from http.server import ThreadingHTTPServer

import asr_server


def make_wav_bytes(sample_rate: int = 16000, channels: int = 1, duration_s: float = 0.2) -> bytes:
    buf = io.BytesIO()
    nframes = int(sample_rate * duration_s)
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(b"\x00\x00" * nframes * channels)
    return buf.getvalue()


class StubEngine:
    model_id = asr_server.DEFAULT_ASR_MODEL

    def __init__(self) -> None:
        self.calls: list[tuple[int, str | None, str | None]] = []

    def transcribe_wav(
        self, wav_bytes: bytes, language: str | None = None, prompt: str | None = None
    ) -> dict[str, object]:
        self.calls.append((len(wav_bytes), language, prompt))
        return {
            "text": "Bon dia",
            "language": language or "ca",
            "language_probability": 0.93,
            "segments": [{"start": 0.0, "end": 0.2, "text": "Bon dia"}],
        }


class AsrSidecarTest(unittest.TestCase):
    def test_default_model_is_large_v3_turbo(self) -> None:
        self.assertEqual(asr_server.DEFAULT_ASR_MODEL, "Systran/faster-whisper-large-v3-turbo")

    def test_health_and_transcribe_over_http(self) -> None:
        engine = StubEngine()
        server = ThreadingHTTPServer(("127.0.0.1", 0), asr_server.make_stdlib_handler(engine))
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health") as resp:
                self.assertEqual(resp.status, 200)
                health = json.loads(resp.read().decode("utf-8"))
            self.assertEqual(health["status"], "ok")

            wav = make_wav_bytes()
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/transcribe?language=ca",
                data=wav,
                headers={"Content-Type": "audio/wav"},
                method="POST",
            )
            with urllib.request.urlopen(req) as resp:
                self.assertEqual(resp.status, 200)
                body = json.loads(resp.read().decode("utf-8"))
            self.assertEqual(body["text"], "Bon dia")
            self.assertEqual(body["language"], "ca")
            self.assertAlmostEqual(body["language_probability"], 0.93)
            self.assertEqual(len(body["segments"]), 1)
            self.assertEqual(engine.calls, [(len(wav), "ca", None)])

            # Non-WAV and truncated WAV headers must both return 400.
            for bad_payload in (b"not-a-wav", b"RIFF"):
                bad_req = urllib.request.Request(
                    f"http://127.0.0.1:{port}/transcribe",
                    data=bad_payload,
                    headers={"Content-Type": "audio/wav"},
                    method="POST",
                )
                with self.assertRaises(urllib.error.HTTPError) as ctx:
                    urllib.request.urlopen(bad_req)
                self.assertEqual(ctx.exception.code, 400)
        finally:
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    unittest.main()
