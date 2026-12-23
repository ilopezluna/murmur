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
        self,
        wav_bytes: bytes,
        language: str | None = None,
        prompt: str | None = None,
        languages: list[str] | None = None,
    ) -> dict[str, object]:
        self.calls.append((len(wav_bytes), language, prompt))
        return {
            "text": "Bon dia",
            "language": language or (languages[0] if languages else "ca"),
            "language_probability": 0.93,
            "segments": [{"start": 0.0, "end": 0.2, "text": "Bon dia"}],
        }


class StubDiarizer:
    def diarize_wav(self, wav_bytes: bytes) -> dict[str, object]:
        return {
            "turns": [
                {"start": 0.0, "end": 1.2, "speaker": "SPEAKER_00"},
                {"start": 1.3, "end": 2.5, "speaker": "SPEAKER_01"},
            ]
        }


class AsrSidecarTest(unittest.TestCase):
    def test_default_model_is_large_v3_turbo(self) -> None:
        self.assertEqual(asr_server.DEFAULT_ASR_MODEL, "Systran/faster-whisper-large-v3-turbo")

    def test_health_and_transcribe_over_http(self) -> None:
        engine = StubEngine()
        diarizer = StubDiarizer()
        server = ThreadingHTTPServer(
            ("127.0.0.1", 0), asr_server.make_stdlib_handler(engine, diarizer=diarizer)
        )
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

            # POST /diarize returns speaker turns for valid WAV.
            diarize_req = urllib.request.Request(
                f"http://127.0.0.1:{port}/diarize",
                data=wav,
                headers={"Content-Type": "audio/wav"},
                method="POST",
            )
            with urllib.request.urlopen(diarize_req) as resp:
                self.assertEqual(resp.status, 200)
                diarized = json.loads(resp.read().decode("utf-8"))
            self.assertEqual(len(diarized["turns"]), 2)
            self.assertEqual(diarized["turns"][0]["speaker"], "SPEAKER_00")
            self.assertEqual(diarized["turns"][1]["speaker"], "SPEAKER_01")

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

    def test_select_allowed_language_renormalizes_probabilities(self) -> None:
        all_probs = [("fr", 0.50), ("ca", 0.30), ("es", 0.15), ("en", 0.05)]
        lang, prob = asr_server.select_allowed_language(all_probs, ["ca", "es", "en"])
        self.assertEqual(lang, "ca")
        # 0.30 / (0.30 + 0.15 + 0.05) = 0.60
        self.assertAlmostEqual(prob or 0.0, 0.6, places=4)

        none_lang, none_prob = asr_server.select_allowed_language([("fr", 0.9)], ["ca", "es"])
        self.assertIsNone(none_lang)
        self.assertIsNone(none_prob)

    def test_pyannote_diarizer_model_fallback_and_auth_retry(self) -> None:
        import sys
        import types
        from unittest import mock

        calls: list[tuple[str, dict[str, object]]] = []

        class FakeTurn:
            def __init__(self, start: float, end: float) -> None:
                self.start = start
                self.end = end

        class FakeAnnotation:
            def itertracks(self, yield_label: bool = False):
                return [(FakeTurn(0.0, 1.5), None, "SPEAKER_00")]

        class FakePipelineObj:
            def __call__(self, path: str):
                return types.SimpleNamespace(speaker_diarization=FakeAnnotation())

        class FakePipelineCls:
            @staticmethod
            def from_pretrained(model_id: str, **kwargs):
                calls.append((model_id, kwargs))
                if "token" in kwargs:
                    raise TypeError("unexpected keyword argument 'token'")
                if model_id == asr_server.DEFAULT_DIARIZE_MODEL:
                    raise RuntimeError("community-1 unavailable")
                return FakePipelineObj()

        fake_mod = types.ModuleType("pyannote.audio")
        fake_mod.Pipeline = FakePipelineCls  # type: ignore[attr-defined]
        with mock.patch.dict(sys.modules, {"pyannote": types.ModuleType("pyannote"), "pyannote.audio": fake_mod}):
            diarizer = asr_server.PyannoteDiarizer()
            res = diarizer.diarize_wav(make_wav_bytes())

        self.assertEqual(diarizer.model_id, asr_server.FALLBACK_DIARIZE_MODEL)
        self.assertEqual(res["turns"], [{"start": 0.0, "end": 1.5, "speaker": "SPEAKER_00"}])
        self.assertTrue(any(m == asr_server.FALLBACK_DIARIZE_MODEL and "use_auth_token" in kw for m, kw in calls))


if __name__ == "__main__":
    unittest.main()
