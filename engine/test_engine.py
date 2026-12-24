#!/usr/bin/env python3
"""Unit tests for the stateless Python audio processing engine (no real models needed)."""

from __future__ import annotations

import io
import json
import math
import pathlib
import shutil
import struct
import subprocess
import sys
import threading
import types
import unittest
import urllib.error
import urllib.request
import wave
from http.server import ThreadingHTTPServer
from unittest import mock

import murmur_engine
import server as engine_server


def make_wav_bytes(
    duration_s: float = 2.0,
    amplitude: float = 0.25,
    sample_rate: int = 16000,
    channels: int = 1,
) -> bytes:
    buf = io.BytesIO()
    nframes = int(sample_rate * duration_s)
    samples = bytearray()
    for i in range(nframes):
        val = amplitude * math.sin(2.0 * math.pi * 330.0 * (i / sample_rate))
        s16 = max(-32768, min(32767, int(val * 32767)))
        frame = struct.pack("<h", s16) * channels
        samples.extend(frame)
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(bytes(samples))
    return buf.getvalue()


class StubDiarizer:
    def __init__(
        self,
        turns: list[murmur_engine.SpeakerTurn] | None = None,
        embeddings: dict[str, list[float]] | None = None,
    ) -> None:
        self.calls = 0
        self._turns = (
            turns
            if turns is not None
            else [
                murmur_engine.SpeakerTurn(0.0, 1.0, "SPEAKER_00"),
                murmur_engine.SpeakerTurn(1.0, 2.0, "SPEAKER_01"),
            ]
        )
        self._embeddings = (
            embeddings
            if embeddings is not None
            else {
                "SPEAKER_00": [3.0, 4.0, 0.0],
                "SPEAKER_01": [0.0, 3.0, 4.0],
            }
        )

    def diarize(
        self, pcm_16khz: list[float]
    ) -> tuple[list[murmur_engine.SpeakerTurn], dict[str, list[float]]]:
        self.calls += 1
        return self._turns, self._embeddings


class StubAsr:
    model_id = murmur_engine.DEFAULT_ASR_MODEL

    def __init__(self, responses: list[str] | None = None) -> None:
        self.calls: list[int] = []
        self._responses = list(responses) if responses is not None else ["bon dia", "hola que tal"]

    def transcribe(self, pcm_16khz: list[float]) -> str:
        self.calls.append(len(pcm_16khz))
        if self._responses:
            return self._responses.pop(0)
        return "text"


class MurmurEngineTest(unittest.TestCase):
    def test_defaults(self) -> None:
        self.assertEqual(
            murmur_engine.DEFAULT_ASR_MODEL,
            "OpenVoiceOS/stt-ca-es-conformer-transducer-large-onnx",
        )
        self.assertEqual(
            murmur_engine.DEFAULT_DIARIZE_MODEL,
            "pyannote/speaker-diarization-community-1",
        )

    def test_silence_returns_non_speech_without_calling_models(self) -> None:
        diarizer = StubDiarizer()
        asr = StubAsr()
        engine = murmur_engine.AudioEngine(asr=asr, diarizer=diarizer)

        out = engine.process(make_wav_bytes(duration_s=1.0, amplitude=0.0), "audio/wav")

        self.assertEqual(out["schema_version"], 1)
        self.assertFalse(out["is_speech"])
        self.assertEqual(out["turns"], [])
        self.assertAlmostEqual(out["audio"]["duration_secs"], 1.0, places=3)
        self.assertEqual(diarizer.calls, 0)
        self.assertEqual(asr.calls, [])

    def test_process_diarizes_transcribes_and_normalizes_embeddings(self) -> None:
        diarizer = StubDiarizer()
        asr = StubAsr(["  bon dia  ", "hola que tal"])
        engine = murmur_engine.AudioEngine(asr=asr, diarizer=diarizer)

        out = engine.process(make_wav_bytes(duration_s=2.0, amplitude=0.25), "audio/wav")

        self.assertEqual(out["schema_version"], 1)
        self.assertTrue(out["is_speech"])
        self.assertEqual(len(out["turns"]), 2)

        t0, t1 = out["turns"]
        self.assertEqual(t0["speaker_local"], "SPEAKER_00")
        self.assertEqual(t0["text"], "bon dia")
        self.assertIsNone(t0["language"])
        self.assertIsNone(t0["language_probability"])
        self.assertAlmostEqual(t0["start_secs"], 0.0, places=3)
        self.assertAlmostEqual(t0["end_secs"], 1.0, places=3)
        # [3, 4, 0] L2-normalized -> [0.6, 0.8, 0.0]
        self.assertAlmostEqual(t0["embedding"][0], 0.6, places=5)
        self.assertAlmostEqual(t0["embedding"][1], 0.8, places=5)
        self.assertAlmostEqual(t0["embedding"][2], 0.0, places=5)

        self.assertEqual(t1["speaker_local"], "SPEAKER_01")
        self.assertEqual(t1["text"], "hola que tal")
        self.assertAlmostEqual(t1["embedding"][1], 0.6, places=5)
        self.assertAlmostEqual(t1["embedding"][2], 0.8, places=5)

    def test_resolve_non_overlapping_turns_prefers_longer_and_drops_short(self) -> None:
        turns = [
            murmur_engine.SpeakerTurn(0.0, 1.8, "SPEAKER_00"),  # 1.8s
            murmur_engine.SpeakerTurn(1.5, 2.5, "SPEAKER_01"),  # 1.0s -> trimmed to [1.8, 2.5] (0.7s)
            murmur_engine.SpeakerTurn(2.6, 2.9, "SPEAKER_00"),  # 0.3s -> dropped (< 0.5s)
        ]
        resolved = murmur_engine.resolve_non_overlapping_turns(turns, clip_duration_secs=3.0)
        self.assertEqual(len(resolved), 2)
        self.assertEqual(resolved[0], murmur_engine.SpeakerTurn(0.0, 1.8, "SPEAKER_00"))
        self.assertEqual(resolved[1], murmur_engine.SpeakerTurn(1.8, 2.5, "SPEAKER_01"))

    def test_empty_text_turns_are_omitted(self) -> None:
        diarizer = StubDiarizer()
        asr = StubAsr(["   ", "hola"])
        engine = murmur_engine.AudioEngine(asr=asr, diarizer=diarizer)

        out = engine.process(make_wav_bytes(duration_s=2.0, amplitude=0.25), "audio/wav")
        self.assertTrue(out["is_speech"])
        self.assertEqual(len(out["turns"]), 1)
        self.assertEqual(out["turns"][0]["text"], "hola")
        self.assertEqual(out["turns"][0]["speaker_local"], "SPEAKER_01")

    def test_per_turn_embeddings_separate_same_local_speaker_turns(self) -> None:
        class PerTurnDiarizer(StubDiarizer):
            def __init__(self) -> None:
                super().__init__(
                    turns=[
                        murmur_engine.SpeakerTurn(0.0, 1.0, "SPEAKER_00"),
                        murmur_engine.SpeakerTurn(1.0, 2.0, "SPEAKER_00"),
                    ],
                    embeddings={"SPEAKER_00": [1.0, 1.0]},
                )
                self.turn_embs = [[1.0, 0.0], [0.0, 1.0]]

            def extract_embedding(self, pcm_16khz: list[float]) -> list[float]:
                return self.turn_embs.pop(0)

        engine = murmur_engine.AudioEngine(
            asr=StubAsr(["hola", "adeu"]),
            diarizer=PerTurnDiarizer(),
        )
        out = engine.process(make_wav_bytes(duration_s=2.0, amplitude=0.25), "audio/wav")

        self.assertEqual(len(out["turns"]), 2)
        self.assertEqual(out["turns"][0]["embedding"], [1.0, 0.0])
        self.assertEqual(out["turns"][1]["embedding"], [0.0, 1.0])

    def test_nan_turn_embedding_falls_back_to_diarizer_speaker_embedding(self) -> None:
        class FallbackToSharedDiarizer(StubDiarizer):
            def __init__(self) -> None:
                super().__init__(
                    turns=[murmur_engine.SpeakerTurn(0.0, 1.0, "SPEAKER_00")],
                    embeddings={"SPEAKER_00": [3.0, 4.0]},
                )

            def extract_embedding(self, pcm_16khz: list[float]) -> list[float]:
                return [float("nan"), float("nan")]

        engine = murmur_engine.AudioEngine(
            asr=StubAsr(["hola"]),
            diarizer=FallbackToSharedDiarizer(),
        )
        out = engine.process(make_wav_bytes(duration_s=1.0, amplitude=0.25), "audio/wav")

        self.assertEqual(len(out["turns"]), 1)
        self.assertAlmostEqual(out["turns"][0]["embedding"][0], 0.6, places=5)
        self.assertAlmostEqual(out["turns"][0]["embedding"][1], 0.8, places=5)

    def test_nan_diarizer_embedding_falls_back_to_turn_embedding(self) -> None:
        class FallbackDiarizer(StubDiarizer):
            def __init__(self) -> None:
                super().__init__(
                    turns=[murmur_engine.SpeakerTurn(0.0, 1.0, "SPEAKER_00")],
                    embeddings={"SPEAKER_00": [float("nan"), float("nan")]},
                )
                self.fallback_calls = 0

            def extract_embedding(self, pcm_16khz: list[float]) -> list[float]:
                self.fallback_calls += 1
                return [3.0, 4.0]

        diarizer = FallbackDiarizer()
        engine = murmur_engine.AudioEngine(asr=StubAsr(["hola"]), diarizer=diarizer)
        out = engine.process(make_wav_bytes(duration_s=1.0, amplitude=0.25), "audio/wav")

        self.assertEqual(diarizer.fallback_calls, 1)
        self.assertEqual(len(out["turns"]), 1)
        self.assertAlmostEqual(out["turns"][0]["embedding"][0], 0.6, places=5)
        self.assertAlmostEqual(out["turns"][0]["embedding"][1], 0.8, places=5)

    def test_invalid_embedding_raises_engine_error(self) -> None:
        for bad_emb in ([], [0.0, 0.0], [float("nan"), 1.0]):
            diarizer = StubDiarizer(
                turns=[murmur_engine.SpeakerTurn(0.0, 1.0, "SPEAKER_00")],
                embeddings={"SPEAKER_00": bad_emb},
            )
            engine = murmur_engine.AudioEngine(asr=StubAsr(["hola"]), diarizer=diarizer)
            with self.assertRaises(murmur_engine.EngineError):
                engine.process(make_wav_bytes(duration_s=1.0, amplitude=0.25), "audio/wav")

    def test_invalid_audio_raises_value_error(self) -> None:
        engine = murmur_engine.AudioEngine(asr=StubAsr(), diarizer=StubDiarizer())
        for bad in (b"", b"not-audio", b"RIFF"):
            with self.assertRaises(ValueError):
                engine.process(bad, "audio/wav")

    def test_decodes_float32_wav_m4a_and_opus_via_ffmpeg(self) -> None:
        if shutil.which("ffmpeg") is None:
            self.skipTest("ffmpeg not installed")

        # 1. Existing 1s M4A fixture
        m4a_path = (
            pathlib.Path(__file__).resolve().parent.parent
            / "crates/server/tests/fixtures/tone_1s.m4a"
        )
        m4a_pcm = murmur_engine.decode_audio_to_pcm16k(m4a_path.read_bytes(), "audio/mp4")
        m4a_stats = murmur_engine.compute_audio_stats(m4a_pcm)
        self.assertGreater(m4a_stats["duration_secs"], 0.8)
        self.assertGreater(m4a_stats["rms"], 0.01)

        # 2. 32-bit IEEE float WAV (rejected by stdlib wave, decoded via ffmpeg fallback)
        wav_pcm_bytes = make_wav_bytes(duration_s=0.5, amplitude=0.25)
        float_wav = subprocess.run(
            ["ffmpeg", "-v", "error", "-f", "wav", "-i", "pipe:0", "-c:a", "pcm_f32le", "-f", "wav", "pipe:1"],
            input=wav_pcm_bytes,
            capture_output=True,
            check=True,
        ).stdout
        float_pcm = murmur_engine.decode_audio_to_pcm16k(float_wav, "audio/wav")
        float_stats = murmur_engine.compute_audio_stats(float_pcm)
        self.assertAlmostEqual(float_stats["duration_secs"], 0.5, places=2)
        self.assertGreater(float_stats["rms"], 0.1)

        # 3. Ogg Opus compressed clip
        opus_bytes = subprocess.run(
            ["ffmpeg", "-v", "error", "-f", "wav", "-i", "pipe:0", "-c:a", "libopus", "-f", "ogg", "pipe:1"],
            input=wav_pcm_bytes,
            capture_output=True,
            check=True,
        ).stdout
        opus_pcm = murmur_engine.decode_audio_to_pcm16k(opus_bytes, "audio/ogg")
        opus_stats = murmur_engine.compute_audio_stats(opus_pcm)
        self.assertGreater(opus_stats["duration_secs"], 0.4)
        self.assertGreater(opus_stats["rms"], 0.1)

    def test_pyannote_diarizer_supports_v3_tuple_and_auth_fallback(self) -> None:
        calls: list[tuple[str, dict[str, object]]] = []

        class FakeTurn:
            def __init__(self, start: float, end: float) -> None:
                self.start = start
                self.end = end

        class FakeAnnotation:
            def labels(self):
                return ["SPEAKER_00", "SPEAKER_01"]

            def itertracks(self, yield_label: bool = False):
                return [
                    (FakeTurn(0.0, 1.2), None, "SPEAKER_00"),
                    (FakeTurn(1.2, 2.0), None, "SPEAKER_01"),
                ]

        class FakePipelineObj:
            def __call__(self, path: str, return_embeddings: bool = False):
                if return_embeddings:
                    return FakeAnnotation(), [[1.0, 0.0], [0.0, 1.0]]
                return FakeAnnotation()

        class FakePipelineCls:
            @staticmethod
            def from_pretrained(model_id: str, **kwargs):
                calls.append((model_id, kwargs))
                if "token" in kwargs:
                    raise TypeError("unexpected keyword argument 'token'")
                return FakePipelineObj()

        fake_mod = types.ModuleType("pyannote.audio")
        fake_mod.Pipeline = FakePipelineCls  # type: ignore[attr-defined]
        with mock.patch.dict(
            sys.modules,
            {"pyannote": types.ModuleType("pyannote"), "pyannote.audio": fake_mod},
        ):
            diarizer = murmur_engine.PyannoteDiarizer()
            turns, embeddings = diarizer.diarize([0.1] * 16000)

        self.assertEqual(len(turns), 2)
        self.assertEqual(embeddings["SPEAKER_00"], [1.0, 0.0])
        self.assertEqual(embeddings["SPEAKER_01"], [0.0, 1.0])
        self.assertTrue(any("use_auth_token" in kw for _, kw in calls))

    def test_pyannote_diarizer_supports_v4_diarize_output(self) -> None:
        class FakeTurn:
            def __init__(self, start: float, end: float) -> None:
                self.start = start
                self.end = end

        class FakeAnnotation:
            def labels(self):
                return ["SPEAKER_00"]

            def itertracks(self, yield_label: bool = False):
                return [(FakeTurn(0.0, 1.0), None, "SPEAKER_00")]

        class FakePipelineObj:
            def __call__(self, path: str, **kwargs):
                if "return_embeddings" in kwargs:
                    raise TypeError("unexpected keyword argument 'return_embeddings'")
                return types.SimpleNamespace(
                    speaker_diarization=FakeAnnotation(),
                    speaker_embeddings=[[0.5, 0.5]],
                )

        class FakePipelineCls:
            @staticmethod
            def from_pretrained(model_id: str, **kwargs):
                return FakePipelineObj()

        fake_mod = types.ModuleType("pyannote.audio")
        fake_mod.Pipeline = FakePipelineCls  # type: ignore[attr-defined]
        with mock.patch.dict(
            sys.modules,
            {"pyannote": types.ModuleType("pyannote"), "pyannote.audio": fake_mod},
        ):
            diarizer = murmur_engine.PyannoteDiarizer()
            turns, embeddings = diarizer.diarize([0.1] * 16000)

        self.assertEqual(len(turns), 1)
        self.assertEqual(embeddings["SPEAKER_00"], [0.5, 0.5])

    def test_http_server_health_and_process(self) -> None:
        engine = murmur_engine.AudioEngine(asr=StubAsr(["bon dia", "adeu"]), diarizer=StubDiarizer())
        srv = ThreadingHTTPServer(("127.0.0.1", 0), engine_server.make_stdlib_handler(engine))
        port = srv.server_address[1]
        thread = threading.Thread(target=srv.serve_forever, daemon=True)
        thread.start()
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health") as resp:
                self.assertEqual(resp.status, 200)
                health = json.loads(resp.read().decode("utf-8"))
            self.assertEqual(health["status"], "ok")
            self.assertEqual(health["schema_version"], 1)

            wav = make_wav_bytes(duration_s=2.0, amplitude=0.25)
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/process",
                data=wav,
                headers={"Content-Type": "audio/wav"},
                method="POST",
            )
            with urllib.request.urlopen(req) as resp:
                self.assertEqual(resp.status, 200)
                body = json.loads(resp.read().decode("utf-8"))
            self.assertEqual(body["schema_version"], 1)
            self.assertTrue(body["is_speech"])
            self.assertEqual(len(body["turns"]), 2)
            self.assertEqual(body["turns"][0]["text"], "bon dia")

            bad_req = urllib.request.Request(
                f"http://127.0.0.1:{port}/process",
                data=b"not-a-wav",
                headers={"Content-Type": "audio/wav"},
                method="POST",
            )
            with self.assertRaises(urllib.error.HTTPError) as ctx:
                urllib.request.urlopen(bad_req)
            self.assertEqual(ctx.exception.code, 400)
        finally:
            srv.shutdown()
            srv.server_close()


if __name__ == "__main__":
    unittest.main()
