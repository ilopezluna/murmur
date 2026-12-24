"""Stateless Python audio processing engine for murmur.

Contract: docs/engine-contract.md (schema_version = 1).

Inputs:  raw audio bytes (WAV, Ogg Opus, or M4A) + optional content_type/options.
Outputs: structured dict with audio metrics, speech flag, and diarized turns
         (timestamps, clip-local speaker label, transcript text, and L2-normalized
         speaker embedding).

Holds no cross-clip state, database, or speaker identity registry so it can be
extracted as a standalone library or service.
"""

from __future__ import annotations

import array
import io
import math
import os
import struct
import subprocess
import tempfile
import wave
from dataclasses import dataclass
from typing import Any, Sequence

ENGINE_SCHEMA_VERSION = 1
TARGET_SAMPLE_RATE = 16_000
MIN_RMS = 0.002
MIN_DIARIZED_TURN_SECS = 0.5
MAX_AUDIO_BYTES = 64 * 1024 * 1024
MAX_DECODED_SAMPLES = TARGET_SAMPLE_RATE * 36 * 60

DEFAULT_ASR_MODEL = "OpenVoiceOS/stt-ca-es-conformer-transducer-large-onnx"
DEFAULT_DIARIZE_MODEL = "pyannote/speaker-diarization-community-1"
FALLBACK_DIARIZE_MODEL = "pyannote/speaker-diarization-3.1"


class EngineError(RuntimeError):
    """Raised when ASR, diarization, or embedding extraction fails."""


@dataclass(frozen=True)
class SpeakerTurn:
    start_secs: float
    end_secs: float
    local_label: str


def detect_audio_format(audio_bytes: bytes, content_type: str | None = None) -> str | None:
    if len(audio_bytes) >= 12 and audio_bytes[:4] == b"RIFF" and audio_bytes[8:12] == b"WAVE":
        return "wav"
    if audio_bytes.startswith(b"OggS"):
        return "opus"
    if len(audio_bytes) >= 8 and audio_bytes[4:8] == b"ftyp":
        return "m4a"
    if content_type:
        mime = content_type.split(";")[0].strip().lower()
        if mime in {"audio/wav", "audio/x-wav", "audio/wave"}:
            return "wav"
        if mime in {"audio/ogg", "audio/opus", "application/ogg"}:
            return "opus"
        if mime in {"audio/mp4", "audio/m4a", "audio/x-m4a", "audio/aac"}:
            return "m4a"
    return None


def _decode_wav_fast(audio_bytes: bytes) -> list[float] | None:
    """Decodes 16 kHz mono 16-bit PCM WAV directly without spawning ffmpeg."""
    try:
        with wave.open(io.BytesIO(audio_bytes), "rb") as wf:
            if wf.getnchannels() != 1 or wf.getframerate() != TARGET_SAMPLE_RATE:
                return None
            if wf.getsampwidth() != 2:
                return None
            nframes = wf.getnframes()
            if nframes > MAX_DECODED_SAMPLES:
                raise ValueError("decoded audio exceeds maximum allowed duration")
            raw = wf.readframes(nframes)
    except (wave.Error, EOFError):
        # Fall back to ffmpeg for non-PCM WAV encodings (e.g., 32-bit IEEE float);
        # genuinely corrupt payloads will fail in ffmpeg with ValueError.
        return None

    count = len(raw) // 2
    if count == 0:
        return []
    ints = struct.unpack(f"<{count}h", raw[: count * 2])
    scale = 1.0 / 32768.0
    return [s * scale for s in ints]


def _decode_with_ffmpeg(audio_bytes: bytes, ext: str) -> list[float]:
    with tempfile.NamedTemporaryFile(prefix="murmur-decode-", suffix=f".{ext}", delete=True) as tmp:
        tmp.write(audio_bytes)
        tmp.flush()
        try:
            with subprocess.Popen(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-i",
                    tmp.name,
                    "-ar",
                    str(TARGET_SAMPLE_RATE),
                    "-ac",
                    "1",
                    "-f",
                    "f32le",
                    "pipe:1",
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            ) as proc:
                assert proc.stdout is not None and proc.stderr is not None
                max_bytes = MAX_DECODED_SAMPLES * 4
                raw = proc.stdout.read(max_bytes + 4)
                if len(raw) > max_bytes:
                    proc.kill()
                    proc.wait()
                    raise ValueError("decoded audio exceeds maximum allowed duration")
                stderr = proc.stderr.read().decode("utf-8", errors="replace").strip()
                if proc.wait() != 0:
                    raise ValueError(f"ffmpeg decode failed: {stderr}")
                if len(raw) % 4 != 0:
                    raise ValueError("ffmpeg returned misaligned f32le PCM output")
        except FileNotFoundError as exc:
            raise ValueError("ffmpeg not found; install ffmpeg to decode compressed audio") from exc

    samples = array.array("f")
    samples.frombytes(raw)
    return list(samples)


def decode_audio_to_pcm16k(audio_bytes: bytes, content_type: str | None = None) -> list[float]:
    if not audio_bytes:
        raise ValueError("empty audio body")
    if len(audio_bytes) > MAX_AUDIO_BYTES:
        raise ValueError("audio payload exceeds maximum allowed size")

    fmt = detect_audio_format(audio_bytes, content_type)
    if fmt is None:
        raise ValueError("unrecognized audio format (expected WAV, Ogg Opus, or M4A)")

    if fmt == "wav":
        fast = _decode_wav_fast(audio_bytes)
        if fast is not None:
            return fast
    return _decode_with_ffmpeg(audio_bytes, fmt)


def encode_wav_16khz_mono(pcm_16khz: Sequence[float]) -> bytes:
    buf = io.BytesIO()
    clamped = [max(-32768, min(32767, int(max(-1.0, min(1.0, s)) * 32767))) for s in pcm_16khz]
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(TARGET_SAMPLE_RATE)
        wf.writeframes(struct.pack(f"<{len(clamped)}h", *clamped))
    return buf.getvalue()


def compute_audio_stats(pcm_16khz: Sequence[float]) -> dict[str, float]:
    if not pcm_16khz:
        return {"duration_secs": 0.0, "rms": 0.0, "peak": 0.0}
    sum_sq = 0.0
    peak = 0.0
    for s in pcm_16khz:
        a = abs(s)
        if a > peak:
            peak = a
        sum_sq += s * s
    rms = math.sqrt(sum_sq / len(pcm_16khz))
    return {
        "duration_secs": len(pcm_16khz) / float(TARGET_SAMPLE_RATE),
        "rms": rms,
        "peak": peak,
    }


def l2_normalize(vec: Sequence[float]) -> list[float]:
    if not vec:
        raise EngineError("diarizer returned an empty speaker embedding")
    floats = [float(v) for v in vec]
    if any(not math.isfinite(v) for v in floats):
        raise EngineError("diarizer returned a non-finite speaker embedding")
    norm = math.sqrt(sum(v * v for v in floats))
    if not math.isfinite(norm) or norm == 0.0:
        raise EngineError("diarizer returned a zero speaker embedding")
    return [v / norm for v in floats]


def resolve_non_overlapping_turns(
    turns: Sequence[SpeakerTurn],
    clip_duration_secs: float,
    min_turn_secs: float = MIN_DIARIZED_TURN_SECS,
) -> list[SpeakerTurn]:
    cleaned: list[SpeakerTurn] = []
    for t in turns:
        s = max(0.0, min(clip_duration_secs, float(t.start_secs)))
        e = max(0.0, min(clip_duration_secs, float(t.end_secs)))
        if e > s:
            cleaned.append(SpeakerTurn(s, e, str(t.local_label)))

    cleaned.sort(key=lambda t: (t.start_secs, -t.end_secs))

    resolved: list[SpeakerTurn] = []
    for turn in cleaned:
        start, end, label = turn.start_secs, turn.end_secs, turn.local_label
        while resolved:
            prev = resolved[-1]
            if start >= prev.end_secs:
                break
            prev_len = prev.end_secs - prev.start_secs
            turn_len = end - start
            if prev_len >= turn_len:
                start = prev.end_secs
                break
            new_prev_end = start
            if new_prev_end <= prev.start_secs:
                resolved.pop()
            else:
                resolved[-1] = SpeakerTurn(prev.start_secs, new_prev_end, prev.local_label)
                break
        if end > start:
            resolved.append(SpeakerTurn(start, end, label))

    return [t for t in resolved if (t.end_secs - t.start_secs) >= min_turn_secs]


class OnnxConformerAsr:
    """Runs projecte-aina/stt_ca-es_conformer_transducer_large via onnx-asr."""

    def __init__(self, model_id: str | None = None) -> None:
        self.model_id = (model_id or os.environ.get("MURMUR_ASR_MODEL") or DEFAULT_ASR_MODEL).strip()
        self._model: Any = None

    def load(self) -> Any:
        if self._model is None:
            import onnx_asr

            self._model = onnx_asr.load_model(self.model_id)
        return self._model

    def transcribe(self, pcm_16khz: Sequence[float]) -> str:
        import numpy as np

        model = self.load()
        waveform = np.asarray(pcm_16khz, dtype=np.float32)
        result = model.recognize(waveform, sample_rate=TARGET_SAMPLE_RATE)
        return str(result).strip()


class PyannoteDiarizer:
    """Mandatory within-clip diarizer + speaker embeddings backed by pyannote.audio."""

    def __init__(self, model_id: str | None = None) -> None:
        self.model_id = (
            model_id or os.environ.get("MURMUR_DIARIZE_MODEL") or DEFAULT_DIARIZE_MODEL
        ).strip()
        self._pipeline: Any = None

    def load(self) -> Any:
        if self._pipeline is None:
            try:
                import torch

                # PyTorch 2.16+ on macOS arm64 crashes in oneDNN LSTM under eval+no_grad with batch_size=1.
                if hasattr(torch.backends, "mkldnn"):
                    torch.backends.mkldnn.enabled = False
            except ImportError:
                pass

            from pyannote.audio import Pipeline

            hf_token = (os.environ.get("HF_TOKEN") or "").strip() or None
            candidates = [self.model_id]
            if self.model_id == DEFAULT_DIARIZE_MODEL:
                candidates.append(FALLBACK_DIARIZE_MODEL)
            last_err: Exception | None = None
            for candidate in candidates:
                try:
                    try:
                        self._pipeline = Pipeline.from_pretrained(candidate, token=hf_token)
                    except TypeError:
                        self._pipeline = Pipeline.from_pretrained(candidate, use_auth_token=hf_token)
                    self.model_id = candidate
                    break
                except Exception as exc:
                    last_err = exc
            if self._pipeline is None and last_err is not None:
                raise EngineError(f"failed to load pyannote pipeline: {last_err}") from last_err
        return self._pipeline

    def diarize(
        self, pcm_16khz: Sequence[float]
    ) -> tuple[list[SpeakerTurn], dict[str, list[float]]]:
        pipeline = self.load()
        wav_bytes = encode_wav_16khz_mono(pcm_16khz)
        with tempfile.NamedTemporaryFile(prefix="murmur-diarize-", suffix=".wav", delete=True) as tmp:
            tmp.write(wav_bytes)
            tmp.flush()
            # pyannote.audio 4.x returns DiarizeOutput(speaker_diarization, speaker_embeddings) directly.
            raw = pipeline(tmp.name)
            if not isinstance(raw, tuple) and getattr(raw, "speaker_embeddings", None) is None:
                # pyannote.audio 3.x requires return_embeddings=True to return (annotation, embeddings).
                raw = pipeline(tmp.name, return_embeddings=True)

        if isinstance(raw, tuple) and len(raw) == 2:
            annotation, raw_embeddings = raw
        else:
            annotation = getattr(raw, "speaker_diarization", raw)
            raw_embeddings = getattr(raw, "speaker_embeddings", None)

        if raw_embeddings is None:
            raise EngineError("pyannote pipeline did not return speaker embeddings")

        turns = [
            SpeakerTurn(round(float(turn.start), 3), round(float(turn.end), 3), str(speaker))
            for turn, _, speaker in annotation.itertracks(yield_label=True)
        ]

        labels = list(annotation.labels())
        speaker_embeddings: dict[str, list[float]] = {}
        for idx, label in enumerate(labels):
            if idx < len(raw_embeddings):
                vec = raw_embeddings[idx]
                speaker_embeddings[str(label)] = [float(v) for v in vec]

        return turns, speaker_embeddings

    def extract_embedding(self, pcm_16khz: Sequence[float]) -> list[float]:
        """Extracts a speaker embedding directly from a single turn waveform."""
        import torch

        pipeline = self.load()
        embed_fn = getattr(pipeline, "_embedding", None)
        if embed_fn is None:
            raise EngineError("pyannote pipeline does not expose _embedding")
        waveform = torch.tensor(pcm_16khz, dtype=torch.float32).reshape(1, 1, -1)
        with torch.no_grad():
            emb = embed_fn(waveform)
        return [float(v) for v in emb[0]]


class AudioEngine:
    """Stateless single-clip audio processor matching docs/engine-contract.md (v1)."""

    def __init__(self, asr: Any = None, diarizer: Any = None) -> None:
        self.asr = asr or OnnxConformerAsr()
        self.diarizer = diarizer or PyannoteDiarizer()

    def load(self) -> None:
        if hasattr(self.asr, "load"):
            self.asr.load()
        if hasattr(self.diarizer, "load"):
            self.diarizer.load()

    def process(
        self,
        audio_bytes: bytes,
        content_type: str | None = None,
        language_hint: str | None = None,
        allowed_languages: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        _ = (language_hint, allowed_languages)
        pcm = decode_audio_to_pcm16k(audio_bytes, content_type=content_type)
        audio = compute_audio_stats(pcm)

        if not pcm or audio["rms"] < MIN_RMS:
            return {
                "schema_version": ENGINE_SCHEMA_VERSION,
                "audio": audio,
                "is_speech": False,
                "turns": [],
            }

        raw_turns, raw_embeddings = self.diarizer.diarize(pcm)
        resolved = resolve_non_overlapping_turns(raw_turns, audio["duration_secs"])

        turns_out: list[dict[str, Any]] = []
        for turn in resolved:
            start_idx = min(len(pcm), round(turn.start_secs * TARGET_SAMPLE_RATE))
            end_idx = min(len(pcm), round(turn.end_secs * TARGET_SAMPLE_RATE))
            if end_idx <= start_idx:
                continue

            turn_pcm = pcm[start_idx:end_idx]
            text = self.asr.transcribe(turn_pcm).strip()
            if not text:
                continue

            # Prefer a per-turn embedding so turns wrongly grouped under one local speaker
            # by pyannote still receive distinct voice vectors; fall back to the clip-level
            # speaker embedding if per-turn extraction yields NaN/empty.
            embedding: list[float] | None = None
            if hasattr(self.diarizer, "extract_embedding"):
                try:
                    embedding = l2_normalize(self.diarizer.extract_embedding(turn_pcm))
                except EngineError:
                    embedding = None
            if embedding is None:
                embedding = l2_normalize(raw_embeddings.get(turn.local_label) or [])

            turns_out.append(
                {
                    "start_secs": turn.start_secs,
                    "end_secs": turn.end_secs,
                    "speaker_local": turn.local_label,
                    "text": text,
                    "language": None,
                    "language_probability": None,
                    "embedding": embedding,
                }
            )

        return {
            "schema_version": ENGINE_SCHEMA_VERSION,
            "audio": audio,
            "is_speech": True,
            "turns": turns_out,
        }
