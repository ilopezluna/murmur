#!/usr/bin/env python3
"""Local HTTP ASR sidecar backed by faster-whisper (127.0.0.1 only).

Run with uvicorn (FastAPI):
  uvicorn asr_server:app --app-dir sidecar --host 127.0.0.1 --port 8090

Or run directly with the stdlib HTTP server fallback (zero extra web deps):
  python3 sidecar/asr_server.py --port 8090
"""

from __future__ import annotations

import argparse
import asyncio
import io
import json
import os
import tempfile
import wave
from contextlib import asynccontextmanager
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, urlparse

try:
    from fastapi import FastAPI, HTTPException, Query, Request
except ImportError:  # stdlib fallback remains importable without FastAPI
    FastAPI = None  # type: ignore[assignment]
    HTTPException = None  # type: ignore[assignment]
    Query = None  # type: ignore[assignment]
    Request = None  # type: ignore[assignment]

DEFAULT_ASR_MODEL = "Systran/faster-whisper-large-v3-turbo"
DEFAULT_DIARIZE_MODEL = "pyannote/speaker-diarization-community-1"
FALLBACK_DIARIZE_MODEL = "pyannote/speaker-diarization-3.1"
MAX_AUDIO_BYTES = 64 * 1024 * 1024


class FasterWhisperEngine:
    """Loads a faster-whisper model once and transcribes 16 kHz mono WAV bytes."""

    def __init__(
        self,
        model_id: str | None = None,
        device: str = "cpu",
        compute_type: str = "int8",
        beam_size: int = 5,
    ) -> None:
        self.model_id = (model_id or os.environ.get("MURMUR_ASR_MODEL") or DEFAULT_ASR_MODEL).strip()
        self.device = device
        self.compute_type = compute_type
        self.beam_size = beam_size
        self._model: Any = None

    def load(self) -> Any:
        if self._model is None:
            from faster_whisper import WhisperModel

            self._model = WhisperModel(
                self.model_id,
                device=self.device,
                compute_type=self.compute_type,
            )
        return self._model

    def transcribe_wav(
        self,
        wav_bytes: bytes,
        language: str | None = None,
        prompt: str | None = None,
    ) -> dict[str, Any]:
        model = self.load()
        with tempfile.NamedTemporaryFile(prefix="murmur-asr-", suffix=".wav", delete=True) as tmp:
            tmp.write(wav_bytes)
            tmp.flush()
            kwargs: dict[str, Any] = {
                "language": language or None,
                "beam_size": self.beam_size,
                "vad_filter": False,
            }
            if prompt:
                kwargs["initial_prompt"] = prompt
            raw_segments, info = model.transcribe(tmp.name, **kwargs)
            segments = [
                {
                    "start": round(float(seg.start), 3),
                    "end": round(float(seg.end), 3),
                    "text": seg.text.strip(),
                }
                for seg in raw_segments
                if seg.text and seg.text.strip()
            ]
        full_text = " ".join(s["text"] for s in segments).strip()
        return {
            "text": full_text,
            "language": str(info.language).lower() if getattr(info, "language", None) else None,
            "language_probability": (
                round(float(info.language_probability), 4)
                if getattr(info, "language_probability", None) is not None
                else None
            ),
            "segments": segments,
        }


class PyannoteDiarizer:
    """Lazy-loads a pyannote.audio diarization pipeline (requires HF_TOKEN env var)."""

    def __init__(self, model_id: str | None = None) -> None:
        self.model_id = (
            model_id or os.environ.get("MURMUR_DIARIZE_MODEL") or DEFAULT_DIARIZE_MODEL
        ).strip()
        self._pipeline: Any = None

    def load(self) -> Any:
        if self._pipeline is None:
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
                raise last_err
        return self._pipeline

    def diarize_wav(self, wav_bytes: bytes) -> dict[str, Any]:
        pipeline = self.load()
        with tempfile.NamedTemporaryFile(prefix="murmur-diarize-", suffix=".wav", delete=True) as tmp:
            tmp.write(wav_bytes)
            tmp.flush()
            diarization = pipeline(tmp.name)
            annotation = getattr(diarization, "speaker_diarization", diarization)
            turns = [
                {
                    "start": round(float(turn.start), 3),
                    "end": round(float(turn.end), 3),
                    "speaker": str(speaker),
                }
                for turn, _, speaker in annotation.itertracks(yield_label=True)
            ]
        return {"turns": turns}


def validate_wav_16khz_mono(wav_bytes: bytes) -> None:
    if not wav_bytes:
        raise ValueError("empty audio body")
    if len(wav_bytes) > MAX_AUDIO_BYTES:
        raise ValueError("audio payload exceeds maximum allowed size")
    try:
        with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
            if wf.getnchannels() != 1:
                raise ValueError(f"expected mono WAV, got {wf.getnchannels()} channels")
            if wf.getframerate() != 16000:
                raise ValueError(f"expected 16000 Hz WAV, got {wf.getframerate()} Hz")
    except (wave.Error, EOFError) as exc:
        raise ValueError(f"invalid WAV payload: {exc}") from exc


def handle_transcribe(
    engine: Any,
    wav_bytes: bytes,
    language: str | None = None,
    prompt: str | None = None,
) -> dict[str, Any]:
    validate_wav_16khz_mono(wav_bytes)
    lang = (language or "").strip().lower() or None
    if lang == "auto":
        lang = None
    clean_prompt = (prompt or "").strip() or None
    return engine.transcribe_wav(wav_bytes, language=lang, prompt=clean_prompt)


def handle_diarize(diarizer: Any, wav_bytes: bytes) -> dict[str, Any]:
    validate_wav_16khz_mono(wav_bytes)
    return diarizer.diarize_wav(wav_bytes)


def make_stdlib_handler(engine: Any, diarizer: Any = None):
    active_diarizer = diarizer or PyannoteDiarizer()

    class AsrHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            return

        def _send_json(self, status: int, payload: object) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path == "/health":
                self._send_json(
                    HTTPStatus.OK,
                    {"status": "ok", "model": getattr(engine, "model_id", DEFAULT_ASR_MODEL)},
                )
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "not found"})

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path not in {"/transcribe", "/diarize"}:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "not found"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "invalid Content-Length"})
                return
            if length <= 0 or length > MAX_AUDIO_BYTES:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "invalid audio body size"})
                return
            body = self.rfile.read(length)
            try:
                if parsed.path == "/diarize":
                    result = handle_diarize(active_diarizer, body)
                else:
                    qs = parse_qs(parsed.query)
                    language = qs.get("language", [None])[0]
                    prompt = qs.get("prompt", [None])[0]
                    result = handle_transcribe(engine, body, language=language, prompt=prompt)
            except ValueError as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return
            except Exception as exc:
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})
                return
            self._send_json(HTTPStatus.OK, result)

    return AsrHandler


def create_app(engine: Any = None, diarizer: Any = None):
    """Creates the FastAPI ASGI app for `uvicorn asr_server:app --host 127.0.0.1 --port 8090`."""
    if FastAPI is None:
        raise ImportError("fastapi is not installed")

    active_engine = engine or FasterWhisperEngine()
    active_diarizer = diarizer or PyannoteDiarizer()

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if hasattr(active_engine, "load"):
            active_engine.load()
        yield

    fastapi_app = FastAPI(title="murmur ASR sidecar", lifespan=lifespan)

    async def _read_bounded_body(request: Request) -> bytes:
        chunks: list[bytes] = []
        total = 0
        async for chunk in request.stream():
            total += len(chunk)
            if total > MAX_AUDIO_BYTES:
                raise HTTPException(
                    status_code=413, detail="audio payload exceeds maximum allowed size"
                )
            chunks.append(chunk)
        return b"".join(chunks)

    @fastapi_app.get("/health")
    def health() -> dict[str, Any]:
        return {"status": "ok", "model": getattr(active_engine, "model_id", DEFAULT_ASR_MODEL)}

    @fastapi_app.post("/transcribe")
    async def transcribe(
        request: Request,
        language: str | None = Query(default=None),
        prompt: str | None = Query(default=None),
    ) -> dict[str, Any]:
        body = await _read_bounded_body(request)
        try:
            return await asyncio.to_thread(
                handle_transcribe, active_engine, body, language=language, prompt=prompt
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @fastapi_app.post("/diarize")
    async def diarize(request: Request) -> dict[str, Any]:
        body = await _read_bounded_body(request)
        try:
            return await asyncio.to_thread(handle_diarize, active_diarizer, body)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    return fastapi_app


try:
    app = create_app()
except ImportError:
    app = None


def main() -> int:
    parser = argparse.ArgumentParser(description="Local HTTP ASR sidecar (127.0.0.1 only).")
    parser.add_argument("--port", type=int, default=8090, help="Local port on 127.0.0.1 (default: 8090)")
    parser.add_argument("--model", default=None, help=f"Model ID (default: {DEFAULT_ASR_MODEL})")
    args = parser.parse_args()

    engine = FasterWhisperEngine(model_id=args.model)
    engine.load()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_stdlib_handler(engine))
    print(f"murmur ASR sidecar listening on http://127.0.0.1:{args.port} (model={engine.model_id})")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
