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


def make_stdlib_handler(engine: Any):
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
            if parsed.path != "/transcribe":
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
            qs = parse_qs(parsed.query)
            language = qs.get("language", [None])[0]
            prompt = qs.get("prompt", [None])[0]
            try:
                result = handle_transcribe(engine, body, language=language, prompt=prompt)
            except ValueError as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return
            except Exception as exc:
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})
                return
            self._send_json(HTTPStatus.OK, result)

    return AsrHandler


def create_app(engine: Any = None):
    """Creates the FastAPI ASGI app for `uvicorn asr_server:app --host 127.0.0.1 --port 8090`."""
    if FastAPI is None:
        raise ImportError("fastapi is not installed")

    active_engine = engine or FasterWhisperEngine()

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if hasattr(active_engine, "load"):
            active_engine.load()
        yield

    fastapi_app = FastAPI(title="murmur ASR sidecar", lifespan=lifespan)

    @fastapi_app.get("/health")
    def health() -> dict[str, Any]:
        return {"status": "ok", "model": getattr(active_engine, "model_id", DEFAULT_ASR_MODEL)}

    @fastapi_app.post("/transcribe")
    async def transcribe(
        request: Request,
        language: str | None = Query(default=None),
        prompt: str | None = Query(default=None),
    ) -> dict[str, Any]:
        chunks: list[bytes] = []
        total = 0
        async for chunk in request.stream():
            total += len(chunk)
            if total > MAX_AUDIO_BYTES:
                raise HTTPException(status_code=413, detail="audio payload exceeds maximum allowed size")
            chunks.append(chunk)
        body = b"".join(chunks)
        try:
            return await asyncio.to_thread(
                handle_transcribe, active_engine, body, language=language, prompt=prompt
            )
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
