#!/usr/bin/env python3
"""Local HTTP server exposing the stateless murmur Python audio engine (127.0.0.1 only).

Run with uvicorn (FastAPI):
  uvicorn server:app --app-dir engine --host 127.0.0.1 --port 8090

Or run directly with the stdlib HTTP server:
  python3 engine/server.py --port 8090
"""

from __future__ import annotations

import argparse
import asyncio
import json
from contextlib import asynccontextmanager
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, urlparse

from murmur_engine import (
    AudioEngine,
    DEFAULT_ASR_MODEL,
    DEFAULT_DIARIZE_MODEL,
    ENGINE_SCHEMA_VERSION,
    EngineError,
    MAX_AUDIO_BYTES,
)

try:
    from fastapi import FastAPI, HTTPException, Query, Request
except ImportError:
    FastAPI = None  # type: ignore[assignment]
    HTTPException = None  # type: ignore[assignment]
    Query = None  # type: ignore[assignment]
    Request = None  # type: ignore[assignment]


def _parse_allowed_languages(raw: str | None) -> list[str] | None:
    if not raw:
        return None
    langs = [p.strip().lower() for p in raw.split(",") if p.strip()]
    return langs or None


def make_stdlib_handler(engine: AudioEngine):
    class EngineHandler(BaseHTTPRequestHandler):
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
            if urlparse(self.path).path == "/health":
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "status": "ok",
                        "schema_version": ENGINE_SCHEMA_VERSION,
                        "asr_model": getattr(engine.asr, "model_id", DEFAULT_ASR_MODEL),
                        "diarize_model": getattr(engine.diarizer, "model_id", DEFAULT_DIARIZE_MODEL),
                    },
                )
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "not found"})

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path != "/process":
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
            content_type = self.headers.get("Content-Type")
            qs = parse_qs(parsed.query)
            language_hint = qs.get("language_hint", [None])[0]
            allowed_languages = _parse_allowed_languages(qs.get("allowed_languages", [None])[0])
            try:
                result = engine.process(
                    body,
                    content_type=content_type,
                    language_hint=language_hint,
                    allowed_languages=allowed_languages,
                )
            except ValueError as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return
            except (EngineError, Exception) as exc:
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})
                return
            self._send_json(HTTPStatus.OK, result)

    return EngineHandler


def create_app(engine: AudioEngine | None = None):
    if FastAPI is None:
        raise ImportError("fastapi is not installed")

    active_engine = engine or AudioEngine()

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        active_engine.load()
        yield

    fastapi_app = FastAPI(title="murmur audio engine", lifespan=lifespan)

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
        return {
            "status": "ok",
            "schema_version": ENGINE_SCHEMA_VERSION,
            "asr_model": getattr(active_engine.asr, "model_id", DEFAULT_ASR_MODEL),
            "diarize_model": getattr(active_engine.diarizer, "model_id", DEFAULT_DIARIZE_MODEL),
        }

    @fastapi_app.post("/process")
    async def process(
        request: Request,
        language_hint: str | None = Query(default=None),
        allowed_languages: str | None = Query(default=None),
    ) -> dict[str, Any]:
        body = await _read_bounded_body(request)
        content_type = request.headers.get("content-type")
        try:
            return await asyncio.to_thread(
                active_engine.process,
                body,
                content_type=content_type,
                language_hint=language_hint,
                allowed_languages=_parse_allowed_languages(allowed_languages),
            )
        except ValueError as exc:
            print(f"[engine] 400 bad audio: {exc}", flush=True)
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except EngineError as exc:
            print(f"[engine] 500 engine error: {exc}", flush=True)
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    return fastapi_app


try:
    app = create_app()
except ImportError:
    app = None


def main() -> int:
    parser = argparse.ArgumentParser(description="Local stateless murmur audio engine (127.0.0.1 only).")
    parser.add_argument("--port", type=int, default=8090, help="Local port on 127.0.0.1 (default: 8090)")
    args = parser.parse_args()

    engine = AudioEngine()
    engine.load()
    srv = ThreadingHTTPServer(("127.0.0.1", args.port), make_stdlib_handler(engine))
    print(
        f"murmur audio engine listening on http://127.0.0.1:{args.port} "
        f"(asr={engine.asr.model_id}, diarize={engine.diarizer.model_id})"
    )
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
