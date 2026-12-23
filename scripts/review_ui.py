#!/usr/bin/env python3
"""Local web UI to listen to retained murmur clips and build a golden evaluation set.

Binds strictly to 127.0.0.1 (no external exposure) and stores annotations atomically
in a JSONL file (default: ./data/golden_set.jsonl) that can be benchmarked directly
with `scripts/eval_clips.py --golden ./data/golden_set.jsonl`.

Example:
  python3 scripts/review_ui.py --db ./data/murmur.db --golden ./data/golden_set.jsonl --port 8788
"""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
import sys
import tempfile
import threading
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

# Reuse wav_stats from sibling eval_clips.py.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_clips import wav_stats  # noqa: E402

VALID_VERDICTS = {"good", "bad", "noise"}
VALID_LANGS = {"ca", "es", "en", "mixed", "mix", "none", ""}
REQUIRED_SPEECH_LANGS = {"ca", "es", "en", "mixed", "mix"}
VALID_CONDITIONS = {"", "clean", "noisy", "overlap"}


class GoldenStore:
    def __init__(self, path: Path) -> None:
        self.path = path
        self._lock = threading.Lock()
        self._records: dict[str, dict[str, object]] = {}
        self._load()

    def _load(self) -> None:
        if not self.path.exists():
            return
        with self.path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    clip_id = rec.get("clip_id")
                    if isinstance(clip_id, str) and clip_id:
                        self._records[clip_id] = rec
                except json.JSONDecodeError:
                    continue

    def snapshot(self) -> dict[str, dict[str, object]]:
        with self._lock:
            return {k: dict(v) for k, v in self._records.items()}

    def upsert(self, record: dict[str, object]) -> dict[str, object]:
        clip_id = str(record["clip_id"])
        with self._lock:
            self._records[clip_id] = record
            self.path.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp_name = tempfile.mkstemp(
                prefix=".golden-", suffix=".jsonl", dir=str(self.path.parent)
            )
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as fh:
                    for item in sorted(
                        self._records.values(),
                        key=lambda r: str(r.get("recorded_at", "")),
                        reverse=True,
                    ):
                        fh.write(json.dumps(item, ensure_ascii=False) + "\n")
                os.replace(tmp_name, self.path)
            except Exception:
                if os.path.exists(tmp_name):
                    os.unlink(tmp_name)
                raise
            return dict(record)


def query_clips(db_path: Path, limit: int | None = None) -> list[dict[str, object]]:
    conn = sqlite3.connect(str(db_path))
    try:
        sql = """
            SELECT ac.id, ac.file_path, ac.recorded_at,
                   GROUP_CONCAT(seg.text, ' | ') AS stored_text
            FROM audio_clips ac
            LEFT JOIN segments seg ON seg.clip_id = ac.id
            WHERE ac.pending_deletion = 0
            GROUP BY ac.id, ac.file_path, ac.recorded_at
            ORDER BY ac.recorded_at DESC
        """
        if limit is not None:
            rows = conn.execute(sql + " LIMIT ?", (limit,)).fetchall()
        else:
            rows = conn.execute(sql).fetchall()
    finally:
        conn.close()

    return [
        {
            "clip_id": r[0],
            "file_path": r[1],
            "recorded_at": r[2],
            "stored_text": r[3] or "",
        }
        for r in rows
    ]


def lookup_clip(db_path: Path, clip_id: str) -> dict[str, object] | None:
    conn = sqlite3.connect(str(db_path))
    try:
        row = conn.execute(
            """
            SELECT ac.id, ac.file_path, ac.recorded_at,
                   GROUP_CONCAT(seg.text, ' | ') AS stored_text
            FROM audio_clips ac
            LEFT JOIN segments seg ON seg.clip_id = ac.id
            WHERE ac.id = ? AND ac.pending_deletion = 0
            GROUP BY ac.id, ac.file_path, ac.recorded_at
            """,
            (clip_id,),
        ).fetchone()
    finally:
        conn.close()
    if row is None:
        return None
    return {
        "clip_id": row[0],
        "file_path": row[1],
        "recorded_at": row[2],
        "stored_text": row[3] or "",
    }


HTML_PAGE = """<!doctype html>
<html lang="ca">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>murmur — Revisió de Golden Set</title>
  <style>
    :root {
      color-scheme: light dark;
      --bg: #0f1115;
      --card: #181b22;
      --border: #2a2f3a;
      --text: #e8ecf1;
      --muted: #98a2b3;
      --good: #22c55e;
      --bad: #ef4444;
      --noise: #f59e0b;
      --accent: #3b82f6;
    }
    @media (prefers-color-scheme: light) {
      :root {
        --bg: #f6f7f9;
        --card: #ffffff;
        --border: #d8dee6;
        --text: #111827;
        --muted: #4b5563;
      }
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.45;
    }
    header {
      position: sticky;
      top: 0;
      z-index: 10;
      background: var(--card);
      border-bottom: 1px solid var(--border);
      padding: 12px 20px;
      display: flex;
      flex-wrap: wrap;
      gap: 12px;
      align-items: center;
      justify-content: space-between;
    }
    header h1 { margin: 0; font-size: 1.1rem; }
    .stats { font-size: 0.9rem; color: var(--muted); }
    .filters { display: flex; gap: 6px; flex-wrap: wrap; }
    .filters button {
      border: 1px solid var(--border);
      background: transparent;
      color: var(--text);
      padding: 6px 11px;
      border-radius: 6px;
      cursor: pointer;
      font-size: 0.85rem;
    }
    .filters button.active {
      background: var(--accent);
      border-color: var(--accent);
      color: #fff;
    }
    main {
      max-width: 920px;
      margin: 20px auto;
      padding: 0 16px 60px;
      display: flex;
      flex-direction: column;
      gap: 14px;
    }
    .card {
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 16px;
      display: flex;
      flex-direction: column;
      gap: 10px;
    }
    .card.verdict-good { border-left: 4px solid var(--good); }
    .card.verdict-bad { border-left: 4px solid var(--bad); }
    .card.verdict-noise { border-left: 4px solid var(--noise); }
    .meta {
      display: flex;
      flex-wrap: wrap;
      gap: 10px;
      font-size: 0.8rem;
      color: var(--muted);
      align-items: center;
    }
    .badge {
      padding: 2px 8px;
      border-radius: 999px;
      font-weight: 600;
      font-size: 0.75rem;
      text-transform: uppercase;
    }
    .badge.good { background: color-mix(in srgb, var(--good) 20%, transparent); color: var(--good); }
    .badge.bad { background: color-mix(in srgb, var(--bad) 20%, transparent); color: var(--bad); }
    .badge.noise { background: color-mix(in srgb, var(--noise) 20%, transparent); color: var(--noise); }
    audio { width: 100%; height: 38px; }
    .stored {
      background: color-mix(in srgb, var(--border) 35%, transparent);
      padding: 10px 12px;
      border-radius: 6px;
      font-size: 0.95rem;
      white-space: pre-wrap;
    }
    .stored-label {
      font-size: 0.75rem;
      color: var(--muted);
      text-transform: uppercase;
      letter-spacing: 0.04em;
      margin-bottom: 4px;
    }
    textarea {
      width: 100%;
      min-height: 68px;
      padding: 10px;
      border-radius: 6px;
      border: 1px solid var(--border);
      background: var(--bg);
      color: var(--text);
      font-family: inherit;
      font-size: 0.95rem;
      resize: vertical;
    }
    .controls {
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      align-items: center;
      justify-content: space-between;
    }
    .btn-group { display: flex; gap: 8px; flex-wrap: wrap; align-items: center; }
    button.action {
      border: 1px solid var(--border);
      background: transparent;
      color: var(--text);
      padding: 7px 12px;
      border-radius: 6px;
      cursor: pointer;
      font-size: 0.88rem;
      font-weight: 500;
    }
    button.action.good { border-color: var(--good); color: var(--good); }
    button.action.good:hover { background: var(--good); color: #0b110d; }
    button.action.bad { border-color: var(--bad); color: var(--bad); }
    button.action.bad:hover { background: var(--bad); color: #fff; }
    button.action.noise { border-color: var(--noise); color: var(--noise); }
    button.action.noise:hover { background: var(--noise); color: #111; }
    select {
      padding: 6px 8px;
      border-radius: 6px;
      border: 1px solid var(--border);
      background: var(--bg);
      color: var(--text);
      font-size: 0.85rem;
    }
    .saved-msg { font-size: 0.8rem; color: var(--good); min-width: 70px; }
    .empty { text-align: center; color: var(--muted); padding: 48px 16px; }
  </style>
</head>
<body>
  <header>
    <div>
      <h1>murmur — Golden Set Review</h1>
      <div class="stats" id="stats">Carregant clips...</div>
    </div>
    <div class="filters" id="filters">
      <button data-filter="pending" class="active">Pendents</button>
      <button data-filter="all">Tots</button>
      <button data-filter="good">Bones</button>
      <button data-filter="bad">Dolentes</button>
      <button data-filter="noise">Soroll</button>
    </div>
  </header>
  <main id="list"></main>

  <script>
    const BLIND_MODE = __BLIND_MODE__;
    if (BLIND_MODE) {
      document.querySelector("header h1").textContent = "murmur — Golden Set Review (Blind)";
    }
    let visibleClips = [];
    let summaryStats = { total: 0, good: 0, bad: 0, noise: 0, pending: 0 };
    let activeFilter = "pending";
    const drafts = new Map();

    async function loadClips() {
      const res = await fetch(`/api/clips?filter=${encodeURIComponent(activeFilter)}&limit=200`);
      const data = await res.json();
      visibleClips = data.clips || [];
      summaryStats = data.stats || summaryStats;
      render();
    }

    function updateStats() {
      const reviewed = summaryStats.good + summaryStats.bad + summaryStats.noise;
      document.getElementById("stats").textContent =
        `Revisats: ${reviewed}/${summaryStats.total}  (✓ ${summaryStats.good} bones · ✗ ${summaryStats.bad} dolentes · 🔇 ${summaryStats.noise} soroll · ${summaryStats.pending} pendents)`;
    }

    async function saveReview(clip, verdict, expectedText, expectedLang, condition, statusEl) {
      if (verdict !== "noise" && !expectedLang) {
        statusEl.textContent = "Selecciona idioma!";
        return;
      }
      if (BLIND_MODE && verdict !== "noise" && !expectedText) {
        statusEl.textContent = "Escriu el text!";
        return;
      }
      statusEl.textContent = "Desant...";
      const res = await fetch("/api/review", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          clip_id: clip.clip_id,
          verdict,
          expected_text: expectedText,
          expected_lang: expectedLang,
          condition,
        }),
      });
      if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        statusEl.textContent = err.error || "Error!";
        return;
      }
      clip.review = await res.json();
      drafts.delete(clip.clip_id);
      statusEl.textContent = "Desat ✓";
      setTimeout(() => loadClips(), 250);
    }

    function render() {
      updateStats();
      const list = document.getElementById("list");
      list.replaceChildren();
      if (visibleClips.length === 0) {
        const empty = document.createElement("div");
        empty.className = "empty";
        empty.textContent = "Cap clip en aquest filtre.";
        list.appendChild(empty);
        return;
      }

      for (const clip of visibleClips) {
        const card = document.createElement("section");
        card.className = "card" + (clip.review ? ` verdict-${clip.review.verdict}` : "");

        const meta = document.createElement("div");
        meta.className = "meta";
        const ts = document.createElement("span");
        ts.textContent = clip.recorded_at;
        meta.appendChild(ts);

        if (clip.audio) {
          const stats = document.createElement("span");
          const rms = clip.audio.rms === null ? "n/a" : clip.audio.rms.toFixed(4);
          const peak = clip.audio.peak === null ? "n/a" : clip.audio.peak.toFixed(4);
          stats.textContent = `${clip.audio.duration_s.toFixed(2)}s · rms=${rms} · peak=${peak}`;
          meta.appendChild(stats);
        }

        if (clip.review) {
          const badge = document.createElement("span");
          badge.className = `badge ${clip.review.verdict}`;
          badge.textContent = clip.review.verdict;
          meta.appendChild(badge);
        }
        card.appendChild(meta);

        const audio = document.createElement("audio");
        audio.controls = true;
        audio.preload = "none";
        audio.src = `/audio/${encodeURIComponent(clip.clip_id)}`;
        card.appendChild(audio);

        if (!BLIND_MODE) {
          const storedWrap = document.createElement("div");
          const storedLbl = document.createElement("div");
          storedLbl.className = "stored-label";
          storedLbl.textContent = "Transcripció actual (Whisper)";
          const storedBox = document.createElement("div");
          storedBox.className = "stored";
          storedBox.textContent = clip.stored_text || "<buit>";
          storedWrap.appendChild(storedLbl);
          storedWrap.appendChild(storedBox);
          card.appendChild(storedWrap);
        }

        const draft = drafts.get(clip.clip_id);
        const textarea = document.createElement("textarea");
        textarea.placeholder = BLIND_MODE
          ? "Escriu exactament el que escoltes..."
          : "Escriu aquí la transcripció correcta (si falla)...";
        textarea.value = draft?.text ?? (
          clip.review && (!BLIND_MODE || clip.review.blind)
            ? (clip.review.expected_text ?? "")
            : (BLIND_MODE ? "" : clip.stored_text)
        );
        card.appendChild(textarea);

        const controls = document.createElement("div");
        controls.className = "controls";

        const left = document.createElement("div");
        left.className = "btn-group";

        const langSelect = document.createElement("select");
        for (const [val, label] of [
          ["", "Idioma (obligatori)..."],
          ["ca", "Idioma: ca"],
          ["es", "Idioma: es"],
          ["en", "Idioma: en"],
          ["mixed", "Idioma: mixed"],
        ]) {
          const opt = document.createElement("option");
          opt.value = val;
          opt.textContent = label;
          langSelect.appendChild(opt);
        }
        const initialLang = draft?.lang ?? (clip.review?.expected_lang || "");
        langSelect.value = initialLang === "mix" ? "mixed" : (initialLang === "none" ? "" : initialLang);
        left.appendChild(langSelect);

        const condSelect = document.createElement("select");
        for (const [val, label] of [
          ["", "Condició (opcional)"],
          ["clean", "Condició: clean"],
          ["noisy", "Condició: noisy"],
          ["overlap", "Condició: overlap"],
        ]) {
          const opt = document.createElement("option");
          opt.value = val;
          opt.textContent = label;
          condSelect.appendChild(opt);
        }
        condSelect.value = draft?.condition ?? (clip.review?.condition || "");
        left.appendChild(condSelect);

        const saveDraft = () => drafts.set(clip.clip_id, {
          text: textarea.value,
          lang: langSelect.value,
          condition: condSelect.value,
        });
        textarea.addEventListener("input", saveDraft);
        langSelect.addEventListener("change", saveDraft);
        condSelect.addEventListener("change", saveDraft);

        const statusEl = document.createElement("span");
        statusEl.className = "saved-msg";
        left.appendChild(statusEl);

        const right = document.createElement("div");
        right.className = "btn-group";

        if (BLIND_MODE) {
          const btnSave = document.createElement("button");
          btnSave.className = "action good";
          btnSave.textContent = "✓ Desar transcripció";
          btnSave.onclick = () =>
            saveReview(clip, "good", textarea.value.trim(), langSelect.value, condSelect.value, statusEl);
          right.appendChild(btnSave);
        } else {
          const btnGood = document.createElement("button");
          btnGood.className = "action good";
          btnGood.textContent = "✓ Bona";
          btnGood.onclick = () =>
            saveReview(
              clip,
              "good",
              textarea.value.trim() || clip.stored_text,
              langSelect.value,
              condSelect.value,
              statusEl,
            );

          const btnBad = document.createElement("button");
          btnBad.className = "action bad";
          btnBad.textContent = "✗ Dolenta (desar correcció)";
          btnBad.onclick = () =>
            saveReview(clip, "bad", textarea.value.trim(), langSelect.value, condSelect.value, statusEl);

          right.appendChild(btnGood);
          right.appendChild(btnBad);
        }

        const btnNoise = document.createElement("button");
        btnNoise.className = "action noise";
        btnNoise.textContent = "🔇 Soroll";
        btnNoise.onclick = () => saveReview(clip, "noise", "", "none", condSelect.value, statusEl);

        right.appendChild(btnNoise);

        controls.appendChild(left);
        controls.appendChild(right);
        card.appendChild(controls);

        list.appendChild(card);
      }
    }

    document.getElementById("filters").addEventListener("click", (e) => {
      const btn = e.target.closest("button[data-filter]");
      if (!btn) return;
      activeFilter = btn.dataset.filter;
      for (const b of document.querySelectorAll("#filters button")) {
        b.classList.toggle("active", b === btn);
      }
      loadClips();
    });

    loadClips();
  </script>
</body>
</html>
"""


def parse_byte_range(range_header: str, total: int) -> tuple[int, int] | None:
    """Parses a single HTTP `bytes=` range spec per RFC 9110 (including suffix ranges)."""
    if total <= 0 or not range_header.startswith("bytes="):
        return None
    spec = range_header[len("bytes=") :].split(",")[0].strip()
    start_s, sep, end_s = spec.partition("-")
    if not sep:
        return None
    try:
        if not start_s:
            # Suffix range: `bytes=-N` -> last N bytes.
            suffix = int(end_s)
            if suffix <= 0:
                return None
            return (max(0, total - suffix), total - 1)
        start = int(start_s)
        end = int(end_s) if end_s else total - 1
    except ValueError:
        return None
    if start < 0 or start >= total or end < start:
        return None
    return (start, min(end, total - 1))


def make_handler(db_path: Path, golden: GoldenStore, base_dir: Path, port: int, blind: bool = False):
    allowed_hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
    allowed_origins = {f"http://127.0.0.1:{port}", f"http://localhost:{port}"}
    rendered_html = HTML_PAGE.replace("__BLIND_MODE__", "true" if blind else "false").encode("utf-8")

    class ReviewHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            return

        def _check_local_request(self, check_origin: bool = False) -> bool:
            host = (self.headers.get("Host") or "").strip().lower()
            if host not in allowed_hosts:
                self._send_json(HTTPStatus.FORBIDDEN, {"error": "forbidden host"})
                return False
            if check_origin:
                origin = (self.headers.get("Origin") or "").strip().lower()
                if origin and origin not in allowed_origins:
                    self._send_json(HTTPStatus.FORBIDDEN, {"error": "forbidden origin"})
                    return False
                sec_fetch = (self.headers.get("Sec-Fetch-Site") or "").strip().lower()
                if sec_fetch and sec_fetch not in {"same-origin", "none"}:
                    self._send_json(HTTPStatus.FORBIDDEN, {"error": "cross-site request blocked"})
                    return False
            return True

        def _send_json(self, status: int, payload: object) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if not self._check_local_request():
                return
            parsed = urlparse(self.path)
            if parsed.path == "/":
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(rendered_html)))
                self.end_headers()
                self.wfile.write(rendered_html)
                return

            if parsed.path == "/api/clips":
                qs = parse_qs(parsed.query)
                try:
                    limit = max(1, min(500, int(qs.get("limit", ["200"])[0])))
                except ValueError:
                    limit = 200
                filter_mode = qs.get("filter", ["all"])[0].strip().lower()
                reviews = golden.snapshot()
                clips = query_clips(db_path, limit=None)

                stats = {"total": 0, "good": 0, "bad": 0, "noise": 0, "pending": 0}
                enriched = []
                for clip in clips:
                    wav_path = Path(str(clip["file_path"]))
                    if not wav_path.is_absolute():
                        wav_path = base_dir / wav_path
                    if not wav_path.exists():
                        continue
                    review = reviews.get(str(clip["clip_id"]))
                    verdict = review.get("verdict") if review else None
                    stats["total"] += 1
                    if verdict in stats:
                        stats[verdict] += 1
                    else:
                        stats["pending"] += 1

                    matches = (
                        filter_mode == "all"
                        or (filter_mode == "pending" and review is None)
                        or (verdict == filter_mode)
                    )
                    if matches and len(enriched) < limit:
                        if blind:
                            clip["stored_text"] = ""
                            if review is not None:
                                review = {k: v for k, v in review.items() if k != "stored_text"}
                        clip["audio"] = wav_stats(wav_path)
                        clip["review"] = review
                        enriched.append(clip)
                self._send_json(HTTPStatus.OK, {"clips": enriched, "stats": stats})
                return

            if parsed.path.startswith("/audio/"):
                clip_id = unquote(parsed.path[len("/audio/") :])
                clip = lookup_clip(db_path, clip_id)
                if clip is None:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "clip not found"})
                    return
                wav_path = Path(str(clip["file_path"]))
                if not wav_path.is_absolute():
                    wav_path = base_dir / wav_path
                if not wav_path.exists():
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "audio file missing"})
                    return

                ext = wav_path.suffix.lower()
                audio_mime = (
                    "audio/ogg" if ext in {".opus", ".ogg"}
                    else "audio/mp4" if ext in {".m4a", ".mp4"}
                    else "audio/wav"
                )
                data = wav_path.read_bytes()
                total = len(data)
                range_header = self.headers.get("Range")
                if range_header and range_header.startswith("bytes="):
                    parsed_range = parse_byte_range(range_header, total)
                    if parsed_range is None:
                        self.send_error(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                        return
                    start, end = parsed_range
                    chunk = data[start : end + 1]
                    self.send_response(HTTPStatus.PARTIAL_CONTENT)
                    self.send_header("Content-Type", audio_mime)
                    self.send_header("Accept-Ranges", "bytes")
                    self.send_header("Content-Range", f"bytes {start}-{end}/{total}")
                    self.send_header("Content-Length", str(len(chunk)))
                    self.end_headers()
                    self.wfile.write(chunk)
                    return

                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", audio_mime)
                self.send_header("Accept-Ranges", "bytes")
                self.send_header("Content-Length", str(total))
                self.end_headers()
                self.wfile.write(data)
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": "not found"})

        def do_POST(self) -> None:
            if not self._check_local_request(check_origin=True):
                return
            parsed = urlparse(self.path)
            if parsed.path != "/api/review":
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "not found"})
                return

            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0 or length > 256 * 1024:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "invalid body size"})
                return
            try:
                payload = json.loads(self.rfile.read(length).decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "invalid JSON"})
                return

            clip_id = str(payload.get("clip_id", "")).strip()
            verdict = str(payload.get("verdict", "")).strip()
            expected_text = str(payload.get("expected_text", "")).strip()
            expected_lang = str(payload.get("expected_lang", "")).strip()
            condition = str(payload.get("condition", "") or "").strip()

            if verdict not in VALID_VERDICTS:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "invalid verdict"})
                return
            if condition not in VALID_CONDITIONS:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "invalid condition"})
                return
            if verdict == "noise":
                expected_lang = "none"
            else:
                if expected_lang not in REQUIRED_SPEECH_LANGS:
                    self._send_json(
                        HTTPStatus.BAD_REQUEST,
                        {"error": "expected_lang is required (ca, es, en, mixed)"},
                    )
                    return
                if blind and not expected_text:
                    self._send_json(
                        HTTPStatus.BAD_REQUEST,
                        {"error": "expected_text is required in blind mode"},
                    )
                    return

            clip = lookup_clip(db_path, clip_id)
            if clip is None:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "clip not found"})
                return

            record: dict[str, object] = {
                "clip_id": clip["clip_id"],
                "file_path": clip["file_path"],
                "recorded_at": clip["recorded_at"],
                "stored_text": clip["stored_text"],
                "verdict": verdict,
                "expected_text": expected_text,
                "expected_lang": expected_lang,
                "blind": blind,
                "updated_at": datetime.now(timezone.utc).isoformat(),
            }
            if condition:
                record["condition"] = condition

            saved = golden.upsert(record)
            resp_body = {k: v for k, v in saved.items() if k != "stored_text"} if blind else saved
            self._send_json(HTTPStatus.OK, resp_body)

    return ReviewHandler


def main() -> int:
    parser = argparse.ArgumentParser(description="Local web UI to review murmur clips and build a golden set.")
    parser.add_argument("--db", type=Path, default=Path("./data/murmur.db"), help="Path to murmur.db")
    parser.add_argument(
        "--golden",
        type=Path,
        default=Path("./data/golden_set.jsonl"),
        help="Output JSONL golden set path",
    )
    parser.add_argument("--port", type=int, default=8788, help="Local port on 127.0.0.1 (default: 8788)")
    parser.add_argument(
        "--blind",
        action="store_true",
        help="Hide stored/model transcripts so reviewers transcribe independently",
    )
    args = parser.parse_args()

    if not args.db.exists():
        print(f"error: database not found at {args.db}", file=sys.stderr)
        return 1

    golden = GoldenStore(args.golden)
    handler = make_handler(args.db.resolve(), golden, Path.cwd(), args.port, blind=args.blind)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), handler)
    mode = "blind" if args.blind else "review"
    print(f"murmur review UI ({mode}) listening on http://127.0.0.1:{args.port}")
    print(f"  db:     {args.db.resolve()}")
    print(f"  golden: {args.golden.resolve()}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
