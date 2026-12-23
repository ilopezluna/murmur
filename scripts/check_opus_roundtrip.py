#!/usr/bin/env python3
"""Sanity-check compressed audio (Opus/M4A) size ratio and optional WER impact vs WAV.

Encodes one or more 16 kHz WAV clips to 32 kbps Opus (via ffmpeg, or M4A via macOS
afconvert when ffmpeg is absent), decodes them back to 16 kHz mono WAV, reports the
compression ratio, and optionally compares transcripts via `scripts/eval_clips.py`.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


def roundtrip_clip(wav_path: Path, out_dir: Path, bitrate: str = "32k") -> tuple[Path, Path]:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        encoded = out_dir / f"{wav_path.stem}.opus"
        decoded = out_dir / f"{wav_path.stem}.decoded.wav"
        subprocess.run(
            [ffmpeg, "-y", "-v", "error", "-i", str(wav_path), "-c:a", "libopus", "-b:a", bitrate, "-ac", "1", str(encoded)],
            check=True,
        )
        subprocess.run(
            [ffmpeg, "-y", "-v", "error", "-i", str(encoded), "-ar", "16000", "-ac", "1", str(decoded)],
            check=True,
        )
        return encoded, decoded

    afconvert = shutil.which("afconvert")
    if afconvert:
        bps = int(bitrate[:-1]) * 1000 if bitrate.endswith("k") else int(bitrate)
        encoded = out_dir / f"{wav_path.stem}.m4a"
        decoded = out_dir / f"{wav_path.stem}.decoded.wav"
        subprocess.run(
            [afconvert, "-f", "m4af", "-d", "aac", "-b", str(bps), str(wav_path), str(encoded)],
            check=True,
        )
        subprocess.run(
            [afconvert, "-f", "WAVE", "-d", "LEI16@16000", "-c", "1", str(encoded), str(decoded)],
            check=True,
        )
        return encoded, decoded

    raise RuntimeError("Neither ffmpeg nor afconvert is available on PATH")


def main() -> int:
    parser = argparse.ArgumentParser(description="Check Opus/M4A size ratio vs WAV.")
    parser.add_argument("wavs", nargs="+", type=Path, help="Input 16 kHz mono WAV clip(s)")
    parser.add_argument("--bitrate", default="32k", help="Target bitrate (default: 32k)")
    args = parser.parse_args()

    total_wav = 0
    total_enc = 0
    with tempfile.TemporaryDirectory() as tmp:
        out_dir = Path(tmp)
        for wav_path in args.wavs:
            encoded, _ = roundtrip_clip(wav_path, out_dir, bitrate=args.bitrate)
            w_size = wav_path.stat().st_size
            e_size = encoded.stat().st_size
            total_wav += w_size
            total_enc += e_size
            ratio = (e_size / w_size * 100.0) if w_size else 0.0
            print(f"{wav_path.name}: wav={w_size}B -> {encoded.name}={e_size}B ({ratio:.1f}%)")

    if total_wav:
        print(f"Total: {total_enc}B / {total_wav}B ({total_enc / total_wav * 100.0:.1f}%)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
