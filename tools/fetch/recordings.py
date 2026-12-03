"""Download a recording's audio from YouTube and transcribe it to MIDI with Transkun.

Audio and MIDI stay in data/_cache/ and are never committed.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

UTF8_ENV = dict(os.environ, PYTHONUTF8="1")      # child Pythons write UTF-8 even on a Windows console


def video_id(url: str) -> str:
    return url.split("v=")[-1].split("&")[0]


def ffmpeg_exe() -> str:
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError as e:
        raise RuntimeError("ffmpeg not found: install it or `pip install imageio-ffmpeg`") from e


def fetch_audio(url: str, cache: Path) -> tuple:
    """Return (wav path, info dict). Downloads the best audio stream once."""
    cache.mkdir(parents=True, exist_ok=True)
    vid = video_id(url)
    wav, info_path = cache / f"{vid}.wav", cache / f"{vid}.json"
    if wav.exists() and info_path.exists():
        return wav, json.loads(info_path.read_text(encoding="utf-8"))
    cmd = [sys.executable, "-m", "yt_dlp", "--no-warnings", "--no-playlist", "-f", "bestaudio/best",
           "-o", str(cache / f"{vid}.src.%(ext)s"), "--print-json", "--no-simulate", url]
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", env=UTF8_ENV)
    if proc.returncode != 0:
        errors = [ln for ln in proc.stderr.replace("\r", " ").split("\n") if ln.startswith("ERROR")]
        raise RuntimeError(f"yt-dlp: {(errors[-1] if errors else proc.stderr.strip()[-300:])[:300]}")
    meta = json.loads(proc.stdout.strip().splitlines()[-1])
    src = next(cache.glob(f"{vid}.src.*"))
    conv = subprocess.run([ffmpeg_exe(), "-loglevel", "error", "-y", "-i", str(src), "-ac", "1", "-ar", "44100",
                           str(wav)], capture_output=True, text=True, encoding="utf-8", errors="replace")
    if conv.returncode != 0 or not wav.exists():
        raise RuntimeError(f"ffmpeg failed for {src}: {conv.stderr.strip()[-300:]}")
    src.unlink()
    info = dict(url=url, title=meta.get("title"), uploader=meta.get("uploader"), channel=meta.get("channel"),
                duration_s=meta.get("duration"), license=meta.get("license") or "not stated (standard YouTube licence)",
                upload_date=meta.get("upload_date"))
    info_path.write_text(json.dumps(info, indent=1, ensure_ascii=False), encoding="utf-8")
    return wav, info


def pick_device(device: str = "auto") -> str:
    if device != "auto":
        return device
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


def transkun_version() -> str:
    try:
        from importlib.metadata import version
        return version("transkun")
    except Exception:
        return "unknown"


def transcribe(wav: Path, midi: Path, device: str = "auto") -> Path:
    if midi.exists() and midi.stat().st_size > 0:
        return midi
    midi.parent.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, "-m", "transkun.transcribe", str(wav), str(midi), "--device", pick_device(device)]
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", env=UTF8_ENV)
    if proc.returncode != 0 or not midi.exists():
        raise RuntimeError(f"Transkun failed on {wav}: {proc.stderr.strip()[-400:]}")
    return midi
