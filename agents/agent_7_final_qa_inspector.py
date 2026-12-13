"""Agent 7 (Gatekeeper 2): ffprobe stream audit, loudness, silence and frame checks."""
from __future__ import annotations

import io
import json
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image

from schemas.models import VideoAudit
from utils import audio_dsp
from utils.common import BUILD, cfg, run, write_json


def grab(path: Path, at: float) -> np.ndarray:
    png = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{at:.3f}", "-i", str(path), "-frames:v", "1",
                          "-f", "image2pipe", "-c:v", "png", "-"], capture_output=True, check=True).stdout
    return np.asarray(Image.open(io.BytesIO(png)).convert("RGB"), dtype=np.float32)


def inspect(path: Path) -> VideoAudit:
    dur_conf = cfg("settings")["duration_s"]
    info = json.loads(run(["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", path]).stdout)
    video = next((s for s in info["streams"] if s["codec_type"] == "video"), {})
    audio = next((s for s in info["streams"] if s["codec_type"] == "audio"), {})
    duration = float(info["format"]["duration"])
    issues = []

    def expect(label, got, want):
        if got != want:
            issues.append(f"{label} is {got!r}, expected {want!r}")

    expect("video codec", video.get("codec_name"), "h264")
    expect("width", video.get("width"), 1080)
    expect("height", video.get("height"), 1920)
    expect("frame rate", video.get("r_frame_rate"), "60/1")
    expect("audio codec", audio.get("codec_name"), "aac")
    expect("sample rate", audio.get("sample_rate"), "48000")
    if not dur_conf["hard_min"] <= duration <= dur_conf["hard_max"]:
        issues.append(f"duration {duration:.2f}s outside {dur_conf['hard_min']}-{dur_conf['hard_max']}")
    lufs = None
    if audio:
        lufs = audio_dsp.integrated_lufs(path)
        if lufs is None or abs(lufs + 14) > 2:
            issues.append(f"integrated loudness {lufs} LUFS outside -14 +/- 2")
        gap = audio_dsp.longest_silence(path)
        if gap >= 1.1:
            issues.append(f"silence gap of {gap:.2f}s")
    if video:
        for fraction in (0.1, 0.3, 0.5, 0.7, 0.9):
            frame = grab(path, duration * fraction)
            stage = frame[500:1400]
            if frame.std() < 8 or frame.mean() < 8 or stage.std() < 8:
                issues.append(f"frame at {int(fraction * 100)}% looks blank or black")
    report = VideoAudit(passed=not issues, duration_s=duration, integrated_lufs=lufs, issues=issues)
    write_json(BUILD / "qa_video.json", report.model_dump())
    return report
