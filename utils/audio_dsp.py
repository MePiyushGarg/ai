"""PCM loading, RMS envelope for lip-sync, loudness normalisation and probes."""
from __future__ import annotations

import json
import re
import subprocess
import wave
from pathlib import Path

import numpy as np

from utils.common import cfg, run

SR = 48000


def write_wav(path: Path, samples: np.ndarray, sr: int = SR) -> None:
    """Write float samples (mono, or Nx2 stereo) as 16-bit PCM."""
    path.parent.mkdir(parents=True, exist_ok=True)
    data = (np.clip(samples, -1, 1) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1 if data.ndim == 1 else data.shape[1])
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(data.tobytes())


def read_mono(path: Path, sr: int = SR) -> np.ndarray:
    proc = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-ac", "1", "-ar", str(sr), "-f", "f32le", "-"],
                          capture_output=True, check=True)
    return np.frombuffer(proc.stdout, dtype=np.float32).copy()


def speech_bounds_ms(samples: np.ndarray, sr: int = SR, threshold: float = 0.01) -> tuple[int, int]:
    """First and last audible millisecond (used to trim TTS padding)."""
    loud = np.flatnonzero(np.abs(samples) > threshold)
    if loud.size == 0:
        raise RuntimeError("TTS returned silent audio")
    return int(loud[0] * 1000 / sr), int(loud[-1] * 1000 / sr) + 1


def rms_envelope(samples: np.ndarray, fps: int = 60, sr: int = SR) -> np.ndarray:
    hop = sr / fps
    n = int(np.ceil(len(samples) / hop))
    out = np.zeros(n)
    for i in range(n):
        seg = samples[int(i * hop):int((i + 1) * hop)]
        out[i] = float(np.sqrt(np.mean(seg ** 2))) if seg.size else 0.0
    return out


def mouth_frames(samples: np.ndarray, fps: int = 60) -> list[bool]:
    """RMS gate plus a syllable-rate flap so long vowels do not freeze the mouth open."""
    conf = cfg("editing_presets")["lipsync"]
    result, run_open, hold = [], 0, 0
    for level in rms_envelope(samples, fps):
        is_open = level > conf["rms_threshold"] and hold == 0
        hold = max(0, hold - 1)
        run_open = run_open + 1 if is_open else 0
        if run_open >= conf["max_open_frames"]:
            hold, run_open = conf["closed_frames"], 0
        result.append(bool(is_open))
    return result


def loudnorm(src: Path, dst: Path, target_lufs: float) -> None:
    """Two-pass linear loudnorm to 48 kHz mono. Linear mode leaves timing untouched."""
    base = f"loudnorm=I={target_lufs}:TP=-1.5:LRA=11"
    first = run(["ffmpeg", "-hide_banner", "-i", src, "-af", base + ":print_format=json", "-f", "null", "-"])
    m = json.loads(first.stderr[first.stderr.rindex("{"):first.stderr.rindex("}") + 1])
    flt = base
    if "inf" not in str(m["input_i"]):
        flt += (f":measured_I={m['input_i']}:measured_TP={m['input_tp']}:measured_LRA={m['input_lra']}"
                f":measured_thresh={m['input_thresh']}:offset={m['target_offset']}:linear=true")
    run(["ffmpeg", "-y", "-v", "error", "-i", src, "-af", flt, "-ar", SR, "-ac", "1", "-c:a", "pcm_s16le", dst])


def integrated_lufs(path: Path) -> float | None:
    err = run(["ffmpeg", "-hide_banner", "-nostats", "-i", path, "-vn", "-af", "ebur128", "-f", "null", "-"]).stderr
    found = re.findall(r"I:\s+(-?\d+(?:\.\d+)?) LUFS", err)
    return float(found[-1]) if found else None


def longest_silence(path: Path, noise_db: int = -45) -> float:
    err = run(["ffmpeg", "-hide_banner", "-nostats", "-i", path, "-vn", "-af",
               f"silencedetect=noise={noise_db}dB:d=0.3", "-f", "null", "-"]).stderr
    return max((float(x) for x in re.findall(r"silence_duration: (\d+(?:\.\d+)?)", err)), default=0.0)
