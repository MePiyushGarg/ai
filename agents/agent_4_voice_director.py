"""Agent 4: audio-first engine. TTS -> loudness -> word timings -> timeline.json.

One TTS provider voices the whole episode so both voices stay consistent.
If any line fails, the episode is redone with the next provider.
"""
from __future__ import annotations

import asyncio
import base64
import os
import re
from pathlib import Path

import numpy as np

from schemas.models import EpisodeScript, TimedBeat, Timeline, WordTiming
from utils import audio_dsp
from utils.common import BUILD, cfg, log, run, write_json
from utils.llm_client import post_with_backoff

LOG = log("voice")
Words = list[tuple[str, int, int]]


def tts_elevenlabs(speaker: str, text: str, out: Path) -> Words:
    c = cfg("characters")[speaker]["tts"]["elevenlabs"]
    voice = os.getenv(c["voice_env"]) or c["default_voice_id"]
    data = post_with_backoff(
        f"https://api.elevenlabs.io/v1/text-to-speech/{voice}/with-timestamps?output_format=mp3_44100_128",
        headers={"xi-api-key": os.environ["ELEVENLABS_API_KEY"]},
        json={"text": text, "model_id": c["model_id"], "voice_settings": c["voice_settings"]}).json()
    out.write_bytes(base64.b64decode(data["audio_base64"]))
    al = data["alignment"]
    chars = "".join(al["characters"])
    return [(m.group(0), int(al["character_start_times_seconds"][m.start()] * 1000),
             int(al["character_end_times_seconds"][m.end() - 1] * 1000)) for m in re.finditer(r"\S+", chars)]


def tts_sarvam(speaker: str, text: str, out: Path) -> Words:
    c = cfg("characters")[speaker]["tts"]["sarvam"]
    data = post_with_backoff(
        "https://api.sarvam.ai/text-to-speech",
        headers={"api-subscription-key": os.environ["SARVAM_API_KEY"]},
        json={"text": text, "language_code": "hi-IN", "speaker": c["speaker"], "model": c["model"],
              "pace": c["pace"], "speech_sample_rate": 48000}).json()
    out.write_bytes(base64.b64decode(data["audios"][0]))
    return []


def tts_edge(speaker: str, text: str, out: Path) -> Words:
    import edge_tts
    c = cfg("characters")[speaker]["tts"]["edge"]

    async def go() -> Words:
        words: Words = []
        comm = edge_tts.Communicate(text, c["voice"], rate=c["rate"], pitch=c["pitch"], boundary="WordBoundary")
        with out.open("wb") as fh:
            async for chunk in comm.stream():
                if chunk["type"] == "audio":
                    fh.write(chunk["data"])
                elif chunk["type"] == "WordBoundary":  # offsets are in 100 ns ticks
                    words.append((chunk["text"], chunk["offset"] // 10000,
                                  (chunk["offset"] + chunk["duration"]) // 10000))
        return words

    last: Exception | None = None
    for _ in range(3):
        try:
            return asyncio.run(go())
        except Exception as exc:  # network service, retry
            last = exc
    raise RuntimeError(f"edge-tts failed: {last}")


def tts_offline_test(speaker: str, text: str, out: Path) -> Words:
    """Tone bursts, one per word. Only for tests/smoke_test.py; never publishable."""
    base, parts, words, t = (150 if speaker == "aarav" else 210), [], [], 0
    for w in text.split():
        dur = 0.13 + 0.028 * min(len(w), 9)
        x = np.arange(int(dur * audio_dsp.SR)) / audio_dsp.SR
        tone = 0.25 * np.sin(2 * np.pi * base * x) * np.sin(np.pi * x / dur) ** 0.4
        parts += [tone, np.zeros(int(0.06 * audio_dsp.SR))]
        words.append((w, t, t + int(dur * 1000)))
        t += int(dur * 1000) + 60
    audio_dsp.write_wav(out, np.concatenate(parts))
    return words


PROVIDERS = {"elevenlabs": (tts_elevenlabs, "ELEVENLABS_API_KEY"), "sarvam": (tts_sarvam, "SARVAM_API_KEY"),
             "edge": (tts_edge, None), "offline_test": (tts_offline_test, None)}


def provider_order() -> list[str]:
    pinned = os.getenv("TTS_PROVIDER", "").strip()
    if pinned:
        return [pinned]
    return [p for p in ("elevenlabs", "sarvam", "edge") if not PROVIDERS[p][1] or os.getenv(PROVIDERS[p][1])]


_whisper = None


def whisper_words(path: Path, text: str) -> Words:
    global _whisper
    from faster_whisper import WhisperModel
    _whisper = _whisper or WhisperModel(cfg("settings")["models"]["whisper"], device="cpu", compute_type="int8")
    segments, _ = _whisper.transcribe(str(path), language="hi", word_timestamps=True, initial_prompt=text)
    return [(w.word.strip(), int(w.start * 1000), int(w.end * 1000)) for s in segments for w in (s.words or [])]


def align(tokens: list[str], heard: Words, start: int, end: int) -> Words:
    """Map known script tokens onto timed words. Text may differ (Devanagari, merges), so we
    interpolate along cumulative character length, which keeps order and never drops a token."""
    weights = np.cumsum([0] + [max(len(re.sub(r"\W", "", t)), 1) for t in tokens]).astype(float)
    pos = weights / weights[-1]
    if heard:
        h = np.cumsum([0] + [max(len(w[0]), 1) for w in heard]).astype(float)
        h /= h[-1]
        times = [heard[0][1]] + [w[2] for w in heard]
        marks = np.interp(pos, h, times)
    else:
        marks = start + pos * (end - start)
    return [(tok, int(marks[i]), int(max(marks[i + 1], marks[i] + 40))) for i, tok in enumerate(tokens)]


def synth_line(provider: str, beat, out_dir: Path) -> tuple[Path, Words, np.ndarray]:
    raw = out_dir / f"raw_{beat.beat_index:02d}.{'mp3' if provider in ('edge', 'elevenlabs') else 'wav'}"
    native = PROVIDERS[provider][0](beat.speaker, beat.hinglish_text, raw)
    norm = out_dir / f"norm_{beat.beat_index:02d}.wav"
    audio_dsp.loudnorm(raw, norm, cfg("editing_presets")["audio"]["voice_lufs"])
    samples = audio_dsp.read_mono(norm)
    lead, tail = audio_dsp.speech_bounds_ms(samples)
    lead, tail = max(0, lead - 20), min(int(len(samples) / 48), tail + 40)
    tokens = beat.hinglish_text.split()
    if len(native) != len(tokens):
        heard = native
        if not heard:
            try:
                heard = whisper_words(norm, beat.hinglish_text)
            except Exception as exc:
                LOG.warning("whisper alignment unavailable (%s); using proportional timing", exc)
        native = align(tokens, heard, lead, tail)
    else:
        native = [(tok, w[1], w[2]) for tok, w in zip(tokens, native)]
    samples = samples[lead * 48: tail * 48]
    words = [(w, max(0, s - lead), max(1, min(e, tail) - lead)) for w, s, e in native]
    final = out_dir / f"beat_{beat.beat_index:02d}.wav"
    audio_dsp.write_wav(final, samples)
    return final, words, samples


def retime(lines: list, factor: float) -> list:
    out = []
    for path, words, _ in lines:
        dst = path.with_name(path.stem + "_t.wav")
        run(["ffmpeg", "-y", "-v", "error", "-i", path, "-af", f"atempo={factor:.4f}", "-ar", "48000", dst])
        out.append((dst, [(w, int(s / factor), int(e / factor)) for w, s, e in words], audio_dsp.read_mono(dst)))
    return out


def build_timeline(script: EpisodeScript) -> Timeline:
    audio = cfg("editing_presets")["audio"]
    out_dir = BUILD / "audio"
    out_dir.mkdir(parents=True, exist_ok=True)
    errors = []
    for provider in provider_order():
        try:
            lines = [synth_line(provider, b, out_dir) for b in script.beats]
            break
        except Exception as exc:
            LOG.warning("TTS provider %s failed: %s", provider, exc)
            errors.append(f"{provider}: {exc}")
    else:
        raise RuntimeError("no TTS provider worked: " + " | ".join(errors))

    def gap(i: int) -> int:
        prev, cur = script.beats[i - 1], script.beats[i]
        if cur.speaker == prev.speaker:
            return audio["speaker_pause_ms"] // 2
        if cur.emotion == "serious_warning":  # interrupt: J-cut overlap
            return -audio["interrupt_overlap_ms"]
        return audio["speaker_pause_ms"]

    gaps = sum(gap(i) for i in range(1, len(lines)))
    speech = sum(len(s) / 48 for _, _, s in lines)
    dur = cfg("settings")["duration_s"]
    total_s = (speech + gaps) / 1000 + 0.35
    if not dur["target_min"] <= total_s <= dur["target_max"]:
        goal = dur["target_min"] + 1 if total_s < dur["target_min"] else dur["target_max"] - 1
        factor = float(np.clip(speech / 1000 / max(goal - gaps / 1000 - 0.35, 1), 0.88, 1.18))
        LOG.info("episode is %.1fs; retiming speech by %.3f", total_s, factor)
        lines = retime(lines, factor)

    beats, cursor, placed = [], 0, []
    for i, (beat, (path, words, samples)) in enumerate(zip(script.beats, lines)):
        start = max(0, cursor + gap(i)) if i else 0
        length = int(len(samples) / 48)
        cursor = start + length
        placed.append((start, samples))
        beats.append(TimedBeat(
            **beat.model_dump(), audio_path=str(path), start_ms=start, end_ms=cursor, duration_ms=length,
            word_timings=[WordTiming(word=w, start_ms=start + s, end_ms=start + e) for w, s, e in words],
            mouth_open_frames=audio_dsp.mouth_frames(samples)))
    total_ms = cursor + 350
    track = np.zeros(total_ms * 48 + 48, dtype=np.float32)
    for start, samples in placed:
        track[start * 48: start * 48 + len(samples)] += samples
    voice = BUILD / "voice.wav"
    audio_dsp.write_wav(voice, track[: total_ms * 48])
    timeline = Timeline(episode_id=script.episode_id, total_ms=total_ms, tts_provider=provider,
                        voice_track=str(voice), beats=beats)
    write_json(BUILD / "timeline.json", timeline.model_dump())
    return timeline
