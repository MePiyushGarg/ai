"""Pydantic v2 data contracts shared by all eight agents."""
from __future__ import annotations

import re
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

Speaker = Literal["kabir", "aarav"]
Emotion = Literal["worried", "confused", "calm_explaining", "serious_warning", "confident_smile"]
Camera = Literal["zoom_in_smooth", "zoom_out_smooth", "punch_in_cut", "shake_emphasis", "two_shot_wide"]
Sfx = Literal["whoosh", "pop", "tension_hit", "insight_ding", "none"]
SfxTiming = Literal["start", "emphasis_word", "end"]
Status = Literal["scheduled", "rendering", "published", "failed"]

DEVANAGARI = re.compile(r"[\u0900-\u097F]")


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class ScheduledEpisode(Strict):
    episode_id: str = Field(pattern=r"^\d{4}-W\d{2}-D0[1-7]-S[12]$")
    date_ist: str
    slot: Literal[1, 2]
    publish_at_utc: str
    category: str
    topic: str
    kabir_dilemma: str
    aarav_framework: str
    future_payoff: str
    status: Status = "scheduled"
    youtube_video_id: Optional[str] = None


class WeeklyPlan(Strict):
    generated_at_utc: str
    episodes: list[ScheduledEpisode]


class DialogueBeat(Strict):
    beat_index: int = Field(ge=0)
    speaker: Speaker
    hinglish_text: str
    emotion: Emotion
    camera_motion: Camera
    sfx_trigger: Sfx
    sfx_timing: SfxTiming
    scene_bg_prompt: str = Field(min_length=10)
    highlight_keywords: list[str]

    @field_validator("hinglish_text")
    @classmethod
    def check_words(cls, v: str) -> str:
        if DEVANAGARI.search(v):
            raise ValueError("hinglish_text must be Roman script, not Devanagari")
        n = len(v.split())
        if not 8 <= n <= 22:
            raise ValueError(f"hinglish_text must have 8-22 words, got {n}: {v!r}")
        return v


class EpisodeScript(Strict):
    episode_id: str
    title_hooks: list[str] = Field(min_length=1)
    description: str
    tags: list[str]
    beats: list[DialogueBeat] = Field(min_length=8, max_length=12)

    @model_validator(mode="after")
    def check_loop(self) -> "EpisodeScript":
        if self.beats[0].speaker != "kabir" or self.beats[-1].speaker != "kabir":
            raise ValueError("first and last beat must both be spoken by kabir")
        for i, beat in enumerate(self.beats):
            beat.beat_index = i
        return self


class WordTiming(Strict):
    word: str
    start_ms: int = Field(ge=0)
    end_ms: int = Field(ge=0)


class TimedBeat(DialogueBeat):
    """start_ms/end_ms/word_timings are absolute positions on the episode timeline."""
    audio_path: str
    start_ms: int = Field(ge=0)
    end_ms: int
    duration_ms: int = Field(gt=0)
    word_timings: list[WordTiming]
    mouth_open_frames: list[bool]


class Timeline(Strict):
    episode_id: str
    fps: int = 60
    total_ms: int
    tts_provider: str
    voice_track: str
    beats: list[TimedBeat]


class QAReport(Strict):
    passed: bool
    score: float
    word_count: int
    issues: list[str]
    feedback: str = ""


class LLMCritique(BaseModel):
    score: float = Field(ge=1, le=10)
    premise_ok: bool
    adults_only_ok: bool
    feedback: str


class PlannedTopic(BaseModel):
    category: str
    topic: str
    kabir_dilemma: str
    aarav_framework: str
    future_payoff: str


class PlannedTopics(BaseModel):
    topics: list[PlannedTopic]


class VideoAudit(Strict):
    passed: bool
    duration_s: float
    integrated_lufs: Optional[float]
    issues: list[str]


class PublishResult(Strict):
    video_id: str
    url: str
    publish_at_utc: str
    captions_uploaded: bool
