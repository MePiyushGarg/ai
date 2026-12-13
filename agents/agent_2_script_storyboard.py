"""Agent 2: pick the next scheduled episode and write its storyboard."""
from __future__ import annotations

import json

from schemas.models import EpisodeScript, ScheduledEpisode, WeeklyPlan
from utils.common import PLAN_PATH, utcnow
from utils.llm_client import generate_json

SYSTEM = """You write Hinglish (Roman script only, never Devanagari) dialogue for animated Shorts.
Cast: Kabir, adult younger brother, 22. Aarav, adult elder brother, 28. Natural spoken Indian Hinglish, not translated English.
Never use: school, bachcha, kid, teen (also not as the Hindi word for three: write "3"), class 10, class 12, minor.
No guaranteed-return claims and no specific stock or crypto picks. Illustrative numbers must be realistic and labelled as examples."""

STRUCTURE = """Write 9-11 beats, 115-145 words in total, every beat 8-22 words.
Beat 1: Kabir rushes in with the specific dilemma and asks Bhaiya how to solve it / which decision helps his future.
Beats 2-3: Kabir suggests a common short-sighted shortcut; Aarav interrupts (emotion serious_warning) and explains the hidden trap.
Beats 4-8: Aarav gives a concrete 2 or 3 step framework with real numbers or examples and the 1-3 year payoff. Kabir may react briefly.
Final beats: Kabir locks in the decision (confident_smile). The LAST line must flow grammatically into Beat 1's first line (seamless loop).
First and last beat speaker MUST be kabir.
scene_bg_prompt: English, a room or place with NO people. Reuse the exact same string across beats; use only 2-4 unique scenes.
highlight_keywords: 1-3 words copied from that beat's text. title_hooks: 3 titles under 80 characters. tags: 8-15."""


def load_plan() -> WeeklyPlan:
    return WeeklyPlan.model_validate(json.loads(PLAN_PATH.read_text(encoding="utf-8")))


def pick_episode(plan: WeeklyPlan, episode_id: str | None = None) -> ScheduledEpisode | None:
    if episode_id:
        return next((e for e in plan.episodes if e.episode_id == episode_id), None)
    pending = [e for e in plan.episodes if e.status == "scheduled"]
    # Skip slots that were missed, so one failed run does not push every later upload off schedule.
    now = utcnow().strftime("%Y-%m-%dT%H:%M:%SZ")
    upcoming = [e for e in pending if e.publish_at_utc > now]
    return min(upcoming or pending, key=lambda e: e.publish_at_utc, default=None)


def write_script(episode: ScheduledEpisode, feedback: str = "") -> EpisodeScript:
    prompt = (f"episode_id: {episode.episode_id}\ncategory: {episode.category}\ntopic: {episode.topic}\n"
              f"dilemma: {episode.kabir_dilemma}\nframework: {episode.aarav_framework}\n"
              f"payoff: {episode.future_payoff}\n\n{STRUCTURE}")
    if feedback:
        prompt += f"\n\nThe previous draft was REJECTED. Fix all of this:\n{feedback}"
    script = generate_json(SYSTEM, prompt, EpisodeScript, temperature=0.85)
    script.episode_id = episode.episode_id
    return script
