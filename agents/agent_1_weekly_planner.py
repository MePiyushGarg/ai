"""Agent 1: 7-day / 14-slot schedule with archive de-duplication."""
from __future__ import annotations

import re
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from schemas.models import PlannedTopic, PlannedTopics, ScheduledEpisode, WeeklyPlan  # noqa: E402
from utils.common import ARCHIVE_PATH, PLAN_PATH, cfg, log, utcnow, write_json  # noqa: E402
from utils.llm_client import generate_json  # noqa: E402

LOG = log("planner")
STOP = set("a an the to of in on for and or is are your you how why what with vs ya ka ki ke se me mein aur kaise kya "
           "20s money career skill skills trap traps future decision build stop first year years".split())


def archived_topics(path: Path = ARCHIVE_PATH) -> list[str]:
    if not path.exists():
        return []
    rows = [[c.strip() for c in line.strip().strip("|").split("|")] for line in path.read_text(encoding="utf-8").splitlines()
            if line.startswith("|")]
    return [r[2] for r in rows[2:] if len(r) > 2]


def keywords(text: str) -> set[str]:
    return {w.rstrip("s") for w in re.findall(r"[a-z0-9]+", text.lower()) if len(w) > 2 and w not in STOP}


def overlaps(topic: str, others: list[str], limit: float = 0.5) -> bool:
    a = keywords(topic)
    for other in others:
        b = keywords(other)
        if a and b and len(a & b) / min(len(a), len(b)) >= limit:
            return True
    return False


def plan_week(start: date | None = None) -> WeeklyPlan:
    settings = cfg("settings")
    start = start or utcnow().date()
    used = archived_topics()
    chosen: list[PlannedTopic] = []
    for _ in range(4):
        need = 14 - len(chosen)
        if need <= 0:
            break
        banned = "\n".join(f"- {t}" for t in used + [c.topic for c in chosen]) or "- (none yet)"
        result = generate_json(
            "You plan a Hinglish YouTube Shorts channel. Two ADULT brothers: Kabir (22) asks, Aarav (28) answers. "
            "Never mention school, minors or anyone under 18. No get-rich-quick or specific stock/crypto tips.",
            f"Propose {need + 4} new episode topics. Rotate evenly across these pillars: {', '.join(settings['pillars'])}.\n"
            "topic is a short English title; kabir_dilemma is a concrete adult problem; aarav_framework is 2-3 steps; "
            f"future_payoff covers 1-5 years.\nDo NOT overlap in meaning or keywords with:\n{banned}",
            PlannedTopics, temperature=0.95)
        for t in result.topics:
            if len(chosen) < 14 and not overlaps(t.topic, used + [c.topic for c in chosen]):
                chosen.append(t)
    if len(chosen) < 14:
        raise RuntimeError(f"only {len(chosen)} unique topics after 4 rounds")

    week = (start + timedelta(days=1)).isocalendar()  # a Sunday run plans the week that starts Monday
    episodes = []
    for i, topic in enumerate(chosen):
        day, slot = i // 2, settings["slots"][i % 2]
        d = start + timedelta(days=day)
        hh, mm = map(int, slot["publish_utc"].split(":"))
        publish = datetime(d.year, d.month, d.day, hh, mm, tzinfo=timezone.utc)
        episodes.append(ScheduledEpisode(
            episode_id=f"{week.year}-W{week.week:02d}-D{day + 1:02d}-S{slot['slot']}",
            date_ist=d.isoformat(), slot=slot["slot"], publish_at_utc=publish.strftime("%Y-%m-%dT%H:%M:%SZ"),
            **topic.model_dump()))
    plan = WeeklyPlan(generated_at_utc=utcnow().strftime("%Y-%m-%dT%H:%M:%SZ"), episodes=episodes)
    write_json(PLAN_PATH, plan.model_dump())
    LOG.info("wrote %d episodes to %s", len(episodes), PLAN_PATH)
    return plan


if __name__ == "__main__":
    plan_week()
