"""Agent 3 (Gatekeeper 1): deterministic checks plus an LLM critic. Fails closed."""
from __future__ import annotations

import re

from schemas.models import EpisodeScript, LLMCritique, QAReport
from utils.common import cfg
from utils.llm_client import generate_json

# "bacha" alone is deliberately not matched: "paisa bacha" means money saved.
MINOR = re.compile(r"\b(school\w*|bach+ch[aeo]\w*|bachpan|kids?|teen(s|ager\w*|age)?|minors?|underage|"
                   r"class\s*(10|12|ten|twelve|x|xii)|(10|12)th\s+(class|standard|board\w*))\b", re.I)
ASKS = re.compile(r"\b(kaise|kya|kaun\s?sa|kaunsa|karun|karu|solve|decision|help|batao|bataiye)\b", re.I)
STEPS = re.compile(r"(\b(step|pehla|pehle|doosra|dusra|teesra|first|second|third|phir|then|rule)\b|\d)", re.I)


def deterministic_checks(script: EpisodeScript) -> tuple[list[str], int]:
    conf = cfg("settings")["word_count"]
    issues = []
    everything = " ".join([b.hinglish_text + " " + b.scene_bg_prompt for b in script.beats]
                          + script.title_hooks + script.tags + [script.description])
    hits = sorted({m.group(0).lower() for m in MINOR.finditer(everything)})
    if hits:
        issues.append(f"Adult-only check failed, remove these words (write '3' instead of 'teen'): {hits}")
    words = sum(len(b.hinglish_text.split()) for b in script.beats)
    if not conf["min"] <= words <= conf["max"]:
        issues.append(f"Total word count {words} is outside {conf['min']}-{conf['max']}")
    if not ASKS.search(script.beats[0].hinglish_text):
        issues.append("Beat 1 must have Kabir asking for a solution or decision")
    if not any(b.speaker == "aarav" and STEPS.search(b.hinglish_text) for b in script.beats):
        issues.append("Aarav must give concrete numbered steps or examples")
    return issues, words


def review(script: EpisodeScript) -> QAReport:
    issues, words = deterministic_checks(script)
    threshold = cfg("settings")["min_qa_score"]
    critique = generate_json(
        "You are a harsh YouTube Shorts editor. Score honestly; 8.5+ means genuinely publishable.",
        "Score 1-10 on hook strength, retention, natural Hinglish, usefulness and seamless loop. premise_ok: Kabir asks for "
        "help and Aarav gives concrete steps without preaching. adults_only_ok: both read clearly as adults (22 and 28). "
        "feedback: specific fixes.\n\n" + script.model_dump_json(),
        LLMCritique, temperature=0.2)
    if not critique.premise_ok:
        issues.append("Premise check failed")
    if not critique.adults_only_ok:
        issues.append("Critic judged the script not clearly adult-only")
    if critique.score < threshold:
        issues.append(f"Score {critique.score} is below {threshold}")
    return QAReport(passed=not issues, score=critique.score, word_count=words, issues=issues,
                    feedback="\n".join(issues + [critique.feedback]))
