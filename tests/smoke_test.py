"""Offline end-to-end render: fixture script, tone 'voices', vector characters. No API keys needed.

    python tests/smoke_test.py
Note: writes placeholder sprites into assets/characters and removes them afterwards.
"""
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ["TTS_PROVIDER"] = "offline_test"

import bootstrap_assets  # noqa: E402
from agents import agent_3_critic_qa as critic  # noqa: E402
from agents import agent_4_voice_director as voice  # noqa: E402
from agents import agent_5_art_director as art  # noqa: E402
from agents import agent_6_studio_editor as editor  # noqa: E402
from agents import agent_7_final_qa_inspector as inspector  # noqa: E402
from schemas.models import EpisodeScript  # noqa: E402

LINES = [
    ("kabir", "worried", "punch_in_cut", "Bhaiya, salary aate hi khatam ho jaati hai, isko solve kaise karun main?"),
    ("kabir", "confused", "zoom_in_smooth", "Soch raha hoon credit card le loon, poora mahina aaram se nikal jayega na."),
    ("aarav", "serious_warning", "shake_emphasis", "Ruk ja Kabir, yahi asli trap hai, udhaar se problem sirf agle mahine shift hoti hai."),
    ("aarav", "calm_explaining", "two_shot_wide", "Pehla step, salary aate hi bees percent automatically alag savings account mein bhej de."),
    ("kabir", "confused", "zoom_out_smooth", "Par bhaiya, sirf bees percent se sach mein koi fark padega kya?"),
    ("aarav", "calm_explaining", "zoom_in_smooth", "Example le, chalis hazaar salary par aath hazaar, saal bhar mein chhiyanve hazaar ban jaate hain."),
    ("aarav", "calm_explaining", "punch_in_cut", "Doosra step, pehle chhe mahine ka emergency fund bana, uske baad hi investing start kar."),
    ("aarav", "confident_smile", "zoom_in_smooth", "Do-3 saal baad tere paas cushion hoga, aur job badalne ki himmat bhi aayegi."),
    ("kabir", "confident_smile", "two_shot_wide", "Done bhaiya, aaj hi auto transfer lagata hoon, warna phir wahi sawal poochunga ki"),
]


def fixture() -> EpisodeScript:
    scenes = ["cozy study room with desk lamp at night", "bright living room balcony in morning"]
    sfx = ["whoosh", "pop", "tension_hit", "insight_ding", "none", "pop", "insight_ding", "none", "whoosh"]
    beats = [dict(beat_index=i, speaker=s, emotion=e, camera_motion=c, hinglish_text=text, sfx_trigger=sfx[i],
                  sfx_timing="start", scene_bg_prompt=scenes[0 if i < 3 or i > 6 else 1],
                  highlight_keywords=[text.split()[1]]) for i, (s, e, c, text) in enumerate(LINES)]
    return EpisodeScript(episode_id="2026-W51-D01-S1", title_hooks=["Salary khatam? 2 step fix"],
                         description="Smoke test", tags=["money"], beats=beats)


def main() -> int:
    char_dir = art.CHAR_DIR
    had_real = any(char_dir.glob("*.png"))
    backup = ROOT / "build_chars_backup"
    if had_real:
        shutil.move(char_dir, backup)
    try:
        bootstrap_assets.main(placeholder=True)
        script = fixture()
        issues, words = critic.deterministic_checks(script)
        print("script checks:", words, "words,", issues or "ok")
        timeline = voice.build_timeline(script)
        video = editor.render(timeline, art.backgrounds(timeline, placeholder=True))
        report = inspector.inspect(video)
        print(report.model_dump_json(indent=2))
        return 0 if report.passed else 1
    finally:
        shutil.rmtree(char_dir, ignore_errors=True)
        if had_real:
            shutil.move(backup, char_dir)
        else:
            char_dir.mkdir(parents=True)


if __name__ == "__main__":
    sys.exit(main())
