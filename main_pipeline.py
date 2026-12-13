"""Orchestrates agents 2 -> 8 with persisted state and retry loops."""
from __future__ import annotations

import argparse
import shutil
import sys

import bootstrap_assets
from agents import agent_2_script_storyboard as writer
from agents import agent_3_critic_qa as critic
from agents import agent_4_voice_director as voice
from agents import agent_5_art_director as art
from agents import agent_6_studio_editor as editor
from agents import agent_7_final_qa_inspector as inspector
from agents import agent_8_youtube_publisher as publisher
from schemas.models import EpisodeScript
from utils.common import ASSETS, BUILD, cfg, log, write_json

LOG = log("pipeline")


def approved_script(episode) -> EpisodeScript:
    feedback = ""
    for attempt in range(cfg("settings")["retries"]["script_regenerations"] + 1):
        script = writer.write_script(episode, feedback)
        report = critic.review(script)
        write_json(BUILD / "script.json", script.model_dump())
        write_json(BUILD / "qa_script.json", report.model_dump())
        if report.passed:
            return script
        LOG.warning("draft %d rejected (score %.1f): %s", attempt + 1, report.score, report.issues)
        feedback = report.feedback
    raise RuntimeError("script failed QA after all regeneration attempts")


def check_publish_env() -> None:
    import os
    missing = [k for k in ("YOUTUBE_CLIENT_ID", "YOUTUBE_CLIENT_SECRET", "YOUTUBE_REFRESH_TOKEN") if not os.getenv(k)]
    if missing:
        raise SystemExit(f"missing secrets: {', '.join(missing)} (use --dry-run to render without uploading)")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="render but do not upload")
    ap.add_argument("--episode-id", help="render a specific episode")
    args = ap.parse_args()
    if not args.dry_run:
        check_publish_env()

    plan = writer.load_plan()
    episode = writer.pick_episode(plan, args.episode_id)
    if episode is None:
        LOG.info("nothing scheduled; run agents/agent_1_weekly_planner.py")
        return 0
    if episode.status == "published" and not args.dry_run:
        LOG.info("%s is already published", episode.episode_id)
        return 0

    shutil.rmtree(BUILD, ignore_errors=True)
    BUILD.mkdir()
    if not (ASSETS / "music" / "lofi_loop.wav").exists():
        bootstrap_assets.main()
    else:
        art.ensure_sprites()
    if art.placeholders_in_use() and not args.dry_run:
        raise SystemExit("placeholder characters in assets/; delete them and run bootstrap_assets.py before publishing")

    original_status = episode.status
    if not args.dry_run:
        episode.status = "rendering"
        publisher.save(plan)
    try:
        script = approved_script(episode)
        for attempt in range(cfg("settings")["retries"]["render"] + 1):
            try:
                timeline = voice.build_timeline(script)
                video = editor.render(timeline, art.backgrounds(timeline))
                audit = inspector.inspect(video)
                if audit.passed:
                    break
                LOG.warning("render %d failed QA: %s", attempt + 1, audit.issues)
            except RuntimeError as exc:
                LOG.warning("render %d crashed: %s", attempt + 1, exc)
        else:
            raise RuntimeError("video failed final QA after retries")

        if args.dry_run:
            LOG.info("dry run complete: %s", video)
            return 0
        if timeline.tts_provider == "offline_test":
            raise RuntimeError("refusing to publish test audio")
        result = publisher.publish(video, BUILD / "captions.srt", script, plan, episode)
        LOG.info("uploaded %s, scheduled for %s", result.url, result.publish_at_utc)
        return 0
    except Exception:
        LOG.exception("episode %s failed", episode.episode_id)
        if not args.dry_run and episode.status != "published":
            episode.status = "failed"
            publisher.save(plan)
        elif args.dry_run:
            episode.status = original_status
        return 1


if __name__ == "__main__":
    sys.exit(main())
