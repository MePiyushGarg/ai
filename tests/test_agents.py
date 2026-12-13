"""Offline tests for agents 1, 2, 3 and 8 with the LLM and YouTube stubbed.  python tests/test_agents.py"""
import sys
import tempfile
from datetime import date
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]

from agents import agent_1_weekly_planner as planner  # noqa: E402
from agents import agent_2_script_storyboard as writer  # noqa: E402
from agents import agent_3_critic_qa as critic  # noqa: E402
from agents import agent_8_youtube_publisher as publisher  # noqa: E402
from schemas.models import LLMCritique, PlannedTopic, PlannedTopics  # noqa: E402
from smoke_test import fixture  # noqa: E402

WORDS = ("salary negotiation|index funds|phone addiction|cold emails|prompt workflows|sleep routine|job switching|"
         "emergency savings|deep focus|saying no|portfolio projects|gym habit|rent versus buy|side income").split("|")


def main() -> None:
    topics = PlannedTopics(topics=[PlannedTopic(category="c", topic=w, kabir_dilemma="d", aarav_framework="f",
                                                future_payoff="p") for w in WORDS])
    with tempfile.TemporaryDirectory() as tmp:
        plan_path, archive = Path(tmp) / "plan.json", Path(tmp) / "INDEX.md"
        with mock.patch.object(planner, "generate_json", return_value=topics), \
             mock.patch.object(planner, "PLAN_PATH", plan_path):
            plan = planner.plan_week(date(2026, 12, 13))
        assert len(plan.episodes) == 14 and plan.episodes[0].episode_id == "2026-W51-D01-S1"
        assert plan.episodes[1].publish_at_utc == "2026-12-13T14:30:00Z"
        assert planner.overlaps("Negotiating salary negotiation tips", ["salary negotiation"])

        script = fixture()
        issues, _ = critic.deterministic_checks(script)
        assert not issues, issues
        good = LLMCritique(score=9, premise_ok=True, adults_only_ok=True, feedback="ok")
        with mock.patch.object(critic, "generate_json", return_value=good):
            assert critic.review(script).passed
        with mock.patch.object(critic, "generate_json", return_value=good.model_copy(update={"score": 8.4})):
            assert not critic.review(script).passed

        assert writer.pick_episode(plan) is not None
        assert publisher.safe_publish_at("2020-01-01T00:00:00Z") > "2026"
        with mock.patch.object(publisher, "PLAN_PATH", plan_path), mock.patch.object(publisher, "ARCHIVE_PATH", archive):
            yt = mock.MagicMock()
            yt.videos().insert().next_chunk.return_value = (None, {"id": "abc123"})
            yt.captions().insert().execute.side_effect = RuntimeError("caption quota")
            fake_http = mock.MagicMock()
            with mock.patch.object(publisher, "client", return_value=yt), mock.patch.dict(
                    sys.modules, {"googleapiclient": fake_http, "googleapiclient.http": fake_http}):
                result = publisher.publish(plan_path, plan_path, script, plan, plan.episodes[0])
        assert result.video_id == "abc123" and not result.captions_uploaded
        assert plan.episodes[0].status == "published"
        assert planner.archived_topics(archive) == ["salary negotiation"]
    print("agent tests passed")


if __name__ == "__main__":
    main()
