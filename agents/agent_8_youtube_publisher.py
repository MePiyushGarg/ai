"""Agent 8: scheduled YouTube upload, captions and ledger update."""
from __future__ import annotations

import os
from datetime import datetime, timedelta
from pathlib import Path

from schemas.models import EpisodeScript, PublishResult, ScheduledEpisode, WeeklyPlan
from utils.common import ARCHIVE_PATH, PLAN_PATH, cfg, log, utcnow, write_json

LOG = log("publisher")
SCOPES = ["https://www.googleapis.com/auth/youtube.upload", "https://www.googleapis.com/auth/youtube.force-ssl"]
HEADER = ("# Published episodes\n\n| Episode ID | Publish at (UTC) | Topic | Category | URL |\n"
          "|---|---|---|---|---|\n")


def client():
    from google.auth.transport.requests import Request
    from google.oauth2.credentials import Credentials
    from googleapiclient.discovery import build
    creds = Credentials(None, refresh_token=os.environ["YOUTUBE_REFRESH_TOKEN"],
                        client_id=os.environ["YOUTUBE_CLIENT_ID"], client_secret=os.environ["YOUTUBE_CLIENT_SECRET"],
                        token_uri="https://oauth2.googleapis.com/token", scopes=SCOPES)
    creds.refresh(Request())
    return build("youtube", "v3", credentials=creds, cache_discovery=False)


def safe_publish_at(value: str) -> str:
    """publishAt must be in the future; a late run is moved to 30 minutes from now."""
    planned = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if planned < utcnow() + timedelta(minutes=15):
        planned = utcnow() + timedelta(minutes=30)
    return planned.strftime("%Y-%m-%dT%H:%M:%SZ")


def metadata(script: EpisodeScript) -> dict:
    title = script.title_hooks[0].replace("<", "").replace(">", "")[:100]
    description = (script.description.replace("<", "").replace(">", "") +
                   "\n\nAnimated story with fictional characters. Voices are AI-generated. "
                   "General education, not financial or professional advice.\n#shorts")[:4900]
    tags, used = [], 0
    for tag in script.tags:
        used += len(tag) + 3
        if used > 480:
            break
        tags.append(tag.replace("<", "").replace(">", ""))
    return {"title": title, "description": description, "tags": tags,
            "categoryId": cfg("settings")["youtube"]["category_id"], "defaultLanguage": "hi"}


def save(plan: WeeklyPlan) -> None:
    write_json(PLAN_PATH, plan.model_dump())


def append_archive(ep: ScheduledEpisode, url: str, publish_at: str) -> None:
    if not ARCHIVE_PATH.exists():
        ARCHIVE_PATH.parent.mkdir(exist_ok=True)
        ARCHIVE_PATH.write_text(HEADER, encoding="utf-8")
    clean = lambda s: s.replace("|", "/").replace("\n", " ")
    with ARCHIVE_PATH.open("a", encoding="utf-8") as fh:
        fh.write(f"| {ep.episode_id} | {publish_at} | {clean(ep.topic)} | {clean(ep.category)} | {url} |\n")


def publish(video: Path, captions: Path, script: EpisodeScript, plan: WeeklyPlan,
            episode: ScheduledEpisode) -> PublishResult:
    from googleapiclient.http import MediaFileUpload
    yt = client()
    conf = cfg("settings")["youtube"]
    publish_at = safe_publish_at(episode.publish_at_utc)
    request = yt.videos().insert(
        part="snippet,status",
        body={"snippet": metadata(script),
              "status": {"privacyStatus": "private", "publishAt": publish_at, "selfDeclaredMadeForKids": False,
                         "containsSyntheticMedia": conf["contains_synthetic_media"]}},
        media_body=MediaFileUpload(str(video), mimetype="video/mp4", chunksize=8 * 1024 * 1024, resumable=True))
    response = None
    while response is None:
        _, response = request.next_chunk(num_retries=5)
    video_id = response["id"]
    url = f"https://youtube.com/shorts/{video_id}"

    # Record the upload immediately so a later failure can never cause a duplicate upload.
    episode.status, episode.youtube_video_id = "published", video_id
    save(plan)
    append_archive(episode, url, publish_at)

    captions_ok = False
    try:
        yt.captions().insert(
            part="snippet",
            body={"snippet": {"videoId": video_id, "language": conf["caption_language"], "name": conf["caption_name"]}},
            media_body=MediaFileUpload(str(captions), mimetype="application/octet-stream")).execute(num_retries=3)
        captions_ok = True
    except Exception as exc:
        LOG.warning("video uploaded but captions failed: %s", exc)
    return PublishResult(video_id=video_id, url=url, publish_at_utc=publish_at, captions_uploaded=captions_ok)
