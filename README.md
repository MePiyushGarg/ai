# Aarav & Kabir Shorts Factory

Two vertical Hinglish Shorts a day (1080x1920, 60 fps), rendered and scheduled by GitHub Actions.

## Read this first
| Issue | What to do |
|---|---|
| **YouTube locks uploads from unaudited API projects (created after 28 July 2020) to private.** `publishAt` will not make them public. | Apply for the YouTube API Services audit. Until it passes, treat uploads as private drafts and test with dry runs. |
| An OAuth consent screen left in **Testing** issues refresh tokens that expire after 7 days. | Set publishing status to **In production** before creating the token. |
| **ElevenLabs default voices expire 31 December 2026**, including the default Aarav voice. | Pick two voices in your account and set both `*_ELEVENLABS_VOICE_ID` secrets, or set `TTS_PROVIDER=edge`. |
| ElevenLabs' free quota is far below 60 videos a month. Running out switches provider, so **voices change**. | Set the repository variable `TTS_PROVIDER` to one of `elevenlabs`, `sarvam`, `edge` and leave it. |
| Hugging Face image calls may need paid credit. | Check your HF billing. Characters are generated only once; backgrounds fall back to procedural rooms. |

## Changes from the original spec
| Spec | Now | Why |
|---|---|---|
| Gemini 2.5 Flash | `gemini-3.8-flash`, then `gemini-3.5-flash-lite` | 2.5 is being retired or limited to earlier users |
| Groq Llama 3.3 70B | `openai/gpt-oss-120b` | shut down 16 Aug 2026 on free and developer tiers |
| Sarvam `bulbul:v2` with pitch | `bulbul:v3`, pace only | v2 appears to be rejected |
| Whisper alignment for all TTS | Native ElevenLabs/Edge word timings; Whisper for Sarvam | more accurate than tiny Whisper on Hinglish |
| Cache `assets/characters/` | Committed to the repo | a cache can be evicted and change the characters |

Model IDs live in `config/settings.json`. `GEMINI_MODEL` and `GROQ_MODEL` environment variables override them.
Word timing accuracy depends on the TTS provider; the +/-40 ms target is not measured or guaranteed.

## Setup
1. Create a GitHub repository and push this folder to it (include the hidden `.github` folder).
2. **Settings > Actions > General > Workflow permissions:** Read and write.
3. Get keys: `GEMINI_API_KEY` (Google AI Studio), `HF_TOKEN` (Hugging Face, with Inference Providers permission).
   Optional: `GROQ_API_KEY`, `ELEVENLABS_API_KEY`, `SARVAM_API_KEY`.
4. YouTube:
   1. In Google Cloud Console create a project and enable **YouTube Data API v3**.
   2. Configure the OAuth consent screen (External) and publish it to production.
   3. Create an OAuth client of type **Desktop app** and download the JSON.
   4. On your computer: `pip install google-auth-oauthlib && python get_refresh_token.py client_secret.json`
   5. Sign in with the channel's Google account.
5. Add secrets under **Settings > Secrets and variables > Actions**: the keys above plus
   `YOUTUBE_CLIENT_ID`, `YOUTUBE_CLIENT_SECRET`, `YOUTUBE_REFRESH_TOKEN`.
6. Run **weekly-scheduler** manually.
7. Run **daily-video-factory** manually with *dry_run* ticked. Download the artifact and watch the video.
8. Check `sprite_sheet.png` (see below). When happy, the cron runs publish automatically.
   The cron is live as soon as it is pushed, so disable the daily workflow until you finish testing.

## Fix mouth positions (do this once)
AI-drawn faces do not have mouths at a fixed spot. In `assets/characters/rig.json`, `x` and `y` are the mouth centre
and `w` its width, as fractions of the sprite. Adjust them, delete the matching `*_mouth_open.png`, run
`python bootstrap_assets.py`, check `build/sprite_sheet.png`, and commit. To redraw a character, delete its PNGs.
The same seed does not guarantee an identical face across five emotions. Redraw any that look like a different person.

## Schedule
Renders start 01:30 and 09:30 UTC and are scheduled for 07:00 (12:30 PM IST) and 14:30 UTC (8:00 PM IST).
GitHub cron can start late; a late video is scheduled 30 minutes after upload. Missed slots are skipped.
A `failed` or stuck `rendering` episode can be retried by setting it back to `scheduled` in `schedule/weekly_plan.json`.

## Local testing
    pip install -r requirements.txt     # ffmpeg must be installed
    python tests/smoke_test.py          # offline render, placeholder art and tone audio
    python tests/test_agents.py         # planner, critic and publisher with stubs
    python main_pipeline.py --dry-run   # real APIs, no upload

Review scripts before trusting them: an LLM can get money, career or health advice wrong.
