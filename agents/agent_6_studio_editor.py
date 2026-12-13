"""Agent 6: 60 fps sub-pixel affine compositor piped to FFmpeg, then the studio audio mix."""
from __future__ import annotations

import math
import subprocess
from pathlib import Path

from PIL import Image, ImageDraw, ImageEnhance, ImageFont

from agents.agent_5_art_director import sprite_path
from schemas.models import TimedBeat, Timeline
from utils.common import ASSETS, BUILD, cfg, log, run

LOG = log("editor")
W, H, FPS = 1080, 1920, 60


def ease(t: float) -> float:
    t = min(max(t, 0.0), 1.0)
    return 4 * t ** 3 if t < 0.5 else 1 - (-2 * t + 2) ** 3 / 2


def camera(motion: str, f: int, n: int) -> tuple[float, float]:
    """(scale, x offset in px) for frame f of an n-frame beat."""
    c = cfg("editing_presets")["camera"]
    p = ease(f / max(n - 1, 1))
    if motion == "zoom_in_smooth":
        return 1 + (c["zoom_max"] - 1) * p, 0.0
    if motion == "zoom_out_smooth":
        return c["zoom_max"] - (c["zoom_max"] - 1) * p, 0.0
    if motion == "punch_in_cut":
        return c["punch_scale"], 0.0
    if motion == "shake_emphasis":
        if f >= c["shake_frames"]:
            return 1.03, 0.0
        decay = 1 - f / c["shake_frames"]
        return 1.03, c["shake_px"] * decay * math.sin(f * 2 * math.pi / 4)
    return 1.0, 0.0


def zoom(img: Image.Image, scale: float, dx: float = 0.0, cy: float = H / 2) -> Image.Image:
    """Float-precision affine zoom about (540, cy). No integer rounding, so no jitter."""
    if abs(scale - 1) < 1e-6 and abs(dx) < 1e-6:
        return img
    inv = 1 / scale
    return img.transform((W, H), Image.AFFINE, (inv, 0, W / 2 * (1 - inv) - dx * inv, 0, inv, cy * (1 - inv)),
                         resample=Image.BILINEAR)


class Sprites:
    def __init__(self) -> None:
        self.cache: dict[tuple, Image.Image] = {}

    def get(self, who: str, emotion: str, mouth: bool, scale: float, dim: bool) -> Image.Image:
        key = (who, emotion, mouth, scale, dim)
        if key not in self.cache:
            stage = cfg("editing_presets")["stage"]
            img = Image.open(sprite_path(who, emotion, mouth)).convert("RGBA")
            height = round(stage["base_height_px"] * scale)
            img = img.resize((round(img.width * height / img.height), height), Image.LANCZOS)
            alpha = img.getchannel("A")
            fade = Image.new("L", img.size, 255)  # soften the waist-up cut edge
            draw = ImageDraw.Draw(fade)
            band = height // 7
            for i in range(band):
                draw.line((0, height - band + i, img.width, height - band + i), fill=int(255 * (1 - i / band)))
            alpha = Image.composite(alpha, Image.new("L", img.size, 0), fade)
            if dim:
                img = ImageEnhance.Brightness(img.convert("RGB")).enhance(stage["inactive_brightness"]).convert("RGBA")
            img.putalpha(alpha)
            self.cache[key] = img
        return self.cache[key]


def place(canvas: Image.Image, sprite: Image.Image, x: int, y: int) -> None:
    left, top = x - sprite.width // 2, y - sprite.height // 2
    crop = (max(0, -left), max(0, -top), min(sprite.width, W - left), min(sprite.height, H - top))
    canvas.alpha_composite(sprite, (max(0, left), max(0, top)), crop)


def draw_stage(canvas: Image.Image, sprites: Sprites, beat: TimedBeat, emotions: dict, mouth: bool) -> None:
    stage, chars = cfg("editing_presets")["stage"], cfg("characters")
    active = beat.speaker
    other = "aarav" if active == "kabir" else "kabir"
    if beat.camera_motion == "two_shot_wide":
        for who in ("kabir", "aarav"):
            sp = sprites.get(who, emotions[who], mouth and who == active, stage["two_shot_scale"], False)
            place(canvas, sp, chars[who]["stage"]["two_shot_x"], stage["two_shot_y"])
        return
    place(canvas, sprites.get(other, emotions[other], False, stage["inactive_scale"], True),
          chars[other]["stage"]["background_x"], stage["inactive_y"])
    place(canvas, sprites.get(active, emotions[active], mouth, stage["active_scale"], False),
          stage["active_x"], stage["active_y"])


class Captions:
    def __init__(self) -> None:
        self.conf = cfg("editing_presets")["captions"]
        self.cache: dict[tuple, Image.Image] = {}
        candidates = [ASSETS / "fonts" / self.conf["font"], ASSETS / "fonts" / "Montserrat-Bold.ttf",
                      Path("/usr/share/fonts/truetype/google-fonts/Poppins-Bold.ttf"),
                      Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf")]
        self.font_path = next((p for p in candidates if p.exists()), None)
        if not self.font_path:
            raise RuntimeError("no caption font: run python bootstrap_assets.py")

    def render(self, words: tuple[str, ...], active: int) -> Image.Image:
        key = (words, active)
        if key in self.cache:
            return self.cache[key]
        c = self.conf
        size = c["size"]
        while True:
            font = ImageFont.truetype(str(self.font_path), size)
            space = font.getlength(" ") + 22
            widths = [font.getlength(w) for w in words]
            total = sum(widths) + space * (len(words) - 1)
            if total <= c["max_width"] or size <= 40:
                break
            size -= 4
        layer = Image.new("RGBA", (W, size * 2), (0, 0, 0, 0))
        d = ImageDraw.Draw(layer)
        x, y = (W - total) / 2, layer.height / 2
        for i, (word, width) in enumerate(zip(words, widths)):
            if i == active:
                d.rounded_rectangle((x - 16, y - size * 0.68, x + width + 16, y + size * 0.68), 26, fill=c["pill"])
                d.text((x, y), word, font=font, fill=c["pill_text"], anchor="lm")
            else:
                d.text((x + 4, y + 6), word, font=font, fill=(0, 0, 0, 150), anchor="lm",
                       stroke_width=c["stroke_px"], stroke_fill=(0, 0, 0, 150))
                d.text((x, y), word, font=font, fill=c["fill"], anchor="lm",
                       stroke_width=c["stroke_px"], stroke_fill=c["stroke"])
            x += width + space
        self.cache[key] = layer
        return layer

    def draw(self, canvas: Image.Image, beat: TimedBeat, t_ms: float) -> None:
        words = beat.word_timings
        if not words:
            return
        idx = max((i for i, w in enumerate(words) if w.start_ms <= t_ms), default=0)
        n = self.conf["words_per_chunk"]
        first = idx // n * n
        layer = self.render(tuple(w.word for w in words[first:first + n]), idx - first)
        canvas.alpha_composite(layer, (0, self.conf["y"] - layer.height // 2))


def whip_blur(img: Image.Image, strength: float) -> Image.Image:
    """Horizontal directional blur: box-downsample in x only, then stretch back with a shift."""
    px = max(2, int(cfg("editing_presets")["transition"]["max_blur_px"] * strength))
    small = img.resize((max(4, W // px), H), Image.BOX)
    return zoom(small.resize((W, H), Image.BILINEAR), 1.04, px * 0.6)


def render_frames(timeline: Timeline, bg_paths: dict[str, Path]):
    """Yield one RGBA canvas per frame."""
    sprites, captions = Sprites(), Captions()
    bgs = {k: Image.open(v).convert("RGBA") for k, v in bg_paths.items()}
    beats = timeline.beats
    total = math.ceil(timeline.total_ms * FPS / 1000)
    starts = [0 if i == 0 else round(b.start_ms * FPS / 1000) for i, b in enumerate(beats)]
    ends = starts[1:] + [total]
    cuts = [starts[i] for i in range(1, len(beats)) if beats[i].scene_bg_prompt != beats[i - 1].scene_bg_prompt]
    half = cfg("editing_presets")["transition"]["blur_frames"] // 2
    drift = cfg("editing_presets")["camera"]["bg_drift_max"]
    emotions = {w: next((b.emotion for b in beats if b.speaker == w), "calm_explaining") for w in ("aarav", "kabir")}
    bi = 0
    for f in range(total):
        while bi < len(beats) - 1 and f >= starts[bi + 1]:
            bi += 1
        beat, t_ms = beats[bi], f * 1000 / FPS
        emotions[beat.speaker] = beat.emotion
        local = round(t_ms * FPS / 1000 - beat.start_ms * FPS / 1000)
        mouth = 0 <= local < len(beat.mouth_open_frames) and beat.mouth_open_frames[local]
        canvas = zoom(bgs[beat.scene_bg_prompt], 1 + (drift - 1) * f / max(total - 1, 1)).copy()
        draw_stage(canvas, sprites, beat, emotions, mouth)
        scale, dx = camera(beat.camera_motion, f - starts[bi], ends[bi] - starts[bi])
        canvas = zoom(canvas, scale, dx, cy=1100)
        for cut in cuts:
            if -half <= f - cut < half:
                canvas = whip_blur(canvas, 1 - abs(f - cut + 0.5) / (half + 0.5))
        canvas = canvas.copy() if canvas.mode == "RGBA" else canvas.convert("RGBA")
        captions.draw(canvas, beat, t_ms)
        yield canvas


def encode_video(timeline: Timeline, bg_paths: dict[str, Path], out: Path) -> None:
    enc = cfg("editing_presets")["ffmpeg"]
    err_log = BUILD / "ffmpeg_video.log"
    with err_log.open("w") as err:
        proc = subprocess.Popen(
            ["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgba", "-s", f"{W}x{H}", "-r", str(FPS),
             "-i", "-", "-an", "-c:v", enc["vcodec"], "-preset", enc["preset"], "-crf", str(enc["crf"]),
             "-pix_fmt", enc["pix_fmt"], "-r", str(FPS), str(out)], stdin=subprocess.PIPE, stderr=err)
        try:
            for frame in render_frames(timeline, bg_paths):
                proc.stdin.write(frame.tobytes())
            proc.stdin.close()
        except BrokenPipeError:
            pass
        except BaseException:
            proc.kill()
            raise
        if proc.wait() != 0:
            raise RuntimeError("ffmpeg video encode failed: " + err_log.read_text()[-2000:])


def sfx_time_ms(beat: TimedBeat) -> int:
    if beat.sfx_timing == "start":
        return beat.start_ms
    if beat.sfx_timing == "end":
        return max(beat.start_ms, beat.end_ms - 300)
    keys = {k.lower().strip(".,!?") for k in beat.highlight_keywords}
    for w in beat.word_timings:
        if w.word.lower().strip(".,!?") in keys:
            return w.start_ms
    return beat.start_ms + beat.duration_ms // 2


def mix_audio(timeline: Timeline, video: Path, out: Path) -> None:
    a = cfg("editing_presets")["audio"]
    seconds = timeline.total_ms / 1000
    inputs = ["-i", video, "-i", timeline.voice_track, "-stream_loop", "-1", "-i", ASSETS / "music" / "lofi_loop.wav"]
    graph = ["[1:a]aformat=sample_rates=48000:channel_layouts=stereo,asplit=2[voice][key]",
             f"[2:a]aformat=sample_rates=48000:channel_layouts=stereo,volume={a['music_volume']}[music]",
             f"[music][key]sidechaincompress={a['sidechain']}[ducked]"]
    labels, index = ["[voice]", "[ducked]"], 3
    for beat in timeline.beats:
        if beat.sfx_trigger == "none":
            continue
        inputs += ["-i", ASSETS / "sfx" / f"{beat.sfx_trigger}.wav"]
        ms = sfx_time_ms(beat)
        graph.append(f"[{index}:a]aformat=sample_rates=48000:channel_layouts=stereo,"
                     f"volume={a['sfx_volume']},adelay={ms}|{ms}[s{index}]")
        labels.append(f"[s{index}]")
        index += 1
    graph.append(f"{''.join(labels)}amix=inputs={len(labels)}:duration=longest:normalize=0,"
                 f"atrim=0:{seconds},loudnorm={a['master']},aresample=48000[aout]")
    run(["ffmpeg", "-y", "-v", "error", *inputs, "-filter_complex", ";".join(graph), "-map", "0:v", "-map", "[aout]",
         "-c:v", "copy", "-c:a", "aac", "-b:a", a["bitrate"], "-ar", "48000", "-t", f"{seconds:.3f}",
         "-movflags", "+faststart", out])


def srt_time(ms: int) -> str:
    h, rem = divmod(ms, 3_600_000)
    m, rem = divmod(rem, 60_000)
    s, ms = divmod(rem, 1000)
    return f"{h:02}:{m:02}:{s:02},{ms:03}"


def write_srt(timeline: Timeline, out: Path) -> None:
    n = cfg("editing_presets")["captions"]["words_per_chunk"] * 2
    chunks = []
    for beat in timeline.beats:
        parts = [beat.word_timings[i:i + n] for i in range(0, len(beat.word_timings), n)]
        if len(parts) > 1 and len(parts[-1]) < 3:  # avoid a lone trailing word
            parts[-2:] = [parts[-2] + parts[-1]]
        chunks += parts
    blocks = []
    for i, chunk in enumerate(chunks):
        end = chunk[-1].end_ms
        if i + 1 < len(chunks):
            end = min(end, chunks[i + 1][0].start_ms)
        blocks.append(f"{i + 1}\n{srt_time(chunk[0].start_ms)} --> {srt_time(end)}\n{' '.join(w.word for w in chunk)}\n")
    out.write_text("\n".join(blocks), encoding="utf-8")


def render(timeline: Timeline, bg_paths: dict[str, Path]) -> Path:
    BUILD.mkdir(exist_ok=True)
    silent, final = BUILD / "video_only.mp4", BUILD / "final_video.mp4"
    LOG.info("compositing %.1fs at %d fps", timeline.total_ms / 1000, FPS)
    encode_video(timeline, bg_paths, silent)
    mix_audio(timeline, silent, final)
    write_srt(timeline, BUILD / "captions.srt")
    silent.unlink(missing_ok=True)
    return final
