"""Agent 5: locked character sprite sheets and seed-locked backgrounds."""
from __future__ import annotations

import hashlib
import io
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from schemas.models import Timeline
from utils.common import ASSETS, BUILD, cfg, log, write_json

LOG = log("art")
CHAR_DIR = ASSETS / "characters"
RIG_PATH = CHAR_DIR / "rig.json"
EMOTIONS = ["worried", "confused", "calm_explaining", "serious_warning", "confident_smile"]
SPRITE_W, SPRITE_H = 768, 1024


def sprite_path(who: str, emotion: str, mouth_open: bool) -> Path:
    return CHAR_DIR / f"{who}_{emotion}_mouth_{'open' if mouth_open else 'closed'}.png"


def load_rig() -> dict:
    return json.loads(RIG_PATH.read_text()) if RIG_PATH.exists() else {}


def flux(prompt: str, seed: int, width: int, height: int) -> Image.Image:
    token = os.getenv("HF_TOKEN")
    if not token:
        raise RuntimeError("HF_TOKEN is not set")
    from huggingface_hub import InferenceClient
    models = cfg("settings")["models"]
    client = InferenceClient(provider=os.getenv("HF_PROVIDER") or models["image_provider"], api_key=token, timeout=180)
    return client.text_to_image(prompt, model=models["image"], seed=seed, width=width, height=height,
                                num_inference_steps=4)


def cut_out(image: Image.Image) -> Image.Image:
    from rembg import remove
    buf = io.BytesIO()
    image.convert("RGB").save(buf, "PNG")
    return Image.open(io.BytesIO(remove(buf.getvalue()))).convert("RGBA")


def draw_placeholder(who: str, emotion: str) -> Image.Image:
    """Flat vector stand-in, used only for offline tests or ALLOW_PLACEHOLDER=1."""
    color = tuple(cfg("characters")[who]["stage"]["placeholder_color"])
    img = Image.new("RGBA", (SPRITE_W, SPRITE_H), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    skin, ink = (196, 138, 100), (25, 20, 20)
    d.rounded_rectangle((90, 560, 678, 1024), 190, fill=color, outline=ink, width=8)
    d.rectangle((324, 500, 444, 610), fill=skin)
    d.ellipse((214, 130, 554, 560), fill=skin, outline=ink, width=8)
    d.pieslice((206, 90, 562, 440), 180, 360, fill=ink)
    brow = {"worried": (-18, 0), "confused": (0, -26), "serious_warning": (16, 16)}.get(emotion, (0, 0))
    for x, tilt, side in ((300, brow[0], 1), (468, brow[1], -1)):
        d.line((x - 40, 290 + tilt * (side < 0), x + 40, 290 + tilt * (side > 0)), fill=ink, width=13)
        d.ellipse((x - 17, 320, x + 17, 352), fill=ink)
    if who == "aarav":
        for x in (300, 468):
            d.rectangle((x - 55, 308, x + 55, 366), outline=ink, width=8)
        d.arc((270, 360, 498, 545), 20, 160, fill=ink, width=30)
    if emotion == "confident_smile":
        d.arc((334, 420, 434, 480), 20, 160, fill=ink, width=9)
    else:
        d.line((350, 468, 418, 468), fill=ink, width=9)
    return img


def open_mouth(sprite: Image.Image, anchor: dict) -> Image.Image:
    """Paint an open mouth over the closed one at the rig anchor (fractions of sprite size)."""
    out = sprite.copy()
    w, h = out.size
    cx, cy, mw = anchor["x"] * w, anchor["y"] * h, anchor["w"] * w
    k = 4  # supersample for smooth edges
    mh = mw * 0.62
    patch = Image.new("RGBA", (int(mw * k) + 8, int(mh * k) + 8), (0, 0, 0, 0))
    d = ImageDraw.Draw(patch)
    box = (4, 4, patch.width - 5, patch.height - 5)
    d.ellipse(box, fill=(70, 22, 28, 255), outline=(40, 16, 18, 255), width=3 * k)
    d.chord((box[0] + 8 * k, box[1] + 3 * k, box[2] - 8 * k, box[1] + mh * k * 0.55), 180, 360, fill=(235, 228, 220, 255))
    d.ellipse((patch.width * 0.25, patch.height * 0.62, patch.width * 0.75, patch.height * 0.92), fill=(170, 75, 80, 255))
    patch = patch.resize((max(2, int(mw)), max(2, int(mh))), Image.LANCZOS)
    out.alpha_composite(patch, (int(cx - patch.width / 2), int(cy - patch.height / 2)))
    return out


def user_portrait(who: str) -> Image.Image | None:
    """Optional hand-supplied art: assets/<who>.png|jpg|jpeg|webp, used for all five emotions."""
    found = next((p for p in (ASSETS / f"{who}.{ext}" for ext in ("png", "jpg", "jpeg", "webp")) if p.exists()), None)
    if found is None:
        return None
    img = Image.open(found).convert("RGBA")
    if img.getchannel("A").getextrema()[0] == 255:  # opaque, so remove the background
        img = cut_out(img)
    img = img.crop(img.getchannel("A").point(lambda a: 255 if a > 20 else 0).getbbox())
    scale = min(SPRITE_W / img.width, SPRITE_H / img.height)
    img = img.resize((round(img.width * scale), round(img.height * scale)), Image.LANCZOS)
    canvas = Image.new("RGBA", (SPRITE_W, SPRITE_H), (0, 0, 0, 0))
    canvas.alpha_composite(img, ((SPRITE_W - img.width) // 2, SPRITE_H - img.height))
    return canvas


def ensure_sprites(placeholder: bool = False, force: bool = False) -> None:
    """Create the 20 sprites once. Existing files are never regenerated, so identity cannot drift.
    Edit assets/characters/rig.json to move a mouth, then delete that *_open.png and re-run."""
    CHAR_DIR.mkdir(parents=True, exist_ok=True)
    chars = cfg("characters")
    placeholder = placeholder or os.getenv("ALLOW_PLACEHOLDER") == "1"
    rig = load_rig()
    for who in ("aarav", "kabir"):
        portrait = None if placeholder else user_portrait(who)
        for emotion in EMOTIONS:
            closed, opened = sprite_path(who, emotion, False), sprite_path(who, emotion, True)
            key = f"{who}_{emotion}"
            if force or not closed.exists():
                if placeholder:
                    img, source = draw_placeholder(who, emotion), "placeholder"
                elif portrait is not None:
                    img, source = portrait, "user"
                else:
                    prompt = f"{chars[who]['visual_prompt']}, {chars['emotion_prompts'][emotion]}"
                    img, source = cut_out(flux(prompt, chars[who]["seed"], SPRITE_W, SPRITE_H)), "flux"
                img.save(closed)
                default = {"x": 0.5, "y": 468 / SPRITE_H, "w": 0.11} if placeholder else {"x": 0.5, "y": 0.40, "w": 0.085}
                rig[key] = {**default, "source": source}
                opened.unlink(missing_ok=True)
                write_json(RIG_PATH, rig)
            if not opened.exists():
                anchor = rig.get(key, {"x": 0.5, "y": 0.40, "w": 0.085})
                open_mouth(Image.open(closed).convert("RGBA"), anchor).save(opened)


def placeholders_in_use() -> bool:
    return any(v.get("source") == "placeholder" for v in load_rig().values())


def contact_sheet(out: Path) -> Path:
    sheet = Image.new("RGB", (SPRITE_W // 2 * 5, SPRITE_H // 2 * 4), (90, 90, 100))
    for row, (who, mouth) in enumerate((w, m) for w in ("aarav", "kabir") for m in (False, True)):
        for col, emotion in enumerate(EMOTIONS):
            img = Image.open(sprite_path(who, emotion, mouth)).convert("RGBA").resize((SPRITE_W // 2, SPRITE_H // 2))
            sheet.paste(img, (col * SPRITE_W // 2, row * SPRITE_H // 2), img)
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out)
    return out


def procedural_room(prompt: str) -> Image.Image:
    rng = np.random.default_rng(int(hashlib.sha256(prompt.encode()).hexdigest()[:8], 16))
    top, bottom = rng.integers(25, 90, 3), rng.integers(8, 45, 3)
    grad = np.linspace(0, 1, 1920)[:, None, None]
    img = Image.fromarray((top * (1 - grad) + bottom * grad).repeat(1080, axis=1).astype(np.uint8), "RGB")
    d = ImageDraw.Draw(img, "RGBA")
    for _ in range(14):
        x, y, w, h = rng.integers(0, 1000), rng.integers(100, 1200), rng.integers(80, 360), rng.integers(60, 420)
        d.rounded_rectangle((x, y, x + w, y + h), 24, fill=(*map(int, rng.integers(60, 200, 3)), 70))
    d.rectangle((0, 1500, 1080, 1920), fill=(0, 0, 0, 80))
    return img


def finish_background(img: Image.Image) -> Image.Image:
    img = img.convert("RGB").resize((1080, 1920), Image.LANCZOS).filter(ImageFilter.GaussianBlur(3))
    yy, xx = np.mgrid[0:1920, 0:1080]
    r = np.sqrt(((xx - 540) / 760) ** 2 + ((yy - 960) / 1350) ** 2)
    shade = 1 - 0.45 * np.clip((r - 0.45) / 0.55, 0, 1)
    return Image.fromarray((np.asarray(img) * shade[..., None]).astype(np.uint8), "RGB")


def backgrounds(timeline: Timeline, placeholder: bool = False) -> dict[str, Path]:
    out_dir = BUILD / "backgrounds"
    out_dir.mkdir(parents=True, exist_ok=True)
    result: dict[str, Path] = {}
    for prompt in dict.fromkeys(b.scene_bg_prompt for b in timeline.beats):
        key = hashlib.sha256(prompt.encode()).hexdigest()[:16]
        path = out_dir / f"{key}.png"
        if not path.exists():
            try:
                if placeholder:
                    raise RuntimeError("offline mode")
                img = flux(f"{prompt}, empty scene, no people, no text, anime background art, soft cinematic light",
                           int(key[:7], 16), 768, 1344)
            except Exception as exc:
                LOG.warning("background fallback for %r: %s", prompt[:50], exc)
                img = procedural_room(prompt)
            finish_background(img).save(path)
        result[prompt] = path
    return result
