"""Generate and cache sprites, SFX, music bed and fonts. Safe to re-run."""
from __future__ import annotations

import argparse

import numpy as np
import requests

from agents.agent_5_art_director import contact_sheet, ensure_sprites
from utils.audio_dsp import SR, write_wav
from utils.common import ASSETS, BUILD, log

LOG = log("bootstrap")
FONTS = {
    "Poppins-ExtraBold.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/poppins/Poppins-ExtraBold.ttf",
    "Montserrat-Bold.ttf": "https://raw.githubusercontent.com/JulietaUla/Montserrat/master/fonts/ttf/Montserrat-Bold.ttf",
}


def t(seconds: float) -> np.ndarray:
    return np.arange(int(seconds * SR)) / SR


def make_sfx() -> None:
    rng = np.random.default_rng(7)
    x = t(0.35)
    noise = np.convolve(rng.standard_normal(x.size), np.ones(24) / 24, "same")
    whoosh = noise * np.sin(np.pi * x / 0.35) ** 2 * 2.2
    y = t(0.09)
    pop = np.sin(2 * np.pi * (500 * y + 3500 * y ** 2)) * np.exp(-y * 45)
    z = t(0.6)
    hit = (np.sin(2 * np.pi * (90 * z - 40 * z ** 2)) + 0.3 * rng.standard_normal(z.size) * np.exp(-z * 30)) * np.exp(-z * 6)
    d = t(0.8)
    ding = (np.sin(2 * np.pi * 1318.5 * d) + 0.5 * np.sin(2 * np.pi * 1975.5 * d)) * np.exp(-d * 6) * 0.6
    r = t(0.9)
    riser = np.sin(2 * np.pi * (200 * r + 400 * r ** 2)) * (r / 0.9) ** 2
    for name, data in {"whoosh": whoosh, "pop": pop, "tension_hit": hit, "insight_ding": ding, "riser": riser}.items():
        write_wav(ASSETS / "sfx" / f"{name}.wav", 0.8 * data / np.abs(data).max())


def make_music() -> None:
    """16-second lo-fi loop: soft chords, kick and hat at 75 BPM."""
    rng = np.random.default_rng(11)
    beat = 60 / 75
    total = int(20 * beat * SR)  # 20 beats = 16 s
    mix = np.zeros(total)
    chords = [(220, 261.63, 329.63, 392), (174.61, 220, 261.63, 329.63), (130.81, 164.81, 196, 246.94),
              (196, 246.94, 293.66, 349.23), (174.61, 220, 261.63, 329.63)]
    for i, chord in enumerate(chords):
        x = t(4 * beat)
        env = np.minimum(x / 0.15, 1) * np.exp(-x * 0.5) * np.minimum((4 * beat - x) / 0.1, 1)
        tone = sum(np.sin(2 * np.pi * f * x) + 0.15 * np.sin(4 * np.pi * f * x) for f in chord) / 6
        start = int(i * 4 * beat * SR)
        mix[start:start + x.size] += (tone * env)[: total - start]
    for n in range(20):
        start = int(n * beat * SR)
        k = t(0.18)
        if n % 2 == 0:
            mix[start:start + k.size] += 0.5 * np.sin(2 * np.pi * (80 * k - 120 * k ** 2)) * np.exp(-k * 20)
        h = t(0.04)
        off = start + int(beat / 2 * SR)
        mix[off:off + h.size] += 0.06 * np.diff(rng.standard_normal(h.size + 1)) * np.exp(-h * 90)
    mix = 0.7 * mix / np.abs(mix).max()
    write_wav(ASSETS / "music" / "lofi_loop.wav", np.stack([mix, np.roll(mix, 200)], axis=1))


def fetch_fonts() -> None:
    for name, url in FONTS.items():
        path = ASSETS / "fonts" / name
        if path.exists():
            continue
        try:
            resp = requests.get(url, timeout=60)
            resp.raise_for_status()
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(resp.content)
        except requests.RequestException as exc:
            LOG.warning("could not download %s (%s); a system font will be used", name, exc)


def main(placeholder: bool = False, force_sprites: bool = False) -> None:
    make_sfx()
    make_music()
    if not placeholder:
        fetch_fonts()
    ensure_sprites(placeholder=placeholder, force=force_sprites)
    LOG.info("assets ready; review %s", contact_sheet(BUILD / "sprite_sheet.png"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--placeholder", action="store_true", help="offline vector characters (not for publishing)")
    ap.add_argument("--force-sprites", action="store_true", help="regenerate all characters")
    args = ap.parse_args()
    main(args.placeholder, args.force_sprites)
