#!/usr/bin/env python3
"""Pixelize assets/hero-source.jpg into assets/hero.png (and docs/hero.png).

Source photo: card-catalogue drawers, CC0 (see README credits). 96 px wide, 8 grey levels,
mapped onto the site's dark-to-paper palette. One drawer label is tinted in the accent orange:
one thing that sits apart from its neighbours.
"""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "assets" / "hero-source.jpg"
OUT = ROOT / "assets" / "hero.png"
SITE = ROOT / "docs" / "hero.png"

WIDTH, LEVELS, SCALE = 128, 8, 8
DARK, LIGHT = (16, 14, 14), (246, 242, 230)
ACCENT = (235, 104, 52)  # visual-vocabulary highlight orange


def main() -> None:
    im = Image.open(SRC).convert("L")
    w, h = im.size
    im = im.crop((0, int(h * 0.13), w, int(h * 0.74)))  # a band through three rows of drawers
    im = ImageOps.equalize(ImageOps.autocontrast(im, cutoff=2))
    small_h = round(WIDTH * im.height / im.width)
    im = im.resize((WIDTH, small_h), Image.Resampling.LANCZOS)
    step = 255 / (LEVELS - 1)
    q = im.point(lambda v: int(round(v / step) * step))
    rgb = Image.new("RGB", q.size)
    px, qx = rgb.load(), q.load()
    for y in range(q.height):
        for x in range(q.width):
            t = qx[x, y] / 255
            px[x, y] = tuple(int(DARK[i] + t * (LIGHT[i] - DARK[i])) for i in range(3))
    # tint the label-holder of the middle drawer (found on the downsampled grid)
    cx, cy = round(q.width * 0.585), round(q.height * 0.553)
    for y in range(cy - 2, cy + 3):
        for x in range(cx - 6, cx + 7):
            c = px[x, y]
            px[x, y] = tuple(int(0.35 * c[i] + 0.65 * ACCENT[i]) for i in range(3))
    big = rgb.resize((rgb.width * SCALE, rgb.height * SCALE), Image.Resampling.NEAREST)
    for out in (OUT, SITE):
        out.parent.mkdir(parents=True, exist_ok=True)
        big.save(out, format="PNG", optimize=True)
    print(f"wrote {OUT.relative_to(ROOT)} and {SITE.relative_to(ROOT)} {big.size}")


if __name__ == "__main__":
    main()
