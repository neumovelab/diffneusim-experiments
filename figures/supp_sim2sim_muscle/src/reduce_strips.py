"""Supplementary Fig. S4's three strips at the size the paper uses: each full render (data/renders_full/, 7,500 or 10,000 px wide, made
by make_stills.py; see README.md) reduced to 2,400 px wide with Lanczos resampling, the height in proportion (about 370 dpi across a
6.5 in text width). The author's manuscript reduced the renders this way; this script was written for this
repository and reproduces those files pixel for pixel (Pillow 13.0.0).

Run: uv run --no-project --with pillow python -I reduce_strips.py
Output: kick_strip.png, hand_strip.png, walk_strip.png (next to this folder's README; paper/ holds the paper's files)
"""
from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parent
WIDTH = 2400
for name in ("kick_strip.png", "hand_strip.png", "walk_strip.png"):
    im = Image.open(HERE / "data" / "renders_full" / name)
    assert im.width in (7500, 10000) and im.mode == "RGB", (name, im.size, im.mode)
    out = im.resize((WIDTH, round(im.height * WIDTH / im.width)), Image.LANCZOS)
    out.save(HERE.parent / name)
    print("wrote", name, out.size)
