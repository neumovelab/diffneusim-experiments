# From the author's figure script for the manuscript: the layout unchanged; the render, the label columns and
# the output path are this copy's.
# Taken from the paper's figure source
# (its render data in data/renders/r18_run2_1126, checksums as
# committed). The image width is an argument (--width, inches), so that the panel's image bottom meets the sprint
# panel's (Fig. 5b) and its labels sit 0.05 in under the image as the sprint panel's text does; output next to this
# folder's README (the paper's figure is drawn with --width 1.692).
"""Fig. 5c, vertical strobe of the jump for height, from run 2 of each arm: the best of the three runs per arm (R18, the
highest jumps). Elastic: the s4 row's fullbody_sapo_ep0452_ema (actor epoch 352), COM
apex rise 0.5357 m, re-scored with the scoring env's 1.4 m pelvis ceiling lifted (the original scoring
cut that rollout mid-rise at 0.5109 m). Rigid: fullbody_sapo_ep0302_ema (actor epoch 202), 0.4126 m. Elastic left, rigid right
(tinted blue), each arm as two ghosts at one spot: the deepest crouch, faint, and the apex, opaque; horizontal drift removed; the arms
as close as no overlap allows (0.025 m clearance); one orthographic side camera. The render is the v2 pipeline unchanged
(the renderer's strobe tool, not shipped: VEV=bottom,apex ALPHA0=0.25 TINTF=0.85 GAPM=0.025), which reproduces the v2 render
byte for byte: data/renders/r18_run2_1126/r18_vertical_v3_best_lines.png and .json. Solid lines: each arm's apex centre-of-mass
height; dashed: standing; the rise above standing is written under each body.

Run: uv run --no-project --with matplotlib,numpy,pillow python -I make_fig_jump_vertical_run2.py [--png PATH]
Output: fig_jump_vertical.pdf (next to this folder's README; paper/fig_jump_vertical.pdf is the paper's file)
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

ap = argparse.ArgumentParser()
ap.add_argument("--png", type=Path, default=None)
ap.add_argument("--width", type=float, default=1.85)   # image width (in)
ARGS = ap.parse_args()
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from paper_style import INK2, RIGID_C, SIG  # noqa: E402,F401

D = HERE / "data" / "renders" / "r18_run2_1126"
SUMS = dict(reversed(l.replace("*", "").split(maxsplit=1)) for l in (D / "SHA256SUMS").read_text().splitlines())
for f in ("r18_vertical_v3_best_lines.png", "r18_vertical_v3_best_lines.json"):
    assert hashlib.sha256((D / f).read_bytes()).hexdigest() == SUMS[f], f
im = np.asarray(Image.open(D / "r18_vertical_v3_best_lines.png").convert("RGB"))
J = json.load(open(D / "r18_vertical_v3_best_lines.json", encoding="utf8"))
H, W = im.shape[:2]
assert (W, H) == (1332, 2102), (W, H)
assert abs(J["elastic"]["rise_m"] - 0.5357) < 1e-9 and abs(J["rigid"]["rise_m"] - 0.4126) < 1e-9, J
plt.rcParams.update({
    "font.size": 6, "font.family": "sans-serif", "pdf.fonttype": 42, "text.usetex": True,
    "text.latex.preamble": r"\usepackage[T1]{fontenc}\usepackage[tt=false, type1=true]{libertine}"
                           r"\usepackage[libertine]{newtxmath}",
})
IMG_W, BOT = ARGS.width, 0.13             # the author's layout: the whole column, the rise written under each body
TW = IMG_W
FH = IMG_W * H / W + BOT
fig = plt.figure(figsize=(TW, FH))
ax = fig.add_axes([0, BOT / FH, 1, 1 - BOT / FH])
ax.imshow(im, interpolation="lanczos")
ax.set_xlim(0, W)
ax.set_ylim(H, 0)
ax.axis("off")
# the label columns: the midpoint of each arm's union matte (the renderer's mattes_out, cropped as the image): elastic 50-844 px,
# rigid 665-1282 px in this render
for k, col, xc in (("elastic", SIG, 447), ("rigid", RIGID_C, 974)):
    ax.text(xc, H + 0.05 * H / (IMG_W * H / W), rf"\textbf{{+{J[k]['rise_m']:.2f}\,m}}", ha="center", va="top", fontsize=6, color=col,
            clip_on=False)
OUT = HERE.parent / "fig_jump_vertical.pdf"
fig.savefig(OUT, dpi=300)
if ARGS.png:
    fig.savefig(ARGS.png, dpi=250)
print({k: (J[k]["apex_com_z_m"], J[k]["rise_m"]) for k in ("elastic", "rigid")}, "wrote", OUT)
