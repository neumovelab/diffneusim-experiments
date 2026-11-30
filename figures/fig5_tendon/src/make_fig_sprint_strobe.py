# Modified by the author from the paper's figure source.
"""Fig. 9b: the sprint of the elastic-tendon and the rigid-tendon body with the speed reward of Bolt reconstructed as
exactly as possible (R17 and its rigid twin, seed 1, epoch 2,000, mean actions, start 0), as strobes in ONE scene:
one orthographic camera 35 degrees above, the elastic body in the back lane (upper in the image),
the rigid body in the front lane (lower), tinted blue (#3A5FC8 at 48 %, the rigid colour of every figure), 2.0 m
apart, from one start line, at the same instants every 0.25 s from 1.50 to 4.00 s and at their TRUE positions
(data/renders/r17_scene_1124, README there). The arrow above the image belongs to the elastic lane and the one below
to the rigid lane, each from the pelvis at the first ghost to the pelvis at the last; at the right of each arrow, in large type, each
policy's steady speed (median over the 8 evaluation starts of each start's second-half forward speed, logged by
the training repository: 7.22 and 5.61 m/s); a
dotted line carries the rigid body's last position up to the elastic lane, where a bracket marks the elastic lead.

Cropped (panel b too elongated beside c): the image keeps x >= CROP_X0 px and fades to white
lane by lane just behind the trailing foot of each lane's 3.00 s ghost (FADE_E for the elastic lane above LANE_Y px,
FADE_R for the rigid lane below), so the ghosts from 3.00 to 4.00 s stay whole and earlier ghosts show only as faint
remains. The arrows start at the 3.00 s ghost of each lane.

Run: uv run --no-project --with matplotlib,numpy,pillow python -I make_fig_sprint_strobe.py [--png PATH]
Output: paper/figures/fig_sprint_strobe.pdf
"""
import argparse
import csv
import hashlib
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch
from PIL import Image

ap = argparse.ArgumentParser()
ap.add_argument("--png", type=Path, default=None)
ARGS = ap.parse_args()
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from paper_style import INK2, RIGID_C, SIG, SIG_DARK  # noqa: E402

D = HERE / "data" / "renders" / "r17_scene_1124"
STEM = "fig9b_FINAL_d_ortho_gap2p0_pitch35_rigidtint_blue"   # rigid tinted blue #3A5FC8 at 48 %
SUMS = dict(reversed(l.replace("*", "").split(maxsplit=1)) for l in (D / "SHA256SUMS").read_text().splitlines())
for f in (f"{STEM}.png", f"{STEM}.csv"):
    assert hashlib.sha256((D / f).read_bytes()).hexdigest() == SUMS[f], f
LANES = (("elastic", "elastic tendons", SIG, 7.22), ("rigid", "rigid tendons", RIGID_C, 5.61))

im = np.asarray(Image.open(D / f"{STEM}.png").convert("RGB")).astype(float) / 255.0
# the three earliest instants of each lane (1.50, 1.75, 2.00 s) cut off by a plain crop, so
# both lanes show the same 8 instants, 2.25 to 4.00 s. No column separates the lanes there: the elastic 2.00 s body
# ends at 1,052 px and the rigid 2.25 s body begins at 1,031 px (its rear toes), so the cut at 1,054 px clips those toe
# tips; the image is not faded
CROP_X0, T_FIRST = 1054, 2.25
im = im[:, CROP_X0:]
H, W = im.shape[:2]
rows = list(csv.DictReader(open(D / f"{STEM}.csv", encoding="utf8")))
assert all(float(r["extra_offset_m"]) == 0.0 for r in rows), "true positions only"
G = {k: [(float(r["t"]), float(r["true_x_m"]), float(r["canvas_x_px"]), float(r["canvas_y_px"])) for r in rows
         if r["lane"] == k] for k, *_ in LANES}
for k in G:
    assert G[k][0][0] == 1.50 and G[k][-1][0] == 4.00, k
    G[k] = [(t, x, cx - CROP_X0, cy) for t, x, cx, cy in G[k] if cx > CROP_X0]

plt.rcParams.update({
    "font.size": 6, "font.family": "sans-serif", "pdf.fonttype": 42, "text.usetex": True,
    "text.latex.preamble": r"\usepackage[T1]{fontenc}\usepackage[tt=false, type1=true]{libertine}"
                           r"\usepackage[libertine]{newtxmath}",
})
# panel b sits under a and left of c, so it is built narrower; short arrows; no distances or
# lead marker; the speed with cadence and stride (median over the eight starts, the same evaluation) for each lane
GAIT = {"elastic": (276, 3.11), "rigid": (252, 2.69)}
from decimal import ROUND_HALF_UP, Decimal
TW, RIGHT = 4.55, 0.0            # the image across the whole panel, text above and below
IMG_W = TW - RIGHT
IMG_H = IMG_W * H / W
TOP, BOT = 0.13, 0.13
FH = TOP + IMG_H + BOT
fig = plt.figure(figsize=(TW, FH))
ax = fig.add_axes([0, BOT / FH, IMG_W / TW, IMG_H / FH])
ax.imshow(im, extent=(0, W, H, 0), aspect="auto", interpolation="lanczos")
ax.set_xlim(0, W)
ax.set_ylim(H, 0)
ax.axis("off")
px_per_in = W / IMG_W
AUTHOR = {"elastic": ("4.6", "1.56"), "rigid": ("4.2", "1.35")}   # the author's values, checked below
for i, (k, lab, col, v) in enumerate(LANES):
    ya = G[k][-1][3]                        # the lane's pelvis height at its last ghost
    xa = W + 0.06 * px_per_in               # right of the image, beside the rightmost body (no arrows)
    cad, stride = GAIT[k]
    steps_s = f"{cad / 60:.1f}"
    step_len = str((Decimal(str(stride)) / 2).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))
    assert (steps_s, step_len) == AUTHOR[k], (k, steps_s, step_len)
    # one line per lane, the elastic lane's above the image and the rigid lane's below
    line = rf"\textbf{{{lab}}}, {v:.2f}\,m/s, {steps_s} steps/s, step length: {step_len}\,m"
    ax.text(0, -0.05 * px_per_in if i == 0 else H + 0.05 * px_per_in, line, ha="left",
            va="bottom" if i == 0 else "top", fontsize=6, color=col, clip_on=False)
OUT = HERE.parent / "fig_sprint_strobe.pdf"
fig.savefig(OUT, dpi=300)
if ARGS.png:
    fig.savefig(ARGS.png, dpi=200)
for k, *_ in LANES:
    (t0, x0, *_), (t1, x1, *_) = G[k][0], G[k][-1]
    print(f"{k}: {x1 - x0:.2f} m from {t0:.2f} to {t1:.2f} s, window mean {(x1 - x0) / (t1 - t0):.2f} m/s")
print(f"wrote {OUT}")
