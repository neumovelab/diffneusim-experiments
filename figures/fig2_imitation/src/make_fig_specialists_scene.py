# Modified by the author from the paper's figure source.
# Later change: the 360 jumping kick label
# moved right, so that it is not read as the pick-up's.
"""Fig. 2b: the four specialists in ONE perspective scene (one render, camera 30.5 degrees down;
pick-up back left, 360 jumping kick back right, dance jump on the middle diagonal, handstand kick-up in front), strobes
faint (older) to opaque (newest), no overlap (data/renders/gallery_1121/onespace_1124/fig2b_specialists.png, 2298 x 1500,
no text). Each group gets its label in the empty box the render left for it (fig2b_label_anchors.csv): the motion's name
and its fine-tuning time from the generalist (Supplementary Table S12; two of the four do not learn from scratch within
600 s, so the fine-tuning times are the ones that apply).

Dynamic version: one perspective camera 17 degrees down with a 55-degree vertical field of
view, the handstand kick-up large in front, the 360 jumping kick in the mid-ground, the dance jump behind and the
pick-up small far back (fig2b_specialists_dyn2.png, 2800 x 1220, and fig2b_label_anchors_dyn2.csv). The earlier
static render stays in the folder.

Run: uv run --no-project --with matplotlib,numpy,pillow python -I make_fig_specialists_scene.py [--png PATH]
Output: paper/figures/fig_specialists_scene.pdf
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
from PIL import Image

ap = argparse.ArgumentParser()
ap.add_argument("--png", type=Path, default=None)
ARGS = ap.parse_args()
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from paper_style import INK, INK2  # noqa: E402

D = HERE / "data" / "renders" / "gallery_1121" / "onespace_1124"
SUMS = dict(reversed(l.replace("*", "").split(maxsplit=1)) for l in (D / "SHA256SUMS").read_text().splitlines())
for f in ("fig2b_specialists_dyn2.png", "fig2b_label_anchors_dyn2.csv"):
    assert hashlib.sha256((D / f).read_bytes()).hexdigest() == SUMS[f], f
im = np.asarray(Image.open(D / "fig2b_specialists_dyn2.png").convert("RGB"))
# the empty band above the labels is cut; it must hold no body pixel
CROP_Y0 = 240   # the pick-up and dance labels lowered, so the image is cut shorter
assert im[:CROP_Y0].min() > 240, "a body reaches into the cropped band"
im = im[CROP_Y0:]
H, W = im.shape[:2]
A = list(csv.DictReader(open(D / "fig2b_label_anchors_dyn2.csv", encoding="utf8")))
# fine-tuning time from the generalist, to the first of three successive completing checkpoints (Table S12, H200)
FT = {"dance": "6.0 min", "pickup": "9.5 min", "handstand": "68.4 min", "kick": "144 min"}   # minutes throughout
NAME = {"dance": "dance jump", "pickup": "pick-up", "handstand": "handstand kick-up", "kick": r"360$^\circ$ jumping kick"}
plt.rcParams.update({
    "font.size": 7, "font.family": "sans-serif", "pdf.fonttype": 42, "text.usetex": True,
    "text.latex.preamble": r"\usepackage[T1]{fontenc}\usepackage[tt=false, type1=true]{libertine}"
                           r"\usepackage[libertine]{newtxmath}",
})
TW = 6.5
fig = plt.figure(figsize=(TW, TW * H / W))
ax = fig.add_axes([0, 0, 1, 1])
ax.imshow(im, interpolation="lanczos")
ax.set_xlim(0, W)
ax.set_ylim(H, 0)
ax.axis("off")
# label centres moved by the author: the 360 kick lower left, in the
# empty space above its middle ghosts; render px of THIS render only (re-place them when the render changes)
MOVED = {"kick": (1235, 318), "pickup": (418, 330), "dance": (2490, 300)}   # pick-up and dance just above their bodies;
# the 360 kick moved right, over its own mid-ground bodies, off the end of the pick-up
assert SUMS["fig2b_specialists_dyn2.png"].startswith("c669c19e718bcf5c"), "new render: re-place the MOVED labels"
for a in A:
    g = a["group"]
    x0, y0, x1, y1 = (float(a[k]) for k in ("label_box_x0", "label_box_y0", "label_box_x1", "label_box_y1"))
    if g in MOVED:
        cx, cy = MOVED[g]
        x0, x1, y0, y1 = cx - 1, cx + 1, cy - 1, cy + 1
    y0, y1 = y0 - CROP_Y0, y1 - CROP_Y0
    ax.text((x0 + x1) / 2, (y0 + y1) / 2 - 14 * W / 2298, rf"\textbf{{{NAME[g]}}}", ha="center", va="center", fontsize=8, color=INK)
    ax.text((x0 + x1) / 2, (y0 + y1) / 2 + 26 * W / 2298, f"fine-tuned in {FT[g]}", ha="center", va="center", fontsize=6,
            color=INK2)
OUT = HERE.parent / "fig_specialists_scene.pdf"
fig.savefig(OUT, dpi=300)
if ARGS.png:
    fig.savefig(ARGS.png, dpi=150)
print("wrote", OUT)
