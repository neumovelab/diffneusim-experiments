# Copied by the author from the paper's figure source, with its render data. Changes: the "turn right" and "walk straight"
# labels a little left and lower and "wave both arms" a little lower, closer to their bodies (MOVE); output next to the
# figures folder.
"""Fig. 2a (a copy of make_fig_imitation_scene.py): the authors' note that "jump in place, push" and "punch, jump in
place" do not represent their motions (the policies pass without leaving the ground); those two groups are
replaced by turn right and walk straight (the one-clip benchmark's KIT_348_turn_right09 and KIT_8_WalkingStraightForwards09; set B,
the authors' choice, with turn right's snapshots 16% closer together and moved 0.95 m left at constant depth, so its
rightmost body clears the "walk sideways, run" label; set B3), re-rendered in the same pipeline
(the render's README, data/renders/gallery_1121/onespace_1127/README.md, "Set B3").

One-clip imitation from scratch, six policies in ONE perspective scene (one render, the
camera style of Fig. 2b; data/renders/gallery_1121/onespace_1127/fig2a_imitation_dyn.png, 2800 x 880, no text), strobes
faint (older) to opaque (newest), no overlap within a motion (two groups at the back partly hidden). Each group gets its
label in the empty box the render left for it (fig2a_label_anchors_dyn.csv): the motion's name and the time the policy
took to learn the clip from scratch on one RTX 4090 (the one-clip benchmark, Supplementary Table S8;
data/imitation_oneclip/oneclip_scratch_1123.csv, checked against the anchors here).

Run: uv run --no-project --with matplotlib,numpy,pillow python -I make_fig_imitation_scene_1127.py [--png PATH]
Output: fig_imitation_scene.pdf (next to this folder's README; paper/fig_imitation_scene.pdf is the paper's file)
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
ap.add_argument("--png-dpi", type=float, default=150.0)
ARGS = ap.parse_args()
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from paper_style import INK, INK2  # noqa: E402

D = HERE / "data" / "renders" / "gallery_1121" / "onespace_1127"
SUMS = dict(reversed(l.replace("*", "").split(maxsplit=1)) for l in (D / "SHA256SUMS").read_text().splitlines() if l)
for f in ("fig2a_imitation_dyn.png", "fig2a_label_anchors_dyn.csv"):
    assert hashlib.sha256((D / f).read_bytes()).hexdigest() == SUMS[f], f
im = np.asarray(Image.open(D / "fig2a_imitation_dyn.png").convert("RGB"))
H, W = im.shape[:2]
A = list(csv.DictReader(open(D / "fig2a_label_anchors_dyn.csv", encoding="utf8")))

# the from-scratch times must equal the benchmark's
CLIP = {"sidrun": "walksideways_running", "crouch": "crouchwalk_turntwist180", "turnr": "KIT_348_turn_right09",
        "walk": "KIT_8_WalkingStraightForwards09", "wave": "KIT_3_wave_both01", "walkrun": "KIT_205_walking_run03"}
B = {r["clip"]: r for r in csv.DictReader(open(HERE / "data" / "imitation_oneclip" / "oneclip_scratch_1123.csv",
                                                encoding="utf8"))}
for a in A:
    b = B[CLIP[a["group"]]]
    assert b["result"] == "pass" and float(b["seconds"]) == float(a["from_scratch_time_s"]), a["group"]
    assert int(b["epoch"]) == int(a["epoch"]), a["group"]

NAME = {"sidrun": "walk sideways, run", "crouch": r"crouch-walk, 180$^\circ$ turn", "turnr": "turn right",
        "walk": "walk straight", "wave": "wave both arms", "walkrun": "walk to run"}
plt.rcParams.update({
    "font.size": 6, "font.family": "sans-serif", "pdf.fonttype": 42, "text.usetex": True,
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
k = W / 2298   # label offsets were set on the 2298-px render of Fig. 2b
# label centres moved, in render px (2800 x 880), closer to their bodies
MOVE = {"turnr": (-80, 45), "walk": (-120, 40), "wave": (0, 40)}
for a in A:
    g = a["group"]
    x0, y0, x1, y1 = (float(a[c]) for c in ("label_box_x0", "label_box_y0", "label_box_x1", "label_box_y1"))
    dx, dy = MOVE.get(g, (0, 0))
    x0, x1, y0, y1 = x0 + dx, x1 + dx, y0 + dy, y1 + dy
    ax.text((x0 + x1) / 2, (y0 + y1) / 2 - 14 * k, rf"\textbf{{{NAME[g]}}}", ha="center", va="center", fontsize=8,
            color=INK)
    ax.text((x0 + x1) / 2, (y0 + y1) / 2 + 26 * k, f"learned in {float(a['from_scratch_time_s']):.0f} s", ha="center",
            va="center", fontsize=6, color=INK2)
OUT = HERE.parent / "fig_imitation_scene.pdf"
fig.savefig(OUT, dpi=300)
if ARGS.png:
    fig.savefig(ARGS.png, dpi=ARGS.png_dpi)
print("wrote", OUT)
