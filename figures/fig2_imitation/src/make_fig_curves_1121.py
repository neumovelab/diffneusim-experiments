# Modified by the author from the paper's figure source.
# Later changes, main version only: "0.83 at"
# dropped, the 9.1 min label right below the open circle and the 17.8 min label below the diamond at the same height;
# muscle-supermimic drawn as the diamond alone, as in the legend; "RTX 4090" out of the legend (the caption names it).
"""Fig. speed, panel b: held-out return of the generalist imitation policy against training time on one RTX 4090.

Data: data/curves_1121/heldout_return_vs_trainer_minutes.csv, one row per evaluation (every 60 epochs) of five runs of
MuscleMimic's tracking task with the fast recipe (4,096 worlds, 32-step windows), Millard muscles with the source
parameters and the paper floor, 2026-11-21:
  elastic_s2/s3/s4   elastic tendons, seeds 2-4, to epoch 1,080 (the recipe's stop)
  elastic_long_s2    elastic tendons, seed 2 trained on to epoch 1,500; it repeats elastic_s2 up to epoch 1,080
  rigid_s2           rigid tendons, seed 2, to epoch 1,080
and data/curves_1121/heldout_return_geyer.csv: three seeds (2-4) with Geyer and Herr's law, same body, floor, recipe,
GPU and clock (2026-11-22). Line style marks the muscle law as in panel a (Geyer and Herr solid, Millard et al. dashed).
Return is muscle-supermimic's normalized return of the averaged policy on the 108 held-out KIT clips. Time is the
trainer's clock, without compilation and warm-up. The run trained on first passes MuscleMimic's 92.62 % success
(MuscleMimic's own scoring, not drawn) at epoch 1,320; that point is marked. muscle-supermimic's time to 0.83 is our run
on the same GPU (17.8 min, numbers.tex).

Main version (Fig. 2c): only the elastic Millard body, named "DiffNeuSim" (three thin seeds and
their mean); no Geyer-Herr, rigid-tendon or extended-seed lines, no star and no 92.62 % marker; muscle-supermimic is its preprint's
reported time to the return of 0.83 (8.9-9.0 min, MS-Human-700 on an RTX 5090; numbers.tex tMsmFastA/B, Supplementary Note 9), a
different body and GPU. --complete draws the earlier full version (both laws, rigid tendons, the extended seed, the star
and our muscle-supermimic run) for the supplement. Fonts 4, 6 and 8 pt only.

Run: uv run --no-project --with matplotlib,numpy python -I make_fig_curves_1121.py [--complete] [--png PATH]
Output: paper/figures/fig_curves_1121.pdf (main) or fig_curves_complete.pdf (--complete)
"""
import argparse
import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from paper_style import GEYER, GRID, INK, INK2, MILLARD, OTHER, SEED_ALPHA, SEED_LW, SIG, SIG_DARK  # noqa: E402

OUT = HERE.parent / "fig_curves_1121.pdf"
TARGET = 0.83
MSM_TO_TARGET = 17.8        # muscle-supermimic on MyoFullBody, our run on the same RTX 4090 (numbers.tex, tMsmFour)
CROSS_EPOCH = 1320          # first checkpoint at or above MuscleMimic's 92.62 % (the continued seed)

ap = argparse.ArgumentParser()
ap.add_argument("--png", type=Path, default=None)
ap.add_argument("--letter", default="c")   # Fig. 2c
ap.add_argument("--complete", action="store_true")
ap.add_argument("--out", type=Path, default=None)
ARGS = ap.parse_args()
if ARGS.complete:
    OUT = HERE.parent / "fig_curves_complete.pdf"
if ARGS.out:
    OUT = ARGS.out
MSM_RANGE = (16.3, 19.2)    # muscle-supermimic, our runs of its released version on the same RTX 4090 (tMsmFourLo/Hi)
MSM_PREPRINT = (8.9, 9.0)   # muscle-supermimic preprint, MS-Human-700, RTX 5090, time to 0.83 (numbers.tex tMsmFastA/B)

plt.rcParams.update({
    "font.size": 6, "font.family": "sans-serif", "xtick.labelsize": 6, "ytick.labelsize": 6, "legend.fontsize": 6, "pdf.fonttype": 42, "text.usetex": True,
    "text.latex.preamble": r"\usepackage[T1]{fontenc}\usepackage[tt=false, type1=true]{libertine}"
                           r"\usepackage[libertine]{newtxmath}",
    "axes.edgecolor": INK2, "axes.linewidth": 0.6, "xtick.color": INK2, "ytick.color": INK2,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "axes.labelcolor": INK,
})

runs = {}
for r in csv.DictReader(open(HERE / "data" / "curves_1121" / "heldout_return_vs_trainer_minutes.csv", encoding="utf8")):
    runs.setdefault(r["run"], []).append((int(r["epoch"]), float(r["trainer_min"]), float(r["heldout_norm_return"])))
for k in runs:
    runs[k].sort()
seeds = ["elastic_s2", "elastic_s3", "elastic_s4"]
epochs = [e for e, _, _ in runs[seeds[0]]]
assert all([e for e, _, _ in runs[s]] == epochs for s in seeds)
M = np.array([[t for _, t, _ in runs[s]] for s in seeds])
R = np.array([[y for _, _, y in runs[s]] for s in seeds])
m_t, m_r = M.mean(0), R.mean(0)
# the long run repeats seed 2 up to epoch 1,080
long = runs["elastic_long_s2"]
s2 = {e: y for e, _, y in runs["elastic_s2"]}
assert all(abs(s2[e] - y) < 2e-3 for e, _, y in long if e in s2), "long run does not repeat seed 2"


def crossing(ts, ys):
    i = int(np.argmax(np.asarray(ys) >= TARGET))
    assert i > 0 and ys[i] >= TARGET
    f = (TARGET - ys[i - 1]) / (ys[i] - ys[i - 1])
    return ts[i - 1] + f * (ts[i] - ts[i - 1])


if ARGS.complete:
    fig, ax = plt.subplots(figsize=(3.2, 1.85))
    # Geyer and Herr's law: same body, floor, recipe and GPU, seeds 2-4 (data/curves_1121/heldout_return_geyer.csv)
    gruns = {}
    for r in csv.DictReader(open(HERE / "data" / "curves_1121" / "heldout_return_geyer.csv", encoding="utf8")):
        gruns.setdefault(r["run"], []).append((int(r["epoch"]), float(r["trainer_min"]), float(r["heldout_norm_return"])))
    gseeds = ["geyer_s2", "geyer_s3", "geyer_s4"]
    for k in gseeds:
        gruns[k].sort()
        assert [e for e, _, _ in gruns[k]] == epochs
    GM = np.array([[t for _, t, _ in gruns[s]] for s in gseeds])
    GR = np.array([[y for _, _, y in gruns[s]] for s in gseeds])
    g_t, g_r = GM.mean(0), GR.mean(0)

    for i in range(3):
        ax.plot(M[i], R[i], color=SIG, lw=SEED_LW, ls=MILLARD, alpha=SEED_ALPHA + 0.15, zorder=2)
        ax.plot(GM[i], GR[i], color=SIG, lw=SEED_LW, ls=GEYER, alpha=SEED_ALPHA + 0.15, zorder=2)
    ax.plot(g_t, g_r, color=SIG, lw=1.4, ls=GEYER, zorder=3, label="Geyer--Herr, 3 seeds")
    ax.plot(m_t, m_r, color=SIG, lw=1.4, ls=MILLARD, zorder=3, label="Millard, 3 seeds")
    lt = [t for e, t, _ in long if e >= 1080]
    ly = [y for e, _, y in long if e >= 1080]
    ax.plot(lt, ly, color=SIG, lw=1.0, ls=(0, (1.0, 1.2)), zorder=3, label="Millard, seed 2 extended")
    rt = [t for _, t, _ in runs["rigid_s2"]]
    ry = [y for _, _, y in runs["rigid_s2"]]
    ax.plot(rt, ry, color=OTHER, lw=1.1, ls=(0, (5, 1.5, 1, 1.5)), zorder=3, label="Millard, rigid tendons")

    tx = crossing(m_t, m_r)
    gx = crossing(g_t, g_r)
    ax.axhline(TARGET, color=INK2, lw=0.5, ls="--", zorder=1)
    ax.scatter([tx, gx], [TARGET, TARGET], s=16, facecolors="white", edgecolors=SIG, linewidths=0.9, zorder=4)
    ax.annotate(rf"{TARGET} at {gx:.1f}" + "\n" + rf"and {tx:.1f} min", (tx, TARGET), xytext=(10.8, 0.745), textcoords="data", ha="left",
                fontsize=6, color=SIG_DARK, arrowprops=dict(arrowstyle="-", lw=0.4, color=SIG_DARK))
    ax.annotate("", (gx, TARGET), xytext=(10.6, 0.77), textcoords="data",
                arrowprops=dict(arrowstyle="-", lw=0.4, color=SIG_DARK))
    ax.scatter([MSM_TO_TARGET], [TARGET], marker="D", s=14, color=OTHER, zorder=4,
               label=rf"muscle-supermimic, {MSM_TO_TARGET:.1f} min")
    (ct, cy), = [(t, y) for e, t, y in long if e == CROSS_EPOCH]
    ax.scatter([ct], [cy], marker="*", s=34, color=SIG_DARK, zorder=5)
    ax.annotate(rf"passes 92.62\,\% success at {ct:.1f} min", (ct, cy), xytext=(13.5, 0.928), textcoords="data",
                ha="right", fontsize=6, color=SIG_DARK, arrowprops=dict(arrowstyle="-", lw=0.4, color=SIG_DARK))

else:
    # main version: DiffNeuSim (the elastic Millard body) only
    fig, ax = plt.subplots(figsize=(2.7, 1.85))
    for i in range(3):
        ax.plot(M[i], R[i], color=SIG, lw=SEED_LW, alpha=SEED_ALPHA + 0.15, zorder=2)
    ax.plot(m_t, m_r, color=SIG, lw=1.4, zorder=3, label="DiffNeuSim")   # the GPU is in the caption
    tx = crossing(m_t, m_r)
    ax.axhline(TARGET, color=INK2, lw=0.5, ls="--", zorder=1)
    ax.scatter([tx], [TARGET], s=16, facecolors="white", edgecolors=SIG, linewidths=0.9, zorder=6)
    Y_LAB = TARGET - 0.028   # each time just below its marker, both at this height
    ax.text(tx, Y_LAB, rf"{tx:.1f} min", ha="center", va="top", fontsize=6, color=SIG_DARK, zorder=6)
    # muscle-supermimic reaches 0.83 at about the same time, so it is a vertical bar across the 0.83 line, visible above and
    # below our open circle (no "preprint" text, the two must be told apart)
    # mark muscle-supermimic's released version on the same GPU (17.8 min, range over its
    # runs), not the newer preprint's RTX 5090 time, which sat on top of ours
    # the diamond alone, as in the legend (the bar of its run range, 16.3 to 19.2 min, removed)
    ax.scatter([MSM_TO_TARGET], [TARGET], marker="D", s=14, color=OTHER, zorder=5, label="muscle-supermimic")
    ax.text(MSM_TO_TARGET, Y_LAB, rf"{MSM_TO_TARGET:.1f} min", ha="center", va="top", fontsize=6, color=INK2, zorder=6)
    (ct, cy), = [(t, y) for e, t, y in long if e == CROSS_EPOCH]
    # the 92.62 % success marker is in the supplement's complete version only
ax.set_xscale("log")
ax.set_xticks([1, 2, 5, 10, 20])
ax.set_xticklabels(["1", "2", "5", "10", "20"])
ax.minorticks_off()
ax.set_xlim(0.65, 25)
if ARGS.complete:
    ax.set_title("Held-out return", fontsize=8, pad=3)   # main title in the LaTeX heading
ax.set_ylim(0.45, 0.95)
ax.set_xlabel("training time (min, logarithmic)")
ax.set_ylabel("held-out return")
ax.spines[["top", "right"]].set_visible(False)
ax.grid(True, color=GRID, lw=0.5)
ax.set_axisbelow(True)
if ARGS.complete:
    ax.legend(loc="lower right", bbox_to_anchor=(1.03, 0.0), frameon=False, fontsize=4, handlelength=2.6, labelspacing=0.3)
else:
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 1.02), frameon=False, fontsize=6, handlelength=1.6,
              labelspacing=0.3)
if ARGS.complete:
    ax.text(-0.115, 1.0, rf"\textbf{{{ARGS.letter}}}", transform=ax.transAxes, fontsize=8, va="bottom", ha="left")

fig.subplots_adjust(left=0.15, right=0.98, top=0.88 if ARGS.complete else 0.96, bottom=0.2)   # as Fig. 2c
fig.savefig(OUT)
if ARGS.png:
    fig.savefig(ARGS.png, dpi=240)
print(f"DiffNeuSim (Millard elastic): mean of three seeds reaches {TARGET} at {tx:.2f} min; ends {m_r[-1]:.3f} at {m_t[-1]:.2f} min")
print(f"continued run passes 92.62 % at epoch {CROSS_EPOCH}, {ct:.2f} min")
print("wrote", OUT)
