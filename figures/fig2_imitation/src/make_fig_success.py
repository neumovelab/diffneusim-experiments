# Modified by the author from the paper's figure source.
"""Fig. 2d: MuscleMimic's success rate on the 108 held-out KIT clips against training time, for DiffNeuSim and as
MuscleMimic reports it.

Data:
  data/curves_1121/success_rate_checkpoints.csv: DiffNeuSim checkpoints scored with MuscleMimic's code (three evaluation
    seeds, averaged), at the 0.83 crossing and at the recipe's last epoch (1,080) for three seeds of each muscle law, and
    for the Millard seed-2 run continued to epoch 1,500; time is the trainer's clock on one RTX 4090.
  data/curves_1121/musclemimic_reported_success.csv: MuscleMimic's reported success rates (arXiv 2603.25544: Table 3,
    two retargetings at 2 billion steps; Table 6, the ablation baseline at 2 billion steps; Table 2, the final model at
    15.87 billion steps), converted to time with its reported 20 h per billion environment steps on one H100.

Main version (Fig. 2d): DiffNeuSim only (the elastic Millard body, three seeds, at the 0.83 crossing
and the last epoch); no Geyer-Herr law, no continued run and no star. --complete draws the full version (both laws,
Geyer and Herr solid, Millard et al. dashed, the continued seed and the first checkpoint above 92.62 %) for the
supplement. Fonts 4, 6 and 8 pt only.

Run: uv run --no-project --with matplotlib,numpy python -I make_fig_success.py [--complete] [--png PATH]
Output: paper/figures/fig_success.pdf (main) or fig_success_complete.pdf (--complete)
"""
import argparse
import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from paper_style import GEYER, GRID, INK, INK2, MILLARD, OTHER, SIG, SIG_DARK  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--complete", action="store_true")
ap.add_argument("--letter", default="d")
ap.add_argument("--png", type=Path, default=None)
ARGS = ap.parse_args()

H_PER_BILLION = 20.0   # MuscleMimic, one H100 (its Sec. 2.1)
PASS = 92.62           # MuscleMimic's final success rate on the held-out clips
FIGSIZE = (3.2, 1.85) if ARGS.complete else (2.7, 1.85)   # printed size; the main one as wide as Fig. 2c
SMALL = 4 if ARGS.complete else 6

plt.rcParams.update({
    "font.size": 6, "xtick.labelsize": 6, "ytick.labelsize": 6, "font.family": "sans-serif", "pdf.fonttype": 42,
    "text.usetex": True,
    "text.latex.preamble": r"\usepackage[T1]{fontenc}\usepackage[tt=false, type1=true]{libertine}"
                           r"\usepackage[libertine]{newtxmath}",
    "axes.edgecolor": INK2, "axes.linewidth": 0.6, "xtick.color": INK2, "ytick.color": INK2,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "axes.labelcolor": INK,
})

ours = {}
for r in csv.DictReader(open(HERE / "data" / "curves_1121" / "success_rate_checkpoints.csv", encoding="utf8")):
    ours.setdefault(r["run"], []).append((int(r["epoch"]), float(r["trainer_min"]), float(r["success_pct"]), r["law"]))
mm = list(csv.DictReader(open(HERE / "data" / "curves_1121" / "musclemimic_reported_success.csv", encoding="utf8")))

fig, ax = plt.subplots(figsize=FIGSIZE)
ax.axhline(PASS, color=INK2, lw=0.5, ls="--", zorder=1)
for run, pts in sorted(ours.items()):
    pts.sort()
    law = pts[0][3]
    if not ARGS.complete and law != "millard":   # main: the three seeds and the continued seed 2
        continue
    if run == "elastic_long_s2" and ARGS.complete:
        ls, mk = (0, (1.0, 1.2)), "s"
    elif ARGS.complete:
        ls, mk = (GEYER, "o") if law == "geyer" else (MILLARD, "s")
    else:
        ls, mk = "-", "s"
    ax.plot([p[1] for p in pts], [p[2] for p in pts], color=SIG, ls=ls, lw=0.9, marker=mk, ms=2.8,
            mfc=SIG if law == "geyer" else "white", mec=SIG, mew=0.7, zorder=3)
first = min((p for pts in ours.values() for p in pts if p[2] >= PASS), key=lambda p: p[1])
if ARGS.complete:
    ax.scatter([first[1]], [first[2]], marker="*", s=40, color=SIG_DARK, zorder=5)   # first checkpoint above 92.62 %

# MuscleMimic: three reported settings at 2 billion steps, set side by side so their spreads do not overlap, and the final
# model; a dotted line joins the mean of the first three to the last
x2 = 2.0 * H_PER_BILLION * 60.0
x_final = 15.87 * H_PER_BILLION * 60.0
two = [r for r in mm if float(r["env_steps_billion"]) == 2.0]
(fin,) = [r for r in mm if float(r["env_steps_billion"]) != 2.0]
for r, f in zip(two, (0.8, 1.0, 1.25)):
    ax.errorbar([x2 * f], [float(r["success_pct"])], yerr=[float(r["sd_pct"])], fmt="^", ms=3.0, color=OTHER,
                elinewidth=0.5, capsize=1.0, zorder=3)
ax.errorbar([x_final], [float(fin["success_pct"])], yerr=[float(fin["sd_pct"])], fmt="^", ms=3.0, color=OTHER,
            elinewidth=0.5, capsize=1.0, zorder=3)
m2 = sum(float(r["success_pct"]) for r in two) / len(two)
ax.plot([x2, x_final], [m2, float(fin["success_pct"])], color=OTHER, lw=0.7, ls=(0, (1, 1.5)), zorder=2)
ax.text(x2, 90.9, "2 B steps", fontsize=SMALL, color=INK2, ha="center", va="bottom")
ax.text(x_final, PASS + 1.2, "15.9 B steps\n(final)", fontsize=SMALL, color=INK2, ha="center", va="bottom",
        linespacing=1.0)

ax.set_xscale("log")
ticks = [10, 60, 600, 6000]
ax.set_xticks(ticks, ["10 min", "1 h", "10 h", "100 h"])
ax.minorticks_off()
ax.set_xlim(4, 40000)
ax.set_ylim(70, 100)
ax.set_xlabel("training time (logarithmic)")
ax.set_ylabel(r"success rate (\%)")
if ARGS.complete:
    ax.set_title("Success on held-out clips", fontsize=8, pad=3)   # main title in the LaTeX heading
ax.spines[["top", "right"]].set_visible(False)
ax.grid(True, color=GRID, lw=0.5)
ax.set_axisbelow(True)
if ARGS.complete:
    h = [plt.Line2D([], [], color=SIG, ls=GEYER, marker="o", ms=2.8, lw=0.9, label="Geyer and Herr"),
         plt.Line2D([], [], color=SIG, ls=MILLARD, marker="s", ms=2.8, mfc="white", lw=0.9, label="Millard et al."),
         plt.Line2D([], [], color=SIG_DARK, ls="", marker="*", ms=5.5, label=r"first above 92.62\,\%"),
         plt.Line2D([], [], color=OTHER, ls=(0, (1, 1.5)), marker="^", ms=3.2, lw=0.7, label="MuscleMimic (H100)")]
    ax.legend(handles=h, loc="lower left", frameon=False, fontsize=4, handlelength=2.4, labelspacing=0.3)
else:
    h = [plt.Line2D([], [], color=SIG, ls="-", marker="s", ms=2.8, mfc="white", lw=0.9, label="DiffNeuSim"),
         plt.Line2D([], [], color=OTHER, ls=(0, (1, 1.5)), marker="^", ms=3.2, lw=0.7, label="MuscleMimic (H100)")]
    ax.legend(handles=h, loc="lower left", frameon=False, fontsize=6, handlelength=2.0, labelspacing=0.3)
# Supplementary Fig. S6b or Fig. 2d
if ARGS.complete:
    ax.text(-0.135, 1.0, r"\textbf{b}", transform=ax.transAxes, fontsize=8, va="bottom", ha="left")
fig.subplots_adjust(left=0.15, right=0.98, top=0.88 if ARGS.complete else 0.96, bottom=0.2)   # as Fig. 2b
out = HERE.parent / ("fig_success_complete.pdf" if ARGS.complete else "fig_success.pdf")
fig.savefig(out)
if ARGS.png:
    fig.savefig(ARGS.png, dpi=240)
print(f"first checkpoint at or above {PASS} %: {first[2]} % at {first[1]:.2f} min (epoch {first[0]})")
print("wrote", out)
