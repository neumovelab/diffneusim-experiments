"""Supplementary figure: walking policies retrained with the activation weight of the walking reward cut from 10 to 1,
everything else unchanged, at commands 0.73, 1.23 and 1.73 m/s, seeds 3 and 4. Each is paired with the speed sweep's
policy of the same command and seed (weight 10).

Data: data/cot/u_ablation.csv, one row per pair.
  speed_*: measured speed over whole right strides; cot_F_*: gross cost of transport in the convention of
    fig_cot.pdf (Falisse et al.'s code of the Bhargava et al. model, 1.2 W/kg basal, whole strides).
  F_AM_W_*: activation plus maintenance heat of that model (W).
  mean_act_*: median over starts of the mean muscle activation in the analysis window, to three decimals as reported;
    panel c's changes from these rounded values differ from the unrounded ones by up to 2 points (58 against 56 %).
  gait_*: walk or run by the phase criterion of fig_cot.pdf.

Run: uv run --no-project --with matplotlib,numpy python -I make_fig_u_ablation.py [--png PATH]
Output: paper/figures/fig_u_ablation.pdf
"""
import argparse
import csv
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from paper_style import DASH, GRID, INK, INK2, SIG, SIG_DARK  # noqa: E402

OUT = HERE.parent / "fig_u_ablation.pdf"
ap = argparse.ArgumentParser()
ap.add_argument("--png", type=Path, default=None)
ARGS = ap.parse_args()

plt.rcParams.update({
    "font.size": 7, "font.family": "sans-serif", "pdf.fonttype": 42, "text.usetex": True,
    "text.latex.preamble": r"\usepackage[T1]{fontenc}\usepackage[tt=false, type1=true]{libertine}"
                           r"\usepackage[libertine]{newtxmath}",
    "axes.edgecolor": INK2, "axes.linewidth": 0.6, "xtick.color": INK2, "ytick.color": INK2,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "axes.labelcolor": INK,
})

R = list(csv.DictReader(open(HERE / "data" / "cot" / "u_ablation.csv", encoding="utf8")))
for r in R:
    for k in r:
        if not k.startswith("gait"):
            r[k] = float(r[k])
assert len(R) == 6
DODGE = {3: -0.025, 4: 0.025}
W10 = dict(marker="o", ms=3.6, color=SIG, ls="none", zorder=4)
W1 = dict(marker="^", ms=3.8, mfc="white", mec=SIG_DARK, mew=0.9, ls="none", zorder=4)

fig, (a, b, c) = plt.subplots(1, 3, figsize=(6.6, 2.1))
for ax in (a, b, c):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(True, color=GRID, lw=0.5)
    ax.set_axisbelow(True)


def paired(ax, key):
    for r in R:
        x = r["speed_cmd"] + DODGE[int(r["seed"])]
        ax.plot([x, x], [r[f"{key}_w10"], r[f"{key}_w1"]], color=INK2, lw=0.6, zorder=3)
        ax.plot([x], [r[f"{key}_w10"]], **W10)
        ax.plot([x], [r[f"{key}_w1"]], **W1)
    ax.set_xticks([0.73, 1.23, 1.73])
    ax.set_xlim(0.5, 1.95)
    ax.set_xlabel(r"commanded speed (m\,s$^{-1}$)")


paired(a, "cot_F")
a.set_ylabel(r"cost of transport (J\,kg$^{-1}$\,m$^{-1}$)")
a.set_ylim(2.2, 3.8)
a.legend(handles=[plt.Line2D([], [], label="activation weight 10", **W10),
                  plt.Line2D([], [], label="activation weight 1", **W1)],
         loc="upper right", frameon=False, fontsize=5.6, handletextpad=0.3)
a.text(-0.22, 1.0, r"\textbf{a}", transform=a.transAxes, fontsize=8, va="bottom")

paired(b, "mean_act")
b.set_ylabel("mean muscle activation")
b.set_ylim(0, 0.09)
b.text(-0.22, 1.0, r"\textbf{b}", transform=b.transAxes, fontsize=8, va="bottom")

da = np.array([100 * (r["mean_act_w1"] / r["mean_act_w10"] - 1) for r in R])
dc = np.array([100 * (r["cot_F_w1"] / r["cot_F_w10"] - 1) for r in R])
xx = np.array([0, 65])
c.plot(xx, xx, color=INK2, lw=0.7, ls=DASH, zorder=2)
c.text(62, 52, "cost in proportion", fontsize=5.6, color=INK2, ha="right", va="bottom", rotation=0)
c.axhline(0, color=INK2, lw=0.6, zorder=2)
c.plot(da, dc, "o", ms=3.6, color=SIG_DARK, ls="none", zorder=4)
c.set_xlim(0, 65)
c.set_ylim(-10, 65)
c.set_xlabel(r"change in mean activation (\%)")
c.set_ylabel(r"change in cost of transport (\%)")
c.text(-0.22, 1.0, r"\textbf{c}", transform=c.transAxes, fontsize=8, va="bottom")

fig.tight_layout(w_pad=1.2)
fig.savefig(OUT)
if ARGS.png:
    fig.savefig(ARGS.png, dpi=220)
for r, x, y in zip(R, da, dc):
    print(f"{r['speed_cmd']:.2f} s{int(r['seed'])}: activation {x:+.0f} %, cost {y:+.1f} %, gait {r['gait_w10']} -> {r['gait_w1']}")
print("wrote", OUT)
