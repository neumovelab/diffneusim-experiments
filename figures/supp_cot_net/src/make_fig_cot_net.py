"""Supplementary Fig. S7 (fig_cot_net.pdf): cost of transport against speed for the predictive walking and running policies, in the format of Bramble and
Lieberman (2004), Fig. 2b: walking as a curve over its speeds, running as a line over its speeds, on one axis.

Data: data/cot/cot_all_06MPa.csv and data/cot/cot_all_025MPa.csv, one row per policy, from the energy records of its
averaged policy (eight starts, control steps 500-999, 2 ms physics steps). Metabolic energy is computed after training
with the models of Bhargava et al. (2004) and Umberger et al. (2003), summed over all muscles, net of negative work as in
the papers, without a basal rate, per kilogram of body mass (84.3 kg) and metre travelled. Both models scale heat with
muscle mass: 0.6 MPa is the specific tension of the model's own force data (Rajagopal et al. 2016), 0.25 MPa the
convention of Umberger et al. and of the walking reward's metabolic term (leg muscles 2.4 times heavier).
Walking: data/cot/cot_speed_sweep.csv, the speed sweep of main-text Fig. 6 (0.70 m/s and 21 commanded speeds from 0.73
to 2.73 m/s, seeds 3 to 5; the selected seed per speed, the highest return, joined: filled circles walk, open squares
have in-phase potential and forward kinetic energy, running by the energy-phase criterion of Falisse et al. with a
flight phase only from about 2.5 m/s; the other seeds small open circles). Its net columns follow from each policy's energy components: the heat terms of both models scale
with muscle mass and the work term does not, so both mass conventions follow from one record.
Running: the running reward (main-text Eq. 5) with its forward push capped at the command (2.5, 3.75, 5.0 m/s); the
open diamond is the running policy whose speed was rewarded without a target.

Rows: muscle-mass convention; columns: energy model. Each panel has its own y-axis.

Run: uv run --no-project --with matplotlib,numpy python -I make_fig_cot_net.py [--png PATH]
Output: paper/figures/fig_cot_net.pdf (Supplementary Note 10)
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
from paper_style import DASH, GRID, INK, INK2, SIG, SIG_DARK  # noqa: E402

DATA = HERE / "data" / "cot"
OUT = HERE.parent / "fig_cot_net.pdf"
HUMAN_WALK_OPT = 1.3  # speed of the least cost per distance in human walking (Bramble and Lieberman 2004)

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


def load(name):
    rows = list(csv.DictReader(open(DATA / name, encoding="utf8")))
    for r in rows:
        for k in ("speed", "cot_bhar", "cot_umbe"):
            r[k] = float(r[k])
    return rows


TABLES = {"0.6": load("cot_all_06MPa.csv") + load("cot_more_06MPa.csv"),
          "0.25": load("cot_all_025MPa.csv") + load("cot_more_025MPa.csv")}
MODELS = [("cot_bhar", "Bhargava et al."), ("cot_umbe", "Umberger et al.")]
WALK = list(csv.DictReader(open(DATA / "cot_speed_sweep.csv", encoding="utf8")))
for r in WALK:
    for k in r:
        if k != "gait":
            r[k] = float(r[k])
SEL = sorted((r for r in WALK if r["selected"] == 1), key=lambda r: r["speed_cmd"])

fig, axes = plt.subplots(2, 2, figsize=(6.3, 4.3), sharex=True)
for i, (mpa, rows) in enumerate(TABLES.items()):
    tag = {"0.6": "06", "0.25": "025"}[mpa]
    run = sorted((r for r in rows if r["gait"] == "run"), key=lambda r: r["speed"])
    (free,) = [r for r in rows if r["label"] == "sprint, elastic tendons"]
    for j, (key, model) in enumerate(MODELS):
        ax = axes[i, j]
        ax.axvline(HUMAN_WALK_OPT, color=INK2, lw=0.6, ls=(0, (1.0, 1.5)), zorder=1)
        wkey = f"{key}_{tag}"
        oth = [r for r in WALK if r["selected"] == 0]
        ax.plot([r["speed_strides"] for r in oth], [r[wkey] for r in oth], "o", mfc="white", mec=SIG, mew=0.5, ms=2.2,
                zorder=3, alpha=0.6)
        sw = [r for r in SEL if r["gait"] == "walk"]
        sr = [r for r in SEL if r["gait"] == "run"]
        ax.plot([r["speed_strides"] for r in sw], [r[wkey] for r in sw], "-o", color=SIG, lw=1.0, ms=3.0, zorder=4,
                label="walking, speed sweep")
        ax.plot([r["speed_strides"] for r in sr], [r[wkey] for r in sr], "-s", color=SIG, mfc="white", lw=1.0, ms=3.0,
                zorder=4, label="in-phase energies, speed sweep")
        walk = WALK
        ax.plot([r["speed"] for r in run], [r[key] for r in run], ls=DASH, marker="^", color=SIG, lw=1.2, ms=4.0,
                zorder=3, label="running, commanded speed")
        ax.plot([free["speed"]], [free[key]], marker="D", ms=3.6, mfc="white", mec=SIG, mew=1.0, ls="none", zorder=3,
                label="running, speed rewarded")
        ys = [r[wkey] for r in walk] + [r[key] for r in run] + [free[key]]
        lo, hi = min(ys), max(ys)
        pad = 0.12 * (hi - lo)
        ax.set_ylim(max(0.0, lo - 2 * pad), hi + pad)
        ax.set_xlim(0.4, 6.7)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(True, color=GRID, lw=0.5)
        ax.set_axisbelow(True)
        ax.set_title(rf"{model}, muscle mass at {mpa}\,MPa", loc="left", fontsize=7.5, color=INK)
        if j == 0:
            ax.set_ylabel(r"cost of transport (J\,kg$^{-1}$\,m$^{-1}$)")
        if i == 1:
            ax.set_xlabel(r"speed (m\,s$^{-1}$)")
        if i == 0 and j == 0:
            ax.text(HUMAN_WALK_OPT + 0.08, hi + 0.6 * pad, "human walking optimum", fontsize=6, color=INK2, va="top")
axes[0, 1].legend(loc="lower right", frameon=False, fontsize=6.3, handlelength=2.4, labelcolor=SIG_DARK)
fig.tight_layout(h_pad=1.0, w_pad=1.2)
fig.savefig(OUT)
if ARGS.png:
    fig.savefig(ARGS.png, dpi=220)
print("wrote", OUT)
