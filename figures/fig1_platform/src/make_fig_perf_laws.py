# Modified by the author from the paper's figure source.
"""Fig. perf (panel a of Fig. speed): environment steps per second against the number of parallel worlds on one RTX 4090,
for DiffNeuSim's forward step and its forward step with gradients with each muscle law (Millard et al. and Geyer and
Herr, the same source muscles, body, floor and states), against MuJoCo Warp's forward step of MuscleMimic's MyoFullBody.

Data:
  data/perf_laws/step_time_both_laws.csv   our time per environment step (10 ms, five 2 ms physics steps), medians of
                                           three processes, timed 2026-11-21 on one RTX 4090 at an SM clock of 2,820 MHz
  data/perf/mujoco_warp_world_sweep.csv    MuJoCo Warp's forward step, timed on a second RTX 4090 machine
The two machines differ slightly: the same control case (the earlier body) took 0.967 times as long forward and 0.968
times with gradients on ours, so our times are divided by these factors to put them on MuJoCo Warp's machine.
MuJoCo Warp has no timing at 8,192 worlds (CUDA graph creation fails with the 24 GB card full).

Main-text Fig. 1c: the law of every result only, named DiffNeuSim; --both writes the earlier
two-law version (Millard et al. and Geyer and Herr) for the supplement. Fonts 8 / 6 / 4 pt only.

Run: uv run --no-project --with matplotlib,numpy python -I make_fig_perf_laws.py [--both] [--png PATH]
Output: paper/figures/fig_perf_laws.pdf (or fig_perf_laws_bothlaws.pdf with --both), and the ratios to MuJoCo Warp at
4,096 worlds, printed.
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

HOST = {"forward": 0.967, "gradient": 0.968}

ap = argparse.ArgumentParser()
ap.add_argument("--png", type=Path, default=None)
ap.add_argument("--letter", default="c")   # Fig. 1c (was Fig. 2a)
ap.add_argument("--both", action="store_true")   # the two-law version, for the supplement
ARGS = ap.parse_args()
OUT = HERE.parent / ("fig_perf_laws_bothlaws.pdf" if ARGS.both else "fig_perf_laws.pdf")

plt.rcParams.update({
    "font.size": 6, "font.family": "sans-serif", "pdf.fonttype": 42, "text.usetex": True,
    "text.latex.preamble": r"\usepackage[T1]{fontenc}\usepackage[tt=false, type1=true]{libertine}"
                           r"\usepackage[libertine]{newtxmath}",
    "axes.edgecolor": INK2, "axes.linewidth": 0.6, "xtick.color": INK2, "ytick.color": INK2,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "axes.labelcolor": INK,
    "xtick.labelsize": 6, "ytick.labelsize": 6, "axes.labelsize": 6,
})

ours = {}
for r in csv.DictReader(open(HERE / "data" / "perf_laws" / "step_time_both_laws.csv", encoding="utf8")):
    ours.setdefault((r["law"], r["arm"]), {})[int(r["worlds"])] = float(r["ms_per_env_step"]) / HOST[r["arm"]]
warp = {}
for r in csv.DictReader(open(HERE / "data" / "perf" / "mujoco_warp_world_sweep.csv", encoding="utf8")):
    if r["ms_per_control_step"]:
        assert r["clock_verdict"].startswith("ok"), r
        warp[int(r["worlds"])] = float(r["ms_per_control_step"])
assert sorted(warp) == [512, 1024, 2048, 4096], warp


def rate(table):
    ns = sorted(table)
    return ns, [n / (table[n] * 1e-3) / 1e6 for n in ns]   # million environment steps per second


fig, ax = plt.subplots(figsize=(2.15, 2.3))
STYLE = ({"millard": (MILLARD, "Millard"), "geyer": (GEYER, "Geyer--Herr")} if ARGS.both
         else {"millard": ("-", "DiffNeuSim")})
for law, (ls, name) in STYLE.items():
    for arm, mk, mfc in (("forward", "o", SIG), ("gradient", "s", "white")):
        ns, ys = rate(ours[(law, arm)])
        lab = rf"{name}, {'forward' if arm == 'forward' else 'with gradients'}"
        ax.plot(ns, ys, ls=ls, marker=mk, ms=3.4, mfc=mfc, mec=SIG, color=SIG, lw=1.1, label=lab, zorder=3)
ns, ys = rate(warp)
ax.plot(ns, ys, "-^", color=OTHER, ms=3.4, lw=1.1, label="MuJoCo Warp, forward", zorder=2)
ax.set_xscale("log", base=2)
ax.set_yscale("log")
ax.set_xticks([512, 1024, 2048, 4096, 8192])
ax.set_xticklabels(["512", "1,024", "2,048", "4,096", "8,192"])
ax.set_xlabel("parallel worlds")
ax.set_ylabel(r"environment steps per second (millions)", labelpad=1)
ax.spines[["top", "right"]].set_visible(False)
ax.grid(True, which="major", color=GRID, lw=0.5)
ax.set_axisbelow(True)
YT = [0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0]
ax.set_yticks(YT)
ax.set_yticklabels([f"{v:g}" for v in YT])
ax.minorticks_off()
ax.set_ylim(0.01, 1.6)

n = 4096
report = {}
for law in STYLE:
    for arm in ("forward", "gradient"):
        report[(law, arm)] = warp[n] / ours[(law, arm)][n]
w_rate = n / (warp[n] * 1e-3) / 1e6
# the ratio to MuJoCo Warp's forward step at 4,096 worlds, beside each of the four curves
OFFSET = ({("geyer", "forward"): 3, ("millard", "forward"): -6, ("geyer", "gradient"): 3, ("millard", "gradient"): -6}
          if ARGS.both else {("millard", "forward"): -5, ("millard", "gradient"): -5})
for (law, arm), dy in OFFSET.items():
    y = n / (ours[(law, arm)][n] * 1e-3) / 1e6
    ax.annotate(rf"{report[(law, arm)]:.0f}$\times$", (n, y), xytext=(-2, dy), textcoords="offset points", fontsize=6,
                color=SIG_DARK, ha="right", va="center")
# a heading beside the letter, as for Fig. 1a and b (8 pt, 2.21 in from the bottom)
fig.text(0.02, 2.21 / 2.3, rf"\textbf{{{ARGS.letter}}}\ \ Simulation throughput", fontsize=8, va="center", ha="left")
ax.legend(loc="lower right", bbox_to_anchor=(1.03, 0.2), frameon=False, fontsize=4 if ARGS.both else 6,
          handlelength=3.4 if ARGS.both else 2.2, labelspacing=0.3)
fig.subplots_adjust(left=0.2, right=0.97, top=0.89, bottom=0.17)   # below the heading
fig.savefig(OUT)
if ARGS.png:
    fig.savefig(ARGS.png, dpi=240)
for (law, arm), v in report.items():
    print(f"{law:8s} {arm:9s} {v:.1f}x MuJoCo Warp's forward step at 4,096 worlds")
print("wrote", OUT)
