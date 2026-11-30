"""Supplementary Fig. S10: the tracked jump of each tendon version, pelvis height, triceps surae activation and tendon energy
(fig_jumppair.pdf). The jump panel of the paper's make_fig_tendon_1121.py (the paper's figure source) as its own script,
code unchanged but for one line: the reference clip's pelvis height is read from its own file (data/tendon_1121/jump_clip_pelvis_z.csv,
external: the clip is AMASS data, which this repository does not redistribute) instead of a column of jump_elastic.csv. The script's
other figure (fig_tendongait.pdf) and the human data it loads are not part of this figure.

Data: data/tendon_1121/jump_elastic.csv, jump_rigid.csv: the tracked jump at the final checkpoint, one row per 10 ms control step:
pelvis height, the six triceps surae activations and tendon elastic energy (whole body, triceps surae, knee extensors; zero for rigid
tendons by construction); data/tendon_1121/jump_clip_pelvis_z.csv (external): the reference clip's pelvis height at the same steps.

Run: uv run --no-project --with matplotlib,numpy python -I make_fig_jumppair.py [--png DIR]
Output: fig_jumppair.pdf (next to this folder's README; paper/fig_jumppair.pdf is the paper's file)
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
from paper_style import COMPLIANT, GRID, INK, INK2, REF, RIGID, SIG, SIG_DARK  # noqa: E402

D = HERE / "data" / "tendon_1121"
FIGS = HERE.parent

ap = argparse.ArgumentParser()
ap.add_argument("--png", type=Path, default=None)
ARGS = ap.parse_args()

plt.rcParams.update({
    "font.size": 6.5, "font.family": "sans-serif", "pdf.fonttype": 42, "text.usetex": True,
    "text.latex.preamble": r"\usepackage[T1]{fontenc}\usepackage[tt=false, type1=true]{libertine}"
                           r"\usepackage[libertine]{newtxmath}",
    "axes.edgecolor": INK2, "axes.linewidth": 0.6, "xtick.color": INK2, "ytick.color": INK2,
    "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.major.size": 2, "ytick.major.size": 2,
    "axes.labelcolor": INK, "axes.spines.top": False, "axes.spines.right": False,
})
STYLE = {"elastic": (SIG, COMPLIANT, "elastic tendons"), "rigid": (SIG_DARK, RIGID, "rigid tendons")}


def read(path):
    rows = list(csv.DictReader(open(path, encoding="utf8")))
    out = {}
    for k in rows[0]:
        vals = [r[k] for r in rows]
        if all(v != "" for v in vals):
            out[k] = np.array([float(v) for v in vals])
        else:
            out[k] = np.array([float(v) if v != "" else np.nan for v in vals])
    return out


# ------------------------------------------------------------------------------------------- tracked jump pair
J = {k: read(D / f"jump_{k}.csv") for k in ("elastic", "rigid")}
T0, T1 = 0.5, 2.0
fig, axes = plt.subplots(3, 1, figsize=(3.4, 3.5), sharex=True)
ax = axes[0]
t = J["elastic"]["t_s"]
clip = read(D / "jump_clip_pelvis_z.csv")["pelvis_z_clip_m"]   # the reference clip (external)
stand_clip = float(np.nanmedian(clip[:50]))
ax.plot(t, clip - stand_clip, color=REF, lw=0.8, ls=(0, (3, 1.5)), label="reference motion")
for k, (col, ls, name) in STYLE.items():
    y = J[k]["pelvis_z_m"]
    stand = float(np.nanmedian(y[:50]))
    ax.plot(J[k]["t_s"], y - stand, color=col, ls=ls, lw=1.1, label=name)
    yy = y - stand
    print(f"jump {k}: standing {stand:.4f} m, peak above standing {np.nanmax(yy):.4f} m at {J[k]['t_s'][np.nanargmax(yy)]:.2f} s")
print(f"jump clip: peak above standing {np.nanmax(clip - stand_clip):.4f} m")
ax.axhline(0, color=INK2, lw=0.3)
ax.set_ylabel("pelvis height above\nstanding (m)", labelpad=1)
ax.legend(loc="upper left", frameon=False, handlelength=2.2, labelspacing=0.25, fontsize=6)
ax = axes[1]
for k, (col, ls, name) in STYLE.items():
    ax.plot(J[k]["t_s"], J[k]["ts_act_mean"], color=col, ls=ls, lw=1.0)
ax.set_ylabel("triceps surae\nactivation", labelpad=1)
ax.set_ylim(0, 1.05)
ax = axes[2]
E = J["elastic"]
ax.plot(E["t_s"], E["U_whole_body_J"], color=SIG, lw=1.0, label="all tendons")
ax.plot(E["t_s"], E["U_triceps_surae_J"], color=SIG, lw=0.9, ls=(0, (4, 1.5)), label="triceps surae")
ax.plot(E["t_s"], E["U_knee_extensors_J"], color=SIG, lw=0.9, ls=(0, (1, 1.2)), label="knee extensors")
w = (E["t_s"] >= T0) & (E["t_s"] <= T1)
print(f"jump elastic tendon energy in {T0}-{T1} s: max {np.nanmax(E['U_whole_body_J'][w]):.1f} J, triceps surae max "
      f"{np.nanmax(E['U_triceps_surae_J'][w]):.1f} J")
ax.set_ylabel("tendon elastic\nenergy (J), elastic", labelpad=1)
ax.set_xlabel("time in the clip (s)", labelpad=1)
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 0.98), ncol=3, frameon=False, handlelength=1.8, columnspacing=1.0,
          borderaxespad=0.1, fontsize=6)
for a in axes:
    a.grid(True, color=GRID, lw=0.4)
    a.set_axisbelow(True)
ax.set_xlim(T0, T1)
fig.subplots_adjust(left=0.2, right=0.985, top=0.985, bottom=0.095, hspace=0.28)
fig.savefig(FIGS / "fig_jumppair.pdf")
if ARGS.png:
    fig.savefig(ARGS.png / "jumppair.png", dpi=220)
print("wrote fig_jumppair.pdf")
