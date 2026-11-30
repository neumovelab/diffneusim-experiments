# Modified by the author from the paper's figure source.
"""Fig. 9a, compact (Fig. 9 = a walking plots, with c the jump apex pair to its right and b the
sprint strobe below): walking with elastic and with rigid tendons against Ton and Song's human references, three
kinematic, three kinetic and three activation panels, and beside them the RMSE totals of each group for the reflex
model (read from Ton and Song's Fig. 2), the elastic and the rigid walk. The totals are computed over the same variables
as the full figure (make_fig_predwalk_ton.py --tendon): kinematics trunk, hip, knee, ankle; kinetics both ground forces
and three moments; all nine activations, so they equal that figure's bars.

Data: data/tendon_1121/walk_elastic.csv, walk_rigid.csv, gait_meta.csv; data/predwalk_ton/human_ton2026.npz and
ton2026_fig2_reflex_rmse.csv. Colours: SIG elastic, RIGID_C rigid (the tint of the rigid renders), grey human.

Run: uv run --no-project --with matplotlib,numpy python -I make_fig_tendonwalk_compact.py [--png PATH]
Output: paper/figures/fig_tendonwalk_compact.pdf
"""
import argparse
import csv
import sys
from pathlib import Path

import matplotlib
import matplotlib.patches

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--png", type=Path, default=None)
ARGS = ap.parse_args()
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from paper_style import INK, INK2, RIGID_C, SIG  # noqa: E402

HUMAN_C, REFLEX_C = "#bdbdbd", "#c0504d"
PCT = np.linspace(0, 100, 101)
D = HERE / "data" / "tendon_1121"
meta = {r["run"]: r for r in csv.DictReader(open(D / "gait_meta.csv", encoding="utf8"))}
MUS = ("HFL", "GLU", "HAM", "RF", "VAS", "BFSH", "GAS", "SOL", "TA")
COLS = {"trunk": "trunk_pitch_deg_mean", "hip": "hip_flex_deg_mean", "knee": "knee_flex_deg_mean",
        "ankle": "ankle_dorsi_deg_mean", "grf_x": "grf_ap_pctbw_mean", "grf_y": "grf_v_pctbw_mean",
        "mom_hip": "M_hip_pctbwl_mean", "mom_knee": "M_knee_pctbwl_mean", "mom_ankle": "M_ankle_pctbwl_mean"}


def load(run):
    rows = list(csv.DictReader(open(D / f"{run}.csv", encoding="utf8")))
    Z = {k: np.array([float(r[k]) for r in rows]) for k in rows[0]}
    assert np.allclose(Z["pct"], PCT)
    m = {k: Z[c] for k, c in COLS.items()}
    m.update({f"act_{x}": Z[f"act_{x}_mean"] for x in MUS})
    m["toe_off"] = float(meta[run]["toe_off_pct"])
    return m


SIMS = (("elastic", SIG, load("walk_elastic")), ("rigid", RIGID_C, load("walk_rigid")))
H = np.load(HERE / "data" / "predwalk_ton" / "human_ton2026.npz")
human, band = {}, {}
for k in ("trunk", "hip", "knee", "ankle"):
    human[k], band[k] = H[f"kin_{k}_mean"], (H[f"kin_{k}_lo"], H[f"kin_{k}_hi"])
for k in ("grf_x", "grf_y", "mom_hip", "mom_knee", "mom_ankle"):
    human[k], band[k] = H[f"{k}_mean"], (H[f"{k}_lo"], H[f"{k}_hi"])
human.update({f"act_{x}": H[f"emg_{x}"] for x in MUS})
READ = {}
for r in csv.DictReader(open(HERE / "data" / "predwalk_ton" / "ton2026_fig2_reflex_rmse.csv", encoding="utf8")):
    READ.setdefault(r["column"], []).append(float(r["rmse"]))
GROUPS = (("kinematics", ["trunk", "hip", "knee", "ankle"], r"($^\circ$)"),
          ("kinetics", ["grf_x", "grf_y", "mom_hip", "mom_knee", "mom_ankle"], ""),
          ("activations", [f"act_{x}" for x in MUS], ""))
rmse = lambda S, k: float(np.sqrt(np.mean((S[k] - human[k]) ** 2)))  # noqa: E731

plt.rcParams.update({
    "font.size": 6, "font.family": "sans-serif", "pdf.fonttype": 42, "text.usetex": True,
    "text.latex.preamble": r"\usepackage[T1]{fontenc}\usepackage[tt=false, type1=true]{libertine}"
                           r"\usepackage[libertine]{newtxmath}",
    "axes.edgecolor": INK2, "axes.linewidth": 0.5, "xtick.color": INK2, "ytick.color": INK2,
    "xtick.labelsize": 4, "ytick.labelsize": 4, "xtick.major.width": 0.4, "ytick.major.width": 0.4,
    "xtick.major.size": 1.6, "ytick.major.size": 1.6, "axes.labelcolor": INK,
    "axes.spines.top": False, "axes.spines.right": False,
})
# five panels in one row (knee and ankle angle and moment, soleus activation), no RMSE; the
# full comparison is Supplementary Fig. S9 (make_fig_predwalk_ton.py --tendon)
W, FH = 4.55, 1.42          # one row at the width of Fig. 5b, legend below
fig = plt.figure(figsize=(W, FH))
PANELS = (("knee", r"knee angle ($^\circ$)", (-10, 80)), ("mom_knee", "knee moment\n" + r"(\%BW$\cdot$LL)", (-10, 10)),
          ("ankle", r"ankle angle ($^\circ$)", (-30, 20)), ("mom_ankle", "ankle moment\n" + r"(\%BW$\cdot$LL)", (-5, 20)),
          ("act_SOL", "soleus\nactivation", (0, 1)))   # two-line titles in the narrower panels
X0, PW, PG = 0.24, 0.72, 0.19            # inches: left edge, panel width, gap (narrower)
Y0, PH = 0.44, 0.66
for j, (key, lab, lim) in enumerate(PANELS):
    ax = fig.add_axes([(X0 + j * (PW + PG)) / W, Y0 / FH, PW / W, PH / FH])
    if key in band:
        ax.fill_between(PCT, band[key][0], band[key][1], color=HUMAN_C, alpha=0.45, lw=0)
    ax.plot(PCT, human[key], color=HUMAN_C, lw=1.0)
    for name, col, S in SIMS[::-1]:
        st = PCT <= S["toe_off"]
        ax.plot(PCT[st], S[key][st], color=col, lw=1.0)
        ax.plot(PCT[PCT >= S["toe_off"] - 1], S[key][PCT >= S["toe_off"] - 1], color=col, lw=1.0, ls=(0, (1, 1.1)))
    ax.set_xlim(0, 100)
    ax.set_ylim(*lim)
    ax.set_xticks([0, 50, 100])
    ax.set_xlabel(r"gait cycle (\%)", labelpad=0.5, fontsize=6)
    ax.set_title(lab, fontsize=6, pad=1.5, color=INK, linespacing=1.0)
numbers = []
for gname, keys, unit in GROUPS:
    vals = [sum(READ[gname])] + [sum(rmse(S, k) for k in keys) for _, _, S in SIMS]
    numbers.append(f"{gname}: reflex {vals[0]:.3f}, elastic {vals[1]:.3f}, rigid {vals[2]:.3f} (not drawn)")
# the human entry drawn as its band with the mean line, as in Figs. 3 and 4
fig.legend(handles=[(matplotlib.patches.Patch(facecolor=HUMAN_C, alpha=0.45, lw=0),
                     plt.Line2D([], [], color=HUMAN_C, lw=1.1)),
                    plt.Line2D([], [], color=SIG, lw=1.4),
                    plt.Line2D([], [], color=RIGID_C, lw=1.4)],
           labels=["human", rf"elastic tendons, {float(meta['walk_elastic']['speed_m_s']):.2f}\,m/s",
                   rf"rigid tendons, {float(meta['walk_rigid']['speed_m_s']):.2f}\,m/s"],
           loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=3, frameon=False, fontsize=6,
           handlelength=1.6, columnspacing=1.2, borderaxespad=0.1)
OUT = HERE.parent / "fig_tendonwalk_compact.pdf"
fig.savefig(OUT)
if ARGS.png:
    fig.savefig(ARGS.png, dpi=250)
print("\n".join(numbers))
print("wrote", OUT)
