"""Fig. contact: the walking policy retrained on four foot-floor contact models, four seeds each.

Floors (only the 10 foot-floor contact pairs change; everything else, the reward and the commanded 1.3 m/s are the
paper's walking policy's):
  C0  the paper floor (soft first touch, calibrated to heel indentation; Supplementary Note 4)
  C2  MuJoCo's default contact on those pairs (solref [0.02, 1], solimp [0.9, 0.95, 0.001, 0.5, 2]), as in MuscleMimic
  C1  MuJoCo's default solimp with the paper floor's solref
  C3  the paper floor with the first-touch impedance solimp[0] raised from 0.01 to 0.5
Data (data/contact/, copied by the import script from the study's records; names neutral):
  contact_metrics.csv  one row per policy: verdict (walk, short-stride walk, shuffle, slide, failed), and over eight
                       starts: speed, cadence, stride, double support, cost of transport in Falisse et al.'s convention over
                       whole strides (cot_F_strides), friction work (W_t, J/kg/m), median slip per stance, first peak and
                       loading rate of the vertical ground force, heel indentation, knee angles, push-off.
  <floor>_s<seed>.csv  gait curves over the right gait cycle (101 points, mean over steady strides, sampled actions), same
                       reader and format as data/tendon_1121/walk_elastic.csv; C0_s4 is that file (the paper's walking
                       policy). curves_meta.csv gives each file's strides, speed, cadence and toe-off.
Human data: data/predwalk_ton/human_ton2026.npz (the references of Ton and Song's comparison, as in Fig. 5).
RMSE as in Fig. 5: per variable, the root mean square difference to the human mean over the cycle; summed per column.

Run: uv run --no-project --with matplotlib,numpy python -I make_fig_contact.py [--png PATH]
Output: paper/figures/fig_contact.pdf, and fig_contact_numbers.txt beside this script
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
from paper_style import DASH, DOT, GRID, INK, INK2, OTHER, SIG, SIG_DARK  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--png", type=Path, default=None)
ARGS = ap.parse_args()

D = HERE / "data" / "contact"
PCT = np.linspace(0.0, 100.0, 101)
HUMAN_C = "#bdbdbd"
FLOORS = [("C0", "paper floor"), ("C2", "MuJoCo default"), ("C1", "default solimp"), ("C3", r"first touch 0.5")]
STYLE = {"C0": (SIG, "-"), "C2": (SIG_DARK, DASH), "C1": (OTHER, DOT)}
MUS = ("HFL", "GLU", "HAM", "RF", "VAS", "BFSH", "GAS", "SOL", "TA")
KIN = ("trunk", "hip", "knee", "ankle")
KINE = ("grf_x", "grf_y", "mom_hip", "mom_knee", "mom_ankle")
COLS = {"trunk": "trunk_pitch_deg_mean", "hip": "hip_flex_deg_mean", "knee": "knee_flex_deg_mean",
        "ankle": "ankle_dorsi_deg_mean", "grf_x": "grf_ap_pctbw_mean", "grf_y": "grf_v_pctbw_mean",
        "mom_hip": "M_hip_pctbwl_mean", "mom_knee": "M_knee_pctbwl_mean", "mom_ankle": "M_ankle_pctbwl_mean"}
COLS.update({f"act_{m}": f"act_{m}_mean" for m in MUS})

plt.rcParams.update({
    "font.size": 6, "font.family": "sans-serif", "pdf.fonttype": 42, "text.usetex": True,
    "text.latex.preamble": r"\usepackage[T1]{fontenc}\usepackage[tt=false, type1=true]{libertine}"
                           r"\usepackage[libertine]{newtxmath}",
    "axes.edgecolor": INK2, "axes.linewidth": 0.6, "xtick.color": INK2, "ytick.color": INK2,
    "xtick.labelsize": 5.5, "ytick.labelsize": 5.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
    "xtick.major.size": 2, "ytick.major.size": 2, "axes.labelcolor": INK,
    "axes.spines.top": False, "axes.spines.right": False,
})

M = list(csv.DictReader(open(D / "contact_metrics.csv", encoding="utf8")))
for r in M:
    r["seed"] = int(r["seed"])
    for k in r:
        if k not in ("floor", "seed", "verdict", "survived"):
            r[k] = float(r[k]) if r[k] != "" else None
CM = {(r["floor"], int(r["seed"])): r for r in csv.DictReader(open(D / "curves_meta.csv", encoding="utf8"))}

H = np.load(HERE / "data" / "predwalk_ton" / "human_ton2026.npz")
human, band = {}, {}
for k in KIN:
    human[k], band[k] = H[f"kin_{k}_mean"], (H[f"kin_{k}_lo"], H[f"kin_{k}_hi"])
for k in KINE:
    human[k], band[k] = H[f"{k}_mean"], (H[f"{k}_lo"], H[f"{k}_hi"])
human.update({f"act_{m}": H[f"emg_{m}"] for m in MUS})


def curves(floor, seed):
    rows = list(csv.DictReader(open(D / f"{floor}_s{seed}.csv", encoding="utf8")))
    Z = {k: np.array([float(r[k]) for r in rows]) for k in rows[0]}
    assert np.allclose(Z["pct"], PCT)
    return {k: Z[c] for k, c in COLS.items()}


def rmse(S, keys):
    return sum(float(np.sqrt(np.mean((S[k] - human[k]) ** 2))) for k in keys)


# per-policy curves and RMSE, for every policy whose curves exist and that took steps (walk or short-stride walk)
C, numbers = {}, []
for r in M:
    key = (r["floor"], r["seed"])
    if key not in CM:
        numbers.append(f"{key}: no gait curves ({r['verdict']})")
        continue
    S = curves(*key)
    C[key] = S
    r["rmse_kin"], r["rmse_kine"], r["rmse_act"] = rmse(S, KIN), rmse(S, KINE), rmse(S, [f"act_{m}" for m in MUS])
    numbers.append(f"{key} {r['verdict']}: RMSE kinematics {r['rmse_kin']:.1f}, kinetics {r['rmse_kine']:.1f}, "
                   f"activations {r['rmse_act']:.2f}; toe-off {CM[key]['toe_off_pct']}")

fig = plt.figure(figsize=(6.5, 3.9))
# a: curves, mean over each floor's walking seeds
TOP = [("knee", r"knee ($^\circ$)", (-10, 80)), ("ankle", r"ankle ($^\circ$)", (-30, 20)),
       ("grf_y", r"GRF$_y$ (\%BW)", (0, 175)), ("grf_x", r"GRF$_x$ (\%BW)", (-30, 25)),
       ("mom_ankle", r"ankle moment (\%BW$\cdot$LL)", (-5, 22))]
W0, GAP = 0.055, 0.035
w = (0.985 - W0 - GAP * (len(TOP) - 1)) / len(TOP)
mean_by_floor = {}
for fl in ("C0", "C2", "C1"):
    ks = [k for k in C if k[0] == fl and next(r for r in M if (r["floor"], r["seed"]) == k)["verdict"] in
          ("walk", "short-stride walk")]
    if ks:
        mean_by_floor[fl] = ({v: np.mean([C[k][v] for k in ks], axis=0) for v in COLS},
                             np.mean([float(CM[k]["toe_off_pct"]) for k in ks]), len(ks))
for i, (var, lab, lim) in enumerate(TOP):
    ax = fig.add_axes([W0 + i * (w + GAP), 0.6, w, 0.3])
    ax.fill_between(PCT, band[var][0], band[var][1], color=HUMAN_C, alpha=0.45, lw=0)
    ax.plot(PCT, human[var], color=HUMAN_C, lw=1.1)
    for fl, (S, to, n) in mean_by_floor.items():
        col, ls = STYLE[fl]
        ax.plot(PCT, S[var], color=col, lw=1.0, ls=ls)
        ax.axvline(to, ymin=0, ymax=0.06, color=col, lw=1.0, ls="-")
    ax.set_xlim(0, 100)
    ax.set_ylim(*lim)
    ax.set_xticks([0, 50, 100])
    ax.set_xlabel(r"gait cycle (\%)", labelpad=1)
    ax.set_title(lab, fontsize=6.5, pad=2)
    ax.grid(True, color=GRID, lw=0.4)
    ax.set_axisbelow(True)
    if i == 0:
        ax.text(-0.3, 1.06, r"\textbf{a}", transform=ax.transAxes, fontsize=8)
h = [plt.Line2D([], [], color=HUMAN_C, lw=1.6, label="human")]
for fl, name in FLOORS:
    if fl in mean_by_floor:
        col, ls = STYLE[fl]
        n = mean_by_floor[fl][2]
        h.append(plt.Line2D([], [], color=col, ls=ls, lw=1.0, label=f"{name} ({n} seed{'s' if n > 1 else ''})"))
fig.legend(handles=h, loc="upper center", bbox_to_anchor=(0.5, 1.005), ncol=len(h), frameon=False, fontsize=6,
           handlelength=2.6, columnspacing=1.6)

# b: per-seed measures by floor; marker by verdict
MK = {"walk": dict(marker="o", mfc=SIG, mec=SIG), "short-stride walk": dict(marker="o", mfc="white", mec=SIG),
      "shuffle": dict(marker="x", mfc=INK2, mec=INK2), "slide": dict(marker="x", mfc=INK2, mec=INK2)}
BOT = [("cadence_spm", r"cadence (steps min$^{-1}$)", (90, 400), True),
       ("stride_m", "stride (m)", (0.3, 1.4), False),
       ("cot_F_strides", r"cost of transport (J\,kg$^{-1}$\,m$^{-1}$)", (2, 8.5), False),
       ("slip_per_stance_med_mm", "slip per stance (mm)", (0, 70), False),
       ("rmse_kin", r"kinematics RMSE ($^\circ$)", (0, 60), False),
       ("rmse_kine", "kinetics RMSE", (0, 70), False)]
W1, GAP1 = 0.055, 0.04
w1 = (0.985 - W1 - GAP1 * (len(BOT) - 1)) / len(BOT)
xs = {fl: i for i, (fl, _) in enumerate(FLOORS)}
for i, (key, lab, lim, logy) in enumerate(BOT):
    ax = fig.add_axes([W1 + i * (w1 + GAP1), 0.1, w1, 0.33])
    for r in M:
        fl = r["floor"]
        x = xs[fl] + (r["seed"] - 4.5) * 0.12
        if r["verdict"] == "failed":   # seven of eight starts fell; stated in the caption
            continue
        v = r.get(key)
        if v is None:
            continue
        ax.plot([x], [v], ls="none", ms=3.0 if MK[r["verdict"]]["marker"] == "o" else 3.2, mew=0.8, **MK[r["verdict"]])
    if key in ("cadence_spm", "stride_m", "cot_F_strides", "rmse_kin", "rmse_kine"):
        ax.text(xs["C3"], np.sqrt(lim[0] * lim[1]) if logy else (lim[0] + lim[1]) / 2, "no steps", fontsize=5,
                color=INK2, ha="center", va="center", rotation=90)
    if logy:
        ax.set_yscale("log")
        ax.set_yticks([100, 200, 400], ["100", "200", "400"])
        ax.minorticks_off()
    ax.set_ylim(*lim)
    ax.set_xlim(-0.6, len(FLOORS) - 0.4)
    ax.set_xticks(range(len(FLOORS)), [n for _, n in FLOORS], rotation=40, ha="right", fontsize=5.5)
    ax.tick_params(axis="x", length=0, pad=1)
    ax.set_title(lab, fontsize=6.5, pad=2)
    ax.grid(True, axis="y", color=GRID, lw=0.4)
    ax.set_axisbelow(True)
    if i == 0:
        ax.text(-0.3, 1.06, r"\textbf{b}", transform=ax.transAxes, fontsize=8)
hb = [plt.Line2D([], [], ls="none", ms=3.0, label="walk", **MK["walk"]),
      plt.Line2D([], [], ls="none", ms=3.0, label="short-stride walk", **MK["short-stride walk"]),
      plt.Line2D([], [], ls="none", ms=3.2, mew=0.8, label="shuffle or slide", **MK["shuffle"])]
fig.legend(handles=hb, loc="center", bbox_to_anchor=(0.5, 0.49), ncol=3, frameon=False, fontsize=6, handletextpad=0.3,
           columnspacing=1.6)

out = HERE.parent / "fig_contact.pdf"
fig.savefig(out)
if ARGS.png:
    fig.savefig(ARGS.png, dpi=220)
for fl, name in FLOORS:
    g = [r for r in M if r["floor"] == fl]
    numbers.append(f"{fl} {name}: " + "; ".join(
        f"s{r['seed']} {r['verdict']} v {r['speed']} cad {r['cadence_spm']} stride {r['stride_m']} cot {r['cot_F_strides']} "
        f"slip {r['slip_per_stance_med_mm']} Wt {r['W_t_J_per_kg_m']} peak {r['vgrf_first_peak_bw']} "
        f"LR {r['loading_rate_bw_s']}" for r in g))
(HERE / "fig_contact_numbers.txt").write_text("\n".join(numbers) + "\n")
print("\n".join(numbers))
print("wrote", out)
