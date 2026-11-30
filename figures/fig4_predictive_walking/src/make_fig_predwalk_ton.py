# Modified by the author from the paper's figure source.
"""Fig. 5 (walking) and Fig. 6 (running) in the format of Ton and Song's comparison of spinal control architectures
(their Fig. 2: kinematics, kinetics and muscle activations over the gait cycle, with the RMSE to human data as stacked
bars), with the 1-R row left out.

Walking (default), all curves over the gait cycle from right heel strike, 101 points:
  human        data/predwalk_ton/human_ton2026.npz, the human references of their figure (made by convert_ton_human.py from
               the author's files): kinematics Rose and Gamble (mean and bounds), joint moments and ground forces Camargo
               et al. 2021 (mean and s.d.), muscle activity Perry and Burnfield 2010 (no spread)
  reflex       Ton and Song's reflex controller: its RMSE bar segments as measured from their Fig. 2
               (data/predwalk_ton/ton2026_fig2_reflex_rmse.csv and README.md); its curves are not available. With
               --reflex NPZ (keys as the model dict below, plus toe_off) its curves are drawn and its bars computed instead.
  DiffNeuSim   data/tendon_1121/walk_elastic.csv, the kept walking policy (53 strides, 1.22 m/s), mean over strides
Running (--run): the running policy of the effort-gated reward commanded to 5.0 m/s (curriculum, held at the final
epoch 6,300, seed 5; data/predrun/run_gated_v5p0.csv and run_meta.csv: 116 strides with mean actions, 4.86 m/s, flight
in every stride of all 8 starts), chosen as the existing running policy closest to the human data's speed
(summed hip, knee and ankle RMSE 44.6 degrees, against 69.8 for the earlier 6.30 m/s sprint policy,
data/tendon_1121/sprint_elastic.csv), against runners at 4.5 m/s (data/predrun/fukuchi2017_run_4p5_hka.npz, Fukuchi,
Fukuchi and Duarte 2017, hip, knee and ankle angles only). No RMSE bars: the human data cover three angles only.

Speeds: the same reward's policies at other speeds are drawn with the main one, light (slow) to dark
(fast), from data/speeds (speeds_meta.csv): walking, the speed sweep's kept seeds at commands 0.73, 1.03, 1.53 and
1.73 m/s (0.67, 0.97, 1.44 and 1.65 m/s; the sweep's evaluation); running, the effort-gated policies commanded to 3.0 and
4.0 m/s (2.92 and 3.97 m/s, flight in every stride, mean actions). The RMSE bars and the numbers file stay with the main
policy.
Simulated curves are solid in stance and dotted in swing. Trunk lean is the sacrum-to-cervical line against vertical,
forward positive, relative to the standing pose. Moments are net internal moments in % body weight x leg length (hip and
knee extension and ankle plantarflexion positive), ground forces in % body weight (fore-aft positive forward).
Activations are F_max-weighted means of each group's right-leg muscles, compared unscaled with the 0 to 1 EMG.
RMSE: each bar stacks the root-mean-square difference to the human mean of every variable in its column (one segment
per variable, in the order plotted); the dashed line marks each controller's total.

Layout follows decisions S7: built at the printed width (6.5 in) and included unscaled; panel titles 8 pt, labels 6 pt,
tick numbers 5 pt.

Tendons (--tendon, Fig. 9): the walking policy with elastic tendons (data/tendon_1121/walk_elastic.csv)
and the same reward retrained with rigid tendons (walk_rigid.csv), both against the same human references and with RMSE
bars beside the reflex model's; no other speeds.

Run: uv run --no-project --with matplotlib,numpy python -I make_fig_predwalk_ton.py [--run | --tendon] [--reflex NPZ]
Outputs: paper/figures/fig_predwalk_ton.pdf, fig_predrun_ton.pdf or fig_tendonwalk_ton.pdf, and its _numbers.txt beside
this script
"""
import argparse
import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from paper_style import INK, INK2, RIGID_C, SIG, SIG_DARK  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--run", action="store_true")
ap.add_argument("--reflex", type=Path, default=None)
ap.add_argument("--tendon", action="store_true")
ap.add_argument("--png", type=Path, default=None)
ap.add_argument("--out", type=Path, default=None)
ARGS = ap.parse_args()
# the main-text layout: legend and speed scale at the bottom, the strobe of the policy at the
# left of a bottom row with narrow RMSE bars at its right, thinner lines for the other speeds, fonts of 4, 6 and 8 pt;
# the tendon comparison (Supplementary Fig. S9) keeps the earlier layout
NEW = not ARGS.tendon
# the walking figure: no strobe; the RMSE bars back under the kinematics, kinetics and
# muscle-activation columns, with five bars each: DiffNeuSim (green) and Ton and Song's four controllers (red), read
# from their Fig. 2 by data/predwalk_ton/read_ton_fig2_bars.py (ton2026_fig2_rmse_all.csv)
WALK4 = NEW and not ARGS.run
TON_MODELS = ("reflex", "CPG-reflex", "muscle synergy", "CPG-reflex-synergy")
assert not (ARGS.run and ARGS.tendon), "the tendon comparison is walking only"
assert not (ARGS.run and ARGS.reflex), "the reflex model has no running result"

HUMAN_C = "#bdbdbd"
REFLEX_C = "#c0504d"
TW = 6.5
PCT = np.linspace(0.0, 100.0, 101)
RUN_KEY = "run_gated_v5p0" if ARGS.run else "walk_elastic"
STEM = "fig_predrun_ton" if ARGS.run else ("fig_tendonwalk_ton" if ARGS.tendon else "fig_predwalk_ton")
DATA = HERE / "data" / ("predrun" if ARGS.run else "tendon_1121")
META = "run_meta.csv" if ARGS.run else "gait_meta.csv"

rows = list(csv.DictReader(open(DATA / f"{RUN_KEY}.csv", encoding="utf8")))
Z = {k: np.array([float(r[k]) for r in rows]) for k in rows[0]}
assert np.allclose(Z["pct"], PCT)
meta = {r["run"]: r for r in csv.DictReader(open(DATA / META, encoding="utf8"))}

if ARGS.run:
    LIM = {"trunk": (-5, 40), "hip": (-40, 70), "knee": (0, 130), "ankle": (-40, 40), "grf_x": (-70, 60),
           "grf_y": (0, 300), "mom_hip": (-40, 60), "mom_knee": (-30, 40), "mom_ankle": (-10, 40)}
else:
    LIM = {"trunk": (-5, 15), "hip": (-25, 50), "knee": (-10, 80), "ankle": (-30, 20), "grf_x": (-30, 20),
           "grf_y": (0, 150), "mom_hip": (-10, 20), "mom_knee": (-10, 10), "mom_ankle": (-5, 20)}
KIN = (("trunk", r"trunk lean ($^\circ$)"), ("hip", r"hip ($^\circ$)"), ("knee", r"knee ($^\circ$)"),
       ("ankle", r"ankle ($^\circ$)"))
KINE = (("grf_x", r"GRF$_x$ (\%BW)"), ("grf_y", r"GRF$_y$ (\%BW)"), ("mom_hip", r"hip (\%BW$\cdot$LL)"),
        ("mom_knee", r"knee (\%BW$\cdot$LL)"), ("mom_ankle", r"ankle (\%BW$\cdot$LL)"))
MUS = ("HFL", "GLU", "HAM", "RF", "VAS", "BFSH", "GAS", "SOL", "TA")

model = {"trunk": Z["trunk_pitch_deg_mean"], "hip": Z["hip_flex_deg_mean"], "knee": Z["knee_flex_deg_mean"],
         "ankle": Z["ankle_dorsi_deg_mean"], "grf_x": Z["grf_ap_pctbw_mean"], "grf_y": Z["grf_v_pctbw_mean"],
         "mom_hip": Z["M_hip_pctbwl_mean"], "mom_knee": Z["M_knee_pctbwl_mean"], "mom_ankle": Z["M_ankle_pctbwl_mean"]}
model.update({f"act_{m}": Z[f"act_{m}_mean"] for m in MUS})
model["toe_off"] = float(meta[RUN_KEY]["toe_off_pct"])

# human curves: mean, and a band (lo, hi) where the source gives one
human, band = {}, {}
if ARGS.run:
    HR = np.load(HERE / "data" / "predrun" / "fukuchi2017_run_4p5_hka.npz", allow_pickle=True)
    assert np.allclose(HR["phase_pct"], PCT)
    for k in ("hip", "knee", "ankle"):
        m, s = HR[f"{k}_angle_rl"], HR[f"{k}_angle_rl_sd"]
        human[k], band[k] = m, (m - s, m + s)
else:
    H = np.load(HERE / "data" / "predwalk_ton" / "human_ton2026.npz")
    for k in ("trunk", "hip", "knee", "ankle"):
        human[k], band[k] = H[f"kin_{k}_mean"], (H[f"kin_{k}_lo"], H[f"kin_{k}_hi"])
    for k, _ in KINE:
        human[k], band[k] = H[f"{k}_mean"], (H[f"{k}_lo"], H[f"{k}_hi"])
    human.update({f"act_{m}": H[f"emg_{m}"] for m in MUS})

SIMS = []
if ARGS.reflex is not None:
    R = np.load(ARGS.reflex)
    SIMS.append(("reflex (Ton and Song)", REFLEX_C, {k: R[k] for k in R.files}))
# the same reward's policies at other speeds (data/speeds): drawn light (slow) to dark (fast); the
# main policy keeps the RMSE bars and the numbers file
SPD = [r for r in csv.DictReader(open(HERE / "data" / "speeds" / "speeds_meta.csv", encoding="utf8"))
       if r["run"].startswith("run" if ARGS.run else "walk") and not ARGS.tendon]
CURVES = [(float(meta[RUN_KEY]["speed_m_s"]), model, True)]
for r in SPD:
    zz = list(csv.DictReader(open(HERE / "data" / "speeds" / f"{r['run']}.csv", encoding="utf8")))
    zc = {k: np.array([float(x[k]) for x in zz]) for k in zz[0]}
    assert np.allclose(zc["pct"], PCT)
    cm = {"trunk": zc["trunk_pitch_deg_mean"], "hip": zc["hip_flex_deg_mean"], "knee": zc["knee_flex_deg_mean"],
          "ankle": zc["ankle_dorsi_deg_mean"], "grf_x": zc["grf_ap_pctbw_mean"], "grf_y": zc["grf_v_pctbw_mean"],
          "mom_hip": zc["M_hip_pctbwl_mean"], "mom_knee": zc["M_knee_pctbwl_mean"], "mom_ankle": zc["M_ankle_pctbwl_mean"],
          "toe_off": float(r["toe_off_pct"])}
    cm.update({f"act_{m}": zc[f"act_{m}_mean"] for m in MUS})
    CURVES.append((float(r["speed_m_s"]), cm, False))
CURVES.sort(key=lambda c: c[0])
# running figure only: the sprint with Bolt's reward reconstructed (R17, elastic, seed 1, epoch
# 2,000, mean actions, all 8 starts; data/predrun/run_r17_bolt_s1.csv and _meta.csv), a thin red line; its speed is the
# mean over its strides (7.02 m/s), as for the other curves of this figure
SPRINT = None
SPRINT_C = "#c0392b"
if ARGS.run:
    zz = list(csv.DictReader(open(DATA / "run_r17_bolt_s1.csv", encoding="utf8")))
    zc = {k: np.array([float(x[k]) for x in zz]) for k in zz[0]}
    assert np.allclose(zc["pct"], PCT)
    sm = next(csv.DictReader(open(DATA / "run_r17_bolt_s1_meta.csv", encoding="utf8")))
    SPRINT = {"trunk": zc["trunk_pitch_deg_mean"], "hip": zc["hip_flex_deg_mean"], "knee": zc["knee_flex_deg_mean"],
              "ankle": zc["ankle_dorsi_deg_mean"], "grf_x": zc["grf_ap_pctbw_mean"], "grf_y": zc["grf_v_pctbw_mean"],
              "mom_hip": zc["M_hip_pctbwl_mean"], "mom_knee": zc["M_knee_pctbwl_mean"],
              "mom_ankle": zc["M_ankle_pctbwl_mean"], "toe_off": float(sm["toe_off_pct"]),
              "speed": float(sm["speed_m_s"])}
    SPRINT.update({f"act_{m}": zc[f"act_{m}_mean"] for m in MUS})
LIGHT = np.array(matplotlib.colors.to_rgb(SIG)) * 0.25 + 0.75
SPEED_CMAP = matplotlib.colors.LinearSegmentedColormap.from_list("speed", [tuple(LIGHT), SIG, SIG_DARK])
V_LO, V_HI = CURVES[0][0], CURVES[-1][0]
if ARGS.tendon:
    V_HI = V_LO + 1.0   # one policy: no speed scale
SHADES = [SPEED_CMAP((v - V_LO) / (V_HI - V_LO)) for v, _, _ in CURVES]
MAIN_C = next(c for c, (_, _, main) in zip(SHADES, CURVES) if main)
if ARGS.tendon:
    zr = list(csv.DictReader(open(DATA / "walk_rigid.csv", encoding="utf8")))
    zr = {k: np.array([float(x[k]) for x in zr]) for k in zr[0]}
    assert np.allclose(zr["pct"], PCT)
    rigid = {"trunk": zr["trunk_pitch_deg_mean"], "hip": zr["hip_flex_deg_mean"], "knee": zr["knee_flex_deg_mean"],
             "ankle": zr["ankle_dorsi_deg_mean"], "grf_x": zr["grf_ap_pctbw_mean"], "grf_y": zr["grf_v_pctbw_mean"],
             "mom_hip": zr["M_hip_pctbwl_mean"], "mom_knee": zr["M_knee_pctbwl_mean"],
             "mom_ankle": zr["M_ankle_pctbwl_mean"], "toe_off": float(meta["walk_rigid"]["toe_off_pct"])}
    rigid.update({f"act_{m}": zr[f"act_{m}_mean"] for m in MUS})
    MAIN_C = SIG
    SIMS.append(("elastic", SIG, model))
    SIMS.append(("rigid", RIGID_C, rigid))
else:
    SIMS.append(("DiffNeuSim", MAIN_C, model))
BARS = not ARGS.run or NEW
# the reflex model's RMSE bar segments measured from Ton and Song's Fig. 2, drawn when its curves are not given
READ = {}
READ4 = {}
if WALK4:
    assert ARGS.reflex is None
    # all five models' bars from one computation in the paper's working repository, Ton and Song's RMSE method ported from the
    # first author's code and checked against his table (data/predwalk_ton/rmse_five_models.csv); kinetics in percent
    for r in csv.DictReader(open(HERE / "data" / "predwalk_ton" / "rmse_five_models.csv", encoding="utf8")):
        READ4.setdefault(r["column"], {}).setdefault(r["model"], []).append(
            float(r["rmse"]) * (100.0 if r["column"] == "kinetics" else 1.0))
    assert all(list(READ4[c]) == ["DiffNeuSim", *TON_MODELS] for c in ("kinematics", "kinetics", "activations"))
elif BARS and ARGS.reflex is None and not ARGS.run:
    for r in csv.DictReader(open(HERE / "data" / "predwalk_ton" / "ton2026_fig2_reflex_rmse.csv", encoding="utf8")):
        READ.setdefault(r["column"], []).append(float(r["rmse"]))

plt.rcParams.update({
    "font.size": 6, "font.family": "sans-serif", "pdf.fonttype": 42, "text.usetex": True,
    "text.latex.preamble": r"\usepackage[T1]{fontenc}\usepackage[tt=false, type1=true]{libertine}"
                           r"\usepackage[libertine]{newtxmath}",
    "axes.edgecolor": INK2, "axes.linewidth": 0.6, "xtick.color": INK2, "ytick.color": INK2,
    "xtick.labelsize": 6 if NEW else 5, "ytick.labelsize": 6 if NEW else 5,
    "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.major.size": 2, "ytick.major.size": 2,
    "axes.labelcolor": INK, "axes.spines.top": False, "axes.spines.right": False,
})
FIG_H = (6.25 if WALK4 else 5.95) if NEW else (5.3 if BARS else 4.1)   # room for the headings
fig = plt.figure(figsize=(TW, FIG_H))
# column geometry in inches: left edges and widths; one plotting span shared by all three columns
COLS = ((0.42, 1.68), (2.62, 1.68), (4.78, 1.62))
if WALK4:
    # bottom up: the legend row, the RMSE bars under each column with their model names, the curves to the top
    SPAN_TOP, SPAN_BOT = FIG_H - 0.46, 2.80     # headings a (top) and b (above the bars); legend under a
    BAR_TOP, BAR_BOT = 1.52, 0.62
elif NEW:
    # bottom up: the legend row (0.05-0.34), the strobe and RMSE row (0.55-1.70), the curves from 2.05 to the top
    SPAN_TOP, SPAN_BOT = FIG_H - 0.22, 2.36
    BAR_TOP, BAR_BOT = 1.94, 0.56
else:
    SPAN_TOP, SPAN_BOT = FIG_H - 0.2, (1.5 if BARS else 0.3)
    BAR_TOP, BAR_BOT = 1.0, 0.2
XLAB = r"stride (\%)" if ARGS.run else r"gait cycle (\%)"


def axes_in(x, y, w, h):
    return fig.add_axes([x / TW, y / FIG_H, w / TW, h / FIG_H])


def stack(n, gap):
    """n equal axes filling the plotting span from the top, with gaps in inches."""
    h = (SPAN_TOP - SPAN_BOT - (n - 1) * gap) / n
    return [(SPAN_TOP - (i + 1) * h - i * gap, h) for i in range(n)]


def draw(ax, key, ylim):
    if key in band:
        ax.fill_between(PCT, band[key][0], band[key][1], color=HUMAN_C, alpha=0.45, lw=0)
    if key in human:
        ax.plot(PCT, human[key], color=HUMAN_C, lw=1.1)
    curves = [(col, S, 1.0) for name, col, S in SIMS if name.startswith("reflex")]
    if SPRINT is not None:
        curves.append((SPRINT_C, SPRINT, 0.7))
    curves += [(col, S, 0.45 if NEW else 0.7) for col, (_, S, main) in zip(SHADES, CURVES) if not main]
    if ARGS.tendon:
        curves += [(col, S, 1.3) for name, col, S in SIMS if not name.startswith("reflex")][::-1]
    else:
        curves += [(col, S, 1.5) for col, (_, S, main) in zip(SHADES, CURVES) if main]   # the main policy on top
    for col, S, lw in curves:
        y, to = S[key], S["toe_off"]
        st = PCT <= to
        ax.plot(PCT[st], y[st], color=col, lw=lw)
        ax.plot(PCT[PCT >= to - 1], y[PCT >= to - 1], color=col, lw=lw, ls=(0, (1, 1.1)))
    ax.set_xlim(0, 100)
    ax.set_ylim(*ylim)
    ax.set_xticks([0, 50, 100])


def bottom_axis(ax, last):
    if last:
        ax.set_xlabel(XLAB, labelpad=1)
    else:
        ax.set_xticklabels([])


# first column: in the earlier layout the legend sits in the top slot and the kinematics in the four lower slots (aligned
# with the kinetics rows 2 to 5); in the new layout the kinematics fill the column and the legend moves to the bottom
slots_b = stack(5, 0.13)
x, w = COLS[0]
hum_label = r"runners at 4.5\,m/s" if ARGS.run else "human"
handles = [(matplotlib.patches.Patch(facecolor=HUMAN_C, alpha=0.45, lw=0),
            plt.Line2D([], [], color=HUMAN_C, lw=1.1))]
labels_ = [hum_label]
handles += [plt.Line2D([], [], color=c, lw=1.6, label=n) for n, c, _ in SIMS if n.startswith("reflex")]
if ARGS.tendon:
    handles += [plt.Line2D([], [], color=c, lw=1.5,
                           label=rf"{n} tendons, {float(meta['walk_' + n]['speed_m_s']):.2f}\,m/s")
                for n, c, _ in SIMS if not n.startswith("reflex")]
else:
    handles += [plt.Line2D([], [], color=c, lw=1.5,
                           label=rf"DiffNeuSim, {v:.2f}\,m/s" + (" (thick)" if WALK4 else (" (thick; bars)" if BARS else " (thick)")))
                for c, (v, _, main) in zip(SHADES, CURVES) if main]
if SPRINT is not None:
    handles.append(plt.Line2D([], [], color=SPRINT_C, lw=0.9,
                              label=rf"sprint, {SPRINT['speed']:.2f}\,m/s (thin)"))
# no legend entry for the bars of b; the x-axis names and the caption identify them
if READ:
    handles.insert(1, matplotlib.patches.Patch(facecolor=REFLEX_C, edgecolor=INK, linewidth=0.4,
                                               label="reflex model (Ton and Song)"))
if NEW:
    labs = [hum_label] + [h.get_label() for h in handles[1:]]
    # the legend and the speed strip directly below panel a
    Y_LEG = 2.11 if WALK4 else 0.06
    Y_MID = 2.17   # the centre line of the legend row under panel a
    fig.legend(handles=handles, labels=labs, loc="center left" if WALK4 else "lower left",
               bbox_to_anchor=(0.36 / TW, (Y_MID if WALK4 else Y_LEG) / FIG_H),
               ncol=1 if WALK4 else len(handles), frameon=False, fontsize=6, handlelength=1.8, columnspacing=1.2,
               labelspacing=0.5, borderaxespad=0.0)   # the two entries stacked
    cb_ax = axes_in(3.55, Y_LEG + 0.04, 1.25, 0.06) if WALK4 else axes_in(4.95, 0.12, 1.25, 0.06)
else:
    leg_ax = axes_in(x, slots_b[0][0], w, slots_b[0][1])
    leg_ax.axis("off")
    leg_ax.legend(handles=handles, labels=[hum_label] + [h.get_label() for h in handles[1:]], loc="upper left",
                  bbox_to_anchor=(0.0, 1.12), frameon=False, fontsize=5.4,
                  handlelength=2.0, labelspacing=0.2, borderaxespad=0.0)
    ys0, hs0 = slots_b[0]
    cb_ax = axes_in(x + 0.05, ys0 + 0.17 * hs0, w * 0.80, 0.06)
# the speed scale of the model curves
cb_ax.set_visible(not ARGS.tendon and not WALK4)
if WALK4:
    # the speed scale as part of the same legend, one thin line per policy stacked from the
    # lightest (slowest, bottom) to the darkest (fastest, top), right after the DiffNeuSim entry
    n = len(CURVES)
    st_ax = axes_in(1.95, Y_MID - 0.15, 0.17, 0.30)   # right of the stacked entries
    for i, c in enumerate(SHADES):
        st_ax.plot([0, 1], [i, i], color=c, lw=0.9, solid_capstyle="butt")
    st_ax.set_xlim(0, 1)
    st_ax.set_ylim(-0.6, n - 0.4)
    st_ax.axis("off")
    st_ax.text(1.25, n - 1, rf"fastest, {CURVES[-1][0]:.2f}\,m/s", ha="left", va="center", fontsize=6, color=INK)
    st_ax.text(1.25, 0, rf"slowest, {CURVES[0][0]:.2f}\,m/s", ha="left", va="center", fontsize=6, color=INK)
    st_ax.text(1.25, (n - 1) / 2, f"DiffNeuSim walking speed ({n} policies)", ha="left", va="center", fontsize=6,
               color=INK2)
cb_ax.imshow(np.linspace(0, 1, 256)[None, :], cmap=SPEED_CMAP, aspect="auto", extent=(V_LO, V_HI, 0, 1))
cb_ax.set_yticks([])
ticks = [v for v, _, _ in CURVES]
cb_ax.set_xticks([ticks[0], ticks[-1]], [f"{ticks[0]:.2f}", f"{ticks[-1]:.2f}"])
cb_ax.plot(ticks, [0.5] * len(ticks), "|", color="white", ms=3.5, mew=0.6)
cb_ax.tick_params(axis="x", length=1.5, pad=1, labelsize=6 if NEW else 5)
for s_ in cb_ax.spines.values():
    s_.set_visible(False)
cb_ax.set_title("DiffNeuSim walking speed (m/s)" if WALK4 else f"DiffNeuSim speed (m/s), {len(CURVES)} policies",
                fontsize=6 if NEW else 5.4, pad=1.5, color=INK)
KIN_SLOTS = stack(4, 0.13) if NEW else slots_b[1:]
for i, (key, lab) in enumerate(KIN):
    y, h = KIN_SLOTS[i]
    ax = axes_in(x, y, w, h)
    draw(ax, key, LIM[key])
    ax.set_ylabel(lab, labelpad=1)
    bottom_axis(ax, i == len(KIN) - 1)
    if i == 0:
        ax.set_title(r"\textbf{Kinematics}", fontsize=8, pad=3, loc="center")

x, w = COLS[1]
for i, (key, lab) in enumerate(KINE):
    y, h = slots_b[i]
    ax = axes_in(x, y, w, h)
    draw(ax, key, LIM[key])
    ax.set_ylabel(lab, labelpad=1)
    bottom_axis(ax, i == len(KINE) - 1)
    if i == 0:
        ax.set_title(r"\textbf{Kinetics}", fontsize=8, pad=3)

x, w = COLS[2]
for i, (m, (y, h)) in enumerate(zip(MUS, stack(9, 0.05))):
    ax = axes_in(x, y, w, h)
    draw(ax, f"act_{m}", (0, 1))
    ax.set_yticks([0, 1])
    ax.set_ylabel(m, labelpad=1)
    bottom_axis(ax, i == len(MUS) - 1)
    if i == 0:
        ax.set_title(r"\textbf{Muscle activations}", fontsize=8, pad=3)

numbers = [f"DiffNeuSim {RUN_KEY}: {meta[RUN_KEY]['strides']} strides, {float(meta[RUN_KEY]['speed_m_s']):.2f} m/s, "
           f"toe-off {model['toe_off']:.1f} %"]
for k in human:
    numbers.append(f"{k}: RMSE to human {np.sqrt(np.mean((model[k] - human[k]) ** 2)):.3f}")


def nice_top(v):
    e = 10 ** np.floor(np.log10(v))
    return next(m * e for m in (1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10) if m * e >= v)


groups = ((COLS[0], [k for k, _ in KIN], r"RMSE ($^\circ$)", "kinematics"),
          (COLS[1], [k for k, _ in KINE], r"RMSE (\%)", "kinetics"),
          (COLS[2], [f"act_{m}" for m in MUS], r"RMSE", "activations"))
if NEW and not WALK4:
    # the strobe of the policy at the left of the bottom row (figures/fig_strobe_walk.png or fig_strobe_run.png, made by
    # make_fig_strobe_scene.py), then narrow RMSE panels
    sim = plt.imread(HERE.parent / ("fig_strobe_run.png" if ARGS.run else "fig_strobe_walk.png"))
    sh = BAR_TOP - BAR_BOT + 0.10
    sw = sh * sim.shape[1] / sim.shape[0]
    s_ax = axes_in(0.05, BAR_BOT - 0.05, sw, sh)
    s_ax.imshow(sim, interpolation="lanczos")
    s_ax.axis("off")
    bw = 0.62
    bx0 = sw + 0.60
    bg = (TW - 0.12 - bx0 - 3 * bw) / 2
    if ARGS.run:
        # the human running data give the hip, knee and ankle angles only: one bar per angle, DiffNeuSim only
        groups = (((bx0, bw), ["hip"], r"RMSE ($^\circ$)", "hip angle"),
                  ((bx0 + bw + bg, bw), ["knee"], r"RMSE ($^\circ$)", "knee angle"),
                  ((bx0 + 2 * (bw + bg), bw), ["ankle"], r"RMSE ($^\circ$)", "ankle angle"))
    else:
        groups = (((bx0, bw), [k for k, _ in KIN], r"RMSE ($^\circ$)", "kinematics"),
                  ((bx0 + bw + bg, bw), [k for k, _ in KINE], r"RMSE", "kinetics"),
                  ((bx0 + 2 * (bw + bg), bw), [f"act_{m}" for m in MUS], r"RMSE", "activations"))
for (x, w), keys, lab, colname in (groups if BARS else ()):
    ax = axes_in(x, BAR_BOT, w, BAR_TOP - BAR_BOT)
    totals = []
    if READ4:
        for j, mname in enumerate(TON_MODELS, start=1):
            bottom = 0.0
            for v in READ4[colname][mname]:
                ax.bar(j, v, bottom=bottom, width=0.6, color=REFLEX_C, edgecolor=INK, linewidth=0.4)
                bottom += v
            numbers.append(f"{mname} (read from Ton and Song's Fig. 2) {colname}: total {bottom:.3f}")
    if READ:
        bottom = 0.0
        for v in READ[colname]:
            ax.bar(0, v, bottom=bottom, width=0.55, color=REFLEX_C, edgecolor=INK, linewidth=0.4)
            bottom += v
        totals.append((bottom, REFLEX_C))
        numbers.append(f"reflex (read from Ton and Song's Fig. 2) {colname}: total {bottom:.3f}")
    for name, col, S in SIMS:
        j = 0 if (name.startswith("reflex") or WALK4) else (2 if name == "rigid" else 1)
        segs = (READ4[colname]["DiffNeuSim"] if READ4 else
                [float(np.sqrt(np.mean((S[k] - human[k]) ** 2))) for k in keys])   # as in the paper's working repository
        numbers.append(f"{name}: " + ", ".join(f"{k} {v:.3f}" for k, v in zip(keys, segs)) + f"; total {sum(segs):.3f}")
        bottom = 0.0
        for v in segs:
            ax.bar(j, v, bottom=bottom, width=0.55, color=col, edgecolor=INK, linewidth=0.4)
            bottom += v
        totals.append((bottom, col))
    for tot, col in totals:
        ax.axhline(tot, color=col, lw=1.0, ls=(0, (3, 2)), zorder=0)
    if WALK4:
        ax.set_xlim(-0.6, 4.6)
        ax.set_xticks(range(5), ["DiffNeuSim", "reflex", "CPG-reflex", "muscle synergy", "CPG-reflex-synergy"],
                      rotation=35, ha="right", rotation_mode="anchor")
    elif ARGS.tendon:
        ax.set_xlim(-0.6, 2.6)
        ax.set_xticks([0, 1, 2], ["reflex", "elastic", "rigid"])
    elif ARGS.run:
        ax.set_xlim(0.3, 1.7)
        ax.set_xticks([1], ["DiffNeuSim"])
    else:
        ax.set_xlim(-0.6, 1.6)
        # narrow panels: the bar colours carry the names (legend: reflex red, DiffNeuSim green)
        ax.set_xticks([0, 1], ["", ""] if NEW else ["reflex", "DiffNeuSim"])
    ax.tick_params(axis="x", length=0, pad=2, labelsize=6)
    tops = [t for t, _ in totals] + ([sum(READ4[colname][m]) for m in TON_MODELS] if READ4 else [])
    top = nice_top(max(tops) * 1.04)
    ax.set_ylim(0, top)
    ax.set_yticks([0, top], ["0", f"{top:g}"])
    ax.set_ylabel(lab, labelpad=1)
    if NEW:
        ax.set_title(r"\textbf{" + colname.capitalize() + "}", fontsize=8, pad=3)

if ARGS.run and NEW:
    numbers.append("running RMSE bar: DiffNeuSim only, hip, knee and ankle angles (the human running data give these three "
                   "only; runners at 4.5 m/s)")
if WALK4:
    fig.text(0.05 / TW, (FIG_H - 0.12) / FIG_H, r"\textbf{a}\ \ Predicted walking gait compared with human data",
             ha="left", va="center", fontsize=8)
    fig.text(0.05 / TW, (BAR_TOP + 0.36) / FIG_H, r"\textbf{b}\ \ Agreement with human gait across control models",
             ha="left", va="center", fontsize=8)
out = ARGS.out or HERE.parent / f"{STEM}.pdf"
fig.savefig(out)
if ARGS.png:
    fig.savefig(ARGS.png, dpi=200)
(HERE / f"{STEM}_numbers.txt" if ARGS.out is None else ARGS.out.with_suffix(".txt")).write_text("\n".join(numbers) + "\n")
print("\n".join(numbers))
print("wrote", out)
