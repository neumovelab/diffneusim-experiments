# Modified by the author from the paper's figure source.
"""Cost of transport against speed, the single-panel main-text figure (the three-panel version
with the energy terms and the stride frequency is make_fig_cot_sweep.py -> fig_cot_threepanel.pdf).

Every policy of the walking reward (data/cot/cot_all_points.csv): filled circles walk, open circles have in-phase
potential and forward kinetic energy (running by the criterion of Falisse et al.), crosses mark the commands at which a
continued run collapsed (no run). Lines: a quadratic over the lowest-cost walking policy at each commanded speed and a
line over every running policy (the fits of the earlier figure), not in the legend.

Human curve on the right axis, affinely fitted to the walking fit: gross metabolic cost of human walking from Ralston
(1958), E = 29 + 0.0053 v^2 cal kg^-1 min^-1 with v in m/min, as COT = E / v (x 4.184 J/cal), and of human running from
the mean curvilinear fit of Batliner et al. (2018, sub-elite runners, treadmill, gross energy),
P = 0.5929 v^2 + 0.1186 v + 5.6986 W/kg, as COT = P / v, drawn over the speeds each study covers (walking 0.6 to 2.0,
running 1.78 to 5.14 m/s). The right axis maps the human scale onto ours by the least-squares affine map
ours = a * human + b between Ralston's curve and our walking quadratic over our walking speeds; the running curve uses
the same map. The map's coefficients are printed.

Run: uv run --no-project --with matplotlib,numpy python -I make_fig_cot_main.py [--png PATH]
Output: paper/figures/fig_cot.pdf
"""
import argparse
import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--png", type=Path, default=None)
ap.add_argument("--live", action="store_true", help="also draw the live-actor walking cells (data/cot/cot_walk_ema_live_hq.csv)")
ap.add_argument("--out", type=Path, default=None, help="PDF path (default paper/figures/fig_cot.pdf)")
ap.add_argument("--strobes", action="store_true",
                help="the graph at the left, the walking and running strobes (fig_strobe_walk.png, fig_strobe_run.png) stacked at the right")
ARGS = ap.parse_args()
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from paper_style import DASH, GRID, INK, INK2, SIG, SIG_DARK  # noqa: E402

HUMAN_C = "#8a8984"
plt.rcParams.update({
    "font.size": 6, "font.family": "sans-serif", "pdf.fonttype": 42, "text.usetex": True,
    "text.latex.preamble": r"\usepackage[T1]{fontenc}\usepackage[tt=false, type1=true]{libertine}"
                           r"\usepackage[libertine]{newtxmath}",
    "axes.edgecolor": INK2, "axes.linewidth": 0.6, "xtick.color": INK2, "ytick.color": INK2,
    "xtick.labelsize": 6, "ytick.labelsize": 6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "axes.labelcolor": INK,
})
ALLP = list(csv.DictReader(open(HERE / "data" / "cot" / "cot_all_points.csv", encoding="utf8")))
ok = [r for r in ALLP if r["fail"] == "False"]
fails = [r for r in ALLP if r["fail"] == "True"]
# the fits of the earlier figure: lowest-cost walking policy per command (unflagged), every unflagged running policy
GRP = {}
for r in ok:
    if r["flag"] == "False":
        k = (r["cmd"], r["cls"])
        if k not in GRP or float(r["cot"]) < float(GRP[k]["cot"]):
            GRP[k] = r
MW = sorted((r for r in GRP.values() if r["cls"] == "walk"), key=lambda r: float(r["v"]))
MR = [r for r in ok if r["flag"] == "False" and r["cls"] == "run"]
mwv, mwc = np.array([float(r["v"]) for r in MW]), np.array([float(r["cot"]) for r in MW])
mrv, mrc = np.array([float(r["v"]) for r in MR]), np.array([float(r["cot"]) for r in MR])
qm, lm = np.polyfit(mwv, mwc, 2), np.polyfit(mrv, mrc, 1)

# human: Ralston 1958 (walking) and Batliner et al. 2018 (running), gross, J/kg/m
def ralston(v):
    vm = v * 60.0
    return (29.0 + 0.0053 * vm ** 2) / vm * 4.184


def batliner(v):
    return (0.5929 * v ** 2 + 0.1186 * v + 5.6986) / v


vw_h, vr_h = np.linspace(0.6, 2.0, 100), np.linspace(1.78, 5.14, 100)
xs = np.linspace(mwv.min(), mwv.max(), 200)
A = np.c_[ralston(xs), np.ones_like(xs)]
(am, bm), *_ = np.linalg.lstsq(A, np.polyval(qm, xs), rcond=None)
to_ours = lambda h: am * np.asarray(h) + bm  # noqa: E731
to_human = lambda y: (np.asarray(y) - bm) / am  # noqa: E731

FW = 5.85 if ARGS.strobes else 3.4
fig = plt.figure(figsize=(FW, 2.35))
ax = fig.add_axes([0.15 * 3.4 / FW, 0.17, 0.70 * 3.4 / FW, 0.78])
if ARGS.strobes:
    x0 = 3.4 + 0.12                     # inches; the right half holds the two strobes, one above the other
    for i, (png, lab) in enumerate((("fig_strobe_walk.png", "walking"), ("fig_strobe_run.png", "running"))):
        im = plt.imread(HERE.parent / png)
        h = 1.08
        w = min(h * im.shape[1] / im.shape[0], FW - x0 - 0.05)
        sa = fig.add_axes([x0 / FW, (1.22 - i * 1.17) / 2.35, w / FW, h / 2.35])
        sa.imshow(im, interpolation="lanczos")
        sa.axis("off")
        sa.text(0.0, 0.98, lab, transform=sa.transAxes, fontsize=6, color=INK, va="top", ha="left")
ax.spines[["top"]].set_visible(False)
ax.grid(True, color=GRID, lw=0.5)
ax.set_axisbelow(True)
ax.plot(vw_h, to_ours(ralston(vw_h)), color=HUMAN_C, lw=1.6, alpha=0.8, zorder=1)
ax.plot(vr_h, to_ours(batliner(vr_h)), color=HUMAN_C, lw=1.6, alpha=0.8, ls=DASH, zorder=1)
FLIGHT_MIN = 0.01   # a flight phase is more than 1 % of the stride with no foot on the ground
for r in ok:
    w = r["cls"] == "walk"
    ax.plot([float(r["v"])], [float(r["cot"])], "o", ms=2.8, mfc=SIG if w else "white", mec=SIG, mew=0.6, ls="none",
            alpha=0.8, zorder=3)
    if not w and float(r["flight"]) <= FLIGHT_MIN:     # running-like, no flight: a dot in the open circle
        ax.plot([float(r["v"])], [float(r["cot"])], "o", ms=0.9, mfc=SIG, mec="none", ls="none", alpha=0.9, zorder=4)
LIVE = list(csv.DictReader(open(HERE / "data" / "cot" / "cot_walk_ema_live_hq.csv", encoding="utf8"))) if ARGS.live else []
assert not ARGS.live or len(LIVE) == 24
ax.plot([float(r["live_v"]) for r in LIVE], [float(r["live_cot"]) for r in LIVE], "D", ms=2.2, mfc="white", mec=INK2,
        mew=0.5, ls="none", zorder=4)
# the crosses of the collapsed runs are not drawn
ax.plot(xs, np.polyval(qm, xs), color=SIG_DARK, lw=1.0, zorder=2)
xr = np.linspace(mrv.min(), mrv.max(), 10)
ax.plot(xr, np.polyval(lm, xr), color=SIG_DARK, lw=1.0, ls=DASH, zorder=2)
ax.set_xlim(0.55, 4.25)
ax.set_ylim(2.2, 4.0)
ax.set_xlabel(r"speed (m\,s$^{-1}$)", fontsize=6)
ax.set_ylabel(r"cost of transport, DiffNeuSim (J\,kg$^{-1}$\,m$^{-1}$)", fontsize=6)
sec = ax.secondary_yaxis("right", functions=(to_human, to_ours))
sec.set_ylabel(r"cost of transport, human (J\,kg$^{-1}$\,m$^{-1}$)", fontsize=6, color=HUMAN_C)
sec.tick_params(colors=HUMAN_C, labelsize=6)
ax.legend(handles=[plt.Line2D([], [], color=SIG, marker="o", ms=2.8, mfc=SIG, ls="none"),
                   plt.Line2D([], [], color=SIG, marker="o", ms=2.8, mfc="white", ls="none"),
                   (plt.Line2D([], [], color=SIG, marker="o", ms=2.8, mfc="white", ls="none"),
                    plt.Line2D([], [], color=SIG, marker="o", ms=0.9, mfc=SIG, mec="none", ls="none"))]
         + ([plt.Line2D([], [], color=INK2, marker="D", ms=2.2, mfc="white", mew=0.5, ls="none",
                        label="walking, last weights")] if ARGS.live else []),
          labels=["walking", "running", "running-like, no flight"] + (["walking, last weights"] if ARGS.live else []),
          loc="upper right", frameon=False, fontsize=6, handlelength=1.0, labelspacing=0.3)
OUT = ARGS.out or HERE.parent / "fig_cot.pdf"
fig.savefig(OUT)
if ARGS.png:
    fig.savefig(ARGS.png, dpi=250)
print(f"human-to-ours map: ours = {am:.3f} * human + {bm:.3f}; Ralston minimum "
      f"{ralston(np.sqrt(29 / 0.0053) / 60):.2f} J/kg/m at {np.sqrt(29 / 0.0053) / 60:.2f} m/s")
print("wrote", OUT)
