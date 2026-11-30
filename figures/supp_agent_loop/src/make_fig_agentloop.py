"""Fig. agentloop: the agent-assisted tuning loop of the walking reward weights.

Data: data/agentloop/walk_loop_runs.csv, one row per evaluated run of the two walking loops (loop1 and loop2, run in
parallel, 2026-11-20 17:21 to 2026-11-21 04:17 EST), extracted from the loops' history files. Each run trains one
policy from scratch (512 environments, 64-step windows, 2,000 epochs) and scores its averaged policy from eight starts.
score_J4 is the loop's score: the mean over knee flexion at 40 % of the stride, ankle angle at 40 %, peak push-off and
knee flexion at heel strike of |model - human mean| / human SD, against treadmill walking at 1.3 m/s (Fukuchi 2018).
A run passes the walking check when all eight starts walk 10 s within 1.2 to 1.4 m/s.

(a) Score of every candidate against its loop round (each loop's rounds numbered in the order they were scored), with
the range of the seven baseline seeds. (b) Cadence against the root mean square difference of the hip, knee and ankle
angles from the human means (joint_rms_deg).

Run: uv run --no-project --with matplotlib,numpy python -I make_fig_agentloop.py
Output: paper/figures/fig_agentloop.pdf
"""
import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from paper_style import GRID, INK, INK2, SIG, SIG_DARK  # noqa: E402

DATA = HERE / "data" / "agentloop" / "walk_loop_runs.csv"
OUT = HERE.parent / "fig_agentloop.pdf"

# human treadmill walking at 1.3 m/s (Fukuchi et al. 2018), as the loop reads it
HUMAN_KNEE40, HUMAN_KNEE40_SD = 3.24, 4.85
HUMAN_PUSHOFF, HUMAN_PUSHOFF_SD = -12.31, 6.33
CHOSEN = "loop2-016.1"  # the kept walk, chosen by the author on video: exponent 2, head-acceleration weight 0.965

plt.rcParams.update({
    "font.size": 7, "font.family": "sans-serif", "pdf.fonttype": 42, "text.usetex": True,
    "text.latex.preamble": r"\usepackage[T1]{fontenc}\usepackage[tt=false, type1=true]{libertine}"
                           r"\usepackage[libertine]{newtxmath}",
    "axes.edgecolor": INK2, "axes.linewidth": 0.6, "xtick.color": INK2, "ytick.color": INK2,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "axes.labelcolor": INK,
})


def load():
    rows = list(csv.DictReader(open(DATA, encoding="utf8")))
    for r in rows:
        for k in ("hours_since_1700", "score_J4", "score_J3", "knee40_deg", "pushoff_deg", "knee_hs_deg", "joint_rms_deg", "cadence_spm"):
            r[k] = float(r[k])
        r["passes_walk_check"] = r["passes_walk_check"] == "True"
    return rows


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(True, color=GRID, lw=0.5)
    ax.set_axisbelow(True)


def mark(ax, x, y, passes, **kw):
    if passes:
        ax.scatter(x, y, s=16, c=SIG, edgecolors="white", linewidths=0.6, zorder=3, **kw)
    else:
        ax.scatter(x, y, s=16, facecolors="white", edgecolors=SIG, linewidths=0.9, zorder=3, **kw)


def main():
    rows = load()
    base = [r for r in rows if r["kind"] == "baseline"]
    cand = [r for r in rows if r["kind"] == "candidate"]
    assert len(base) == 7 and len(cand) == 42, (len(base), len(cand))

    fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 2.55), gridspec_kw={"width_ratios": [1.45, 1.0], "wspace": 0.32})

    # loop rounds: each loop proposes one to four candidates per round (ids loop1-NNN.k and loop2-NNN.k;
    # baselines loopN-base-sK); rounds are numbered in the order they were scored, per loop, since some proposal numbers were never
    # trained
    rnd = {}
    for pool in ("loop1", "loop2"):
        prefixes = []
        for r in sorted((r for r in cand if r["pool"] == pool), key=lambda r: r["hours_since_1700"]):
            pre = r["id"].split(".")[0]
            if pre not in prefixes:
                prefixes.append(pre)
            rnd[r["id"]] = prefixes.index(pre) + 1
    n_rounds = max(rnd.values())

    def mark2(ax, x, y, r):
        kw = dict(s=15, marker="o", zorder=3)
        if r["passes_walk_check"]:
            ax.scatter(x, y, c=SIG, edgecolors="white", linewidths=0.6, **kw)
        else:
            ax.scatter(x, y, facecolors="white", edgecolors=SIG, linewidths=0.9, **kw)

    # (a) score against loop round
    lo, hi = min(r["score_J4"] for r in base), max(r["score_J4"] for r in base)
    a.axhspan(lo, hi, color=GRID, lw=0, zorder=0)
    a.text(n_rounds + 0.6, lo - 0.015, rf"baseline, 7 seeds ({lo:.2f} to {hi:.2f})", color=INK2, fontsize=6.5, ha="right", va="top")
    off = {"loop1": -0.12, "loop2": 0.12}   # side by side when both loops have a candidate in the same round
    for r in cand:
        mark2(a, rnd[r["id"]] + off[r["pool"]], r["score_J4"], r)
    # the best score among passing candidates up to each round (both loops pooled)
    xs, ys = [], []
    for k in range(1, n_rounds + 1):
        sc = [r["score_J4"] for r in cand if r["passes_walk_check"] and rnd[r["id"]] <= k]
        if sc:
            xs.append(k)
            ys.append(min(sc))
    xs.append(n_rounds + 0.7)
    ys.append(ys[-1])
    a.step(xs, ys, where="post", color=SIG_DARK, lw=1.0, zorder=2)
    best = ys[-1]
    (pick,) = [r for r in cand if r["id"] == CHOSEN]
    assert pick["score_J4"] == best
    a.annotate(rf"kept walk, {best:.2f}", (rnd[CHOSEN] + off[pick["pool"]], best),
               xytext=(rnd[CHOSEN] - 0.6, best - 0.09), color=SIG_DARK, fontsize=6.5, ha="right", va="center",
               arrowprops={"arrowstyle": "-", "color": SIG_DARK, "lw": 0.6})
    a.set_xlim(0.3, n_rounds + 0.7)
    a.set_xticks(range(1, n_rounds + 1))
    a.set_ylim(0.45, 1.75)
    a.set_xlabel("loop round")
    a.set_ylabel("loop score (lower is closer to human)")
    style(a)
    a.text(-0.12, 1.02, r"\textbf{a}", transform=a.transAxes, fontsize=8, va="bottom")

    # (b) cadence against the joint-angle RMSE
    for r in base:
        b.scatter(r["cadence_spm"], r["joint_rms_deg"], s=14, marker="D", facecolors=GRID, edgecolors=INK2,
                  linewidths=0.6, zorder=3)
    for r in cand:
        mark2(b, r["cadence_spm"], r["joint_rms_deg"], r)
    b.annotate("kept walk", (pick["cadence_spm"], pick["joint_rms_deg"]), xytext=(121.5, 5.45), color=SIG_DARK,
               fontsize=6.5, ha="left", arrowprops={"arrowstyle": "-", "color": SIG_DARK, "lw": 0.6})
    b.set_xlim(104, 130)
    b.set_ylim(5.2, 7.4)
    b.set_xlabel("cadence (steps/min)")
    b.set_ylabel(r"joint-angle RMSE to human (deg)")
    style(b)
    b.text(-0.17, 1.02, r"\textbf{b}", transform=b.transAxes, fontsize=8, va="bottom")

    # one legend for both panels
    h = [
        plt.Line2D([], [], ls="", marker="o", ms=5, mfc=SIG, mec="white", label="candidate"),
        plt.Line2D([], [], ls="", marker="o", ms=4, mfc="white", mec=SIG,
                   label=r"candidate outside 1.2--1.4\,m/s"),
        plt.Line2D([], [], ls="", marker="D", ms=3.5, mfc=GRID, mec=INK2, label="baseline seed (unchanged reward)"),
        plt.Line2D([], [], color=SIG_DARK, lw=1.0, label="best candidate so far"),
    ]
    fig.legend(handles=h, loc="upper center", ncol=4, frameon=False, fontsize=6.5, bbox_to_anchor=(0.5, 1.03))
    fig.savefig(OUT, bbox_inches="tight", pad_inches=0.02)
    print({"figure": OUT.name, "candidates": len(cand), "baseline": len(base), "best_passing": best,
           "baseline_range": (lo, hi), "pdf_bytes": OUT.stat().st_size})


if __name__ == "__main__":
    main()
