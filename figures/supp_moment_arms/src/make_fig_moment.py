"""Appendix figure: moment arms of selected muscles, our via-point paths against MyoFullBody's wrapped paths.

Data: data/moment_arms/
  moment_arms.csv, moment_arms_spine_ourkin.csv   one row per muscle and joint coordinate (convention r = -dl/dx)
  curves_main.npz, curves_spineC.npz              the swept curves the tables were computed from
  ref_pose_ranges.csv                             joint ranges of the 972 training and 108 held-out reference clips
Before drawing, every one of the 1,002 rows of moment_arms.csv is recomputed from the curves and must match to the
table's printed precision. In the main table x is the total lumbar rotation; in the second, MyoFullBody's paths are
driven by our spine kinematics.

Run: uv run --no-project --with matplotlib,numpy python -I make_fig_moment.py
Output: paper/figures/fig_moment.pdf
Text is set by LaTeX in the paper's fonts, so a TeX installation with the libertine and newtx packages is needed.
"""
import csv
import hashlib
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

MA = Path(__file__).resolve().parent / "data" / "moment_arms"
CURVES = MA
OUT = Path(__file__).resolve().parent.parent / "fig_moment.pdf"
SHA = {"moment_arms.csv": "72909edb49eec727ab69e19b20e5b3d40c86cf4c453ac53cee3a3f0d96696926",
       "moment_arms_spine_ourkin.csv": "d010c02fe852ae5b1b4b377d984d12642324be77a01b89bd10cd0c2d62664903",
       "ref_pose_ranges.csv": "69e1fbf34c8788e213fe3c574010af13cc2f5e9c60f8a0b58cfa760f21f53d63"}
for name, sha in SHA.items():
    got = hashlib.sha256((MA / name).read_bytes()).hexdigest()
    assert got == sha, (name, got)

BLUE, ORANGE = "#2a78d6", "#eb6834"
# one signature colour and line styles (figures/paper_style.py)
sys.path.insert(0, str(Path(__file__).resolve().parent))
import paper_style as ps  # noqa: E402
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
TEXT_W = 7.0
plt.rcParams.update({
    "font.size": 7, "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
    "legend.fontsize": 6.5, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
    "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
    "lines.linewidth": 1.4, "pdf.fonttype": 42, "font.family": "sans-serif",
    # the paper's fonts through LaTeX (acmart: T1, libertine type1, newtxmath libertine): text in Biolinum, symbols in
    # Libertine math, tick numbers in Biolinum with a true minus (matplotlib sets them in \mathdefault)
    "text.usetex": True,
    "text.latex.preamble": r"\usepackage[T1]{fontenc}\usepackage[tt=false, type1=true]{libertine}"
                           r"\usepackage[libertine]{newtxmath}"
                           r"\renewcommand{\mathdefault}[1]{\textsf{\mdsign#1\relax}}"
                           r"\def\mdsign#1#2\relax{\ifx-#1\textminus#2\else#1#2\fi}",
})


def load(tag, table):
    z = np.load(CURVES / f"curves_{tag}.npz")
    co, mus = list(z["coords"]), list(z["muscles"])
    rows = list(csv.DictReader(open(MA / table)))
    worst = 0.0
    for r in rows:
        d = z["r_ours"][co.index(r["coordinate"]), :, mus.index(r["muscle"])] - z["r_theirs"][co.index(r["coordinate"]), :, mus.index(r["muscle"])]
        for got, key in ((np.abs(d).max(), "max_diff_m"), (np.sqrt(np.mean(d ** 2)), "rms_diff_m")):
            err = abs(got - float(r[key]))
            assert err <= 1e-6 * abs(float(r[key])) + 1e-12, (tag, r["muscle"], r["coordinate"], key, got, r[key])
            worst = max(worst, err / max(abs(float(r[key])), 1e-12))
    print(f"curves_{tag}.npz reproduces {table}: {len(rows)} rows, worst relative error {worst:.1e}")
    table_rows = {(r["muscle"], r["coordinate"]): r for r in rows}

    def get(m, c):
        i, j = co.index(c), mus.index(m)
        return np.degrees(z["xs"][i]), 1000 * z["r_ours"][i, :, j], 1000 * z["r_theirs"][i, :, j], table_rows.get((m, c))
    return get


main = load("main", "moment_arms.csv")
spineC = load("spineC", "moment_arms_spine_ourkin.csv")

# the reference clips' extremes (ref_pose_ranges.csv: one row per clip of the 972 training and 108 held-out clips)
ref = list(csv.DictReader(open(MA / "ref_pose_ranges.csv")))
assert len(ref) == 1080, len(ref)
hip_max = max(float(r["max_hipflex_deg"]) for r in ref)
frames = sum(int(r["frames"]) for r in ref)
below50_r = frames - sum(int(r["frames_prosup_beyond_m50_r"]) for r in ref)
print(f"clips: largest hip flexion {hip_max:.1f} deg; right forearm below -50 deg on {below50_r} of {frames} frames")


def zero_cross(x, y):
    s = np.nonzero(np.sign(y[:-1]) != np.sign(y[1:]))[0]
    assert len(s) == 1, s
    i = s[0]
    return x[i] - y[i] * (x[i + 1] - x[i]) / (y[i + 1] - y[i])


MINUS = "\u2212"
# (title, x label, coordinate, [(muscle, in-plot label or None, label position in data units)])
PANELS = [
    # titles in sentence case and naming the muscles drawn; (a) and (b) label their two curves inside
    ("(a) Tibialis anterior\nand soleus", "ankle dorsiflexion (deg)", "ankle_angle_r",
     [("soleus_r", "soleus", (-5, -20)), ("tibant_r", "tibialis anterior", (-5, 20))]),
    ("(b) Biceps and triceps,\nlong heads", "elbow flexion (deg)", "elbow_flex_r",
     [("BIClong", "biceps, long head", (127, 10)), ("TRIlong", "triceps, long head", (127, -29))]),
    ("(c) Psoas fascicle\nfrom L1", "lumbar extension, sum of 5 levels (deg)", "lumbar_FE",
     [("Ps_L1_VB_r", None, None)]),
    ("(d) Iliacus", "hip flexion (deg)", "hip_flexion_r", [("iliacus_r", None, None)]),
    ("(e) Psoas", "hip flexion (deg)", "hip_flexion_r", [("psoas_r", None, None)]),
    ("(f) Supinator", "pronation (deg)", "pro_sup_r", [("SUP", None, None)]),
    ("(g) Biceps femoris,\nshort head", "knee flexion (deg)", "knee_angle_r", [("bfsh_r", None, None)]),
    ("(h) Biceps femoris,\nlong head", "knee flexion (deg)", "knee_angle_r", [("bflh_r", None, None)]),
]

fig, axes = plt.subplots(2, 4, figsize=(TEXT_W, 3.55))
fig.subplots_adjust(left=0.07, right=0.995, top=0.855, bottom=0.115, hspace=0.75, wspace=0.3)
for ax, (title, xlabel, coord, muscles) in zip(axes.ravel(), PANELS):
    for m, name, pos in muscles:
        x, ro, rt, row = main(m, coord)
        assert row is not None, (m, coord)
        ax.plot(x, ro, color=ps.SIG, linewidth=1.4, zorder=3)
        ax.plot(x, rt, color=ps.OTHER, linewidth=1.3, linestyle=ps.DASH, zorder=4)
        print(f"{m:10s} {coord:13s} max |diff| {1000 * float(row['max_diff_m']):5.1f} mm, max |r| ours {1000 * float(row['max_abs_r_ours_m']):5.1f}"
              f" / MyoFullBody {1000 * float(row['max_abs_r_theirs_m']):5.1f} mm, wraps in MyoFullBody {row['theirs_wraps']}")
        if coord == "lumbar_FE":
            xc, _, rc, rowc = spineC(m, coord)
            assert np.array_equal(xc, x) and rowc is not None
            ax.plot(xc, rc, color=INK, linewidth=0.9, linestyle=(0, (1, 1.4)), zorder=5)
            print(f"   their paths on our spine kinematics: max |diff| {1000 * float(rowc['max_diff_m']):.1f} mm")
        if name:
            ax.text(*pos, name, ha="right" if coord == "elbow_flex_r" else "center", va="center", fontsize=6.2, color=INK)
        if coord == "hip_flexion_r":
            xz = zero_cross(x, ro)
            ax.plot([xz], [0], marker="o", markersize=3, color=ps.SIG, zorder=6)
            ax.annotate(f"{xz:.0f}°", (xz, 0), xytext=(4, 5), textcoords="offset points", fontsize=6, color=INK, ha="left")
            ax.axvline(hip_max, color=INK2, linewidth=0.7, linestyle=(0, (3, 2)))
            ax.text(hip_max - 3, -36, f"largest in\nour clips,\n{hip_max:.0f}°", ha="right", va="bottom", fontsize=6, color=INK2)
            print(f"   {m}: ours crosses zero at {xz:.1f} deg; ours at 120 deg {ro[-1]:.1f} mm, MyoFullBody {rt[-1]:.1f} mm")
        if coord == "pro_sup_r":
            xz = zero_cross(x, ro)
            ax.plot([xz], [0], marker="o", markersize=3, color=ps.SIG, zorder=6)
            ax.annotate(f"{xz:.1f}°".replace("-", MINUS), (xz, 0), xytext=(4, -7), textcoords="offset points", fontsize=6, color=INK)
            print(f"   SUP: ours crosses zero at {xz:.1f} deg, ours max {ro.max():.1f} mm; MyoFullBody {rt.min():.1f} to {rt.max():.1f} mm")
        if coord == "knee_angle_r":
            for y, col, dy in ((ro, ps.SIG, -8), (rt, ps.OTHER, 6)):
                k = int(np.argmax(y))
                ax.plot([x[k]], [y[k]], marker="o", markersize=2.6, color=col, zorder=6)
                ax.annotate(f"{y[k]:.0f} mm", (x[k], y[k]), xytext=(0, dy), textcoords="offset points", fontsize=6, color=INK, ha="center")
            print(f"   {m} peak: ours {ro.max():.1f} mm at {x[np.argmax(ro)]:.0f} deg, MyoFullBody {rt.max():.1f} mm at {x[np.argmax(rt)]:.0f} deg")
    ax.axhline(0, color=INK2, linewidth=0.5)
    ax.grid(axis="y", color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)
    ax.set_title(title, fontsize=6.6, loc="left", color=INK, linespacing=1.0)
    ax.set_xlabel(xlabel, fontsize=6.5)
    ax.set_xlim(x[0], x[-1])
for ax in axes[:, 0]:
    ax.set_ylabel("moment arm (mm)")
axes[0, 1].set_ylim(-34, 47)
axes[0, 2].set_ylim(-70, 15)
for ax in (axes[0, 3], axes[1, 0]):
    ax.set_ylim(-45, 52)
for ax in (axes[1, 2], axes[1, 3]):
    ax.set_ylim(-5, 62)
handles = [plt.Line2D([], [], color=ps.SIG, linewidth=1.4), plt.Line2D([], [], color=ps.OTHER, linewidth=1.3, linestyle=ps.DASH),
           plt.Line2D([], [], color=INK, linewidth=0.9, linestyle=(0, (1, 1.4)))]
fig.legend(handles, ["ours", "MyoFullBody", "MyoFullBody's paths on our spine kinematics (c)"],
           loc="upper center", ncol=3, frameon=False, fontsize=6.5, bbox_to_anchor=(0.5, 1.0), handlelength=2.4, columnspacing=1.6)
fig.savefig(OUT)
print("wrote", OUT)
