"""Fig. simsim: open-loop difference between the GPU engine and MuJoCo on the Unitree G1.

Data: data/g1_openloop/series_b.npz: the GPU single-precision engine's recorded controls of one side-kick policy,
replayed without feedback from 8 start frames for 150 control steps of 20 ms. Pair "B" is the GPU engine against
MuJoCo 3.16.0; the other pairs are named in the file.
Run: uv run --no-project --with matplotlib,numpy python -I make_fig_simsim.py
Outputs: paper/figures/fig_simsim.pdf, and fig_simsim_numbers.txt beside this script
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
Z = np.load(HERE / "data" / "g1_openloop" / "series_b.npz", allow_pickle=True)
DT = 0.02
pairs = sorted(set(str(p) for p in Z["pair"]))
numbers = ["pairs in the file: " + ", ".join(pairs)]


def table(pair, key):
    m = Z["pair"] == pair
    starts = sorted(set(Z["start"][m].tolist()))
    out = np.full((len(starts), 151), np.nan)
    for i, s in enumerate(starts):
        k = m & (Z["start"] == s)
        out[i, Z["step"][k]] = Z[key][k]
    return out


BASE = [p for p in pairs if "1e-09" in p or "1e-9" in p]
assert "B" in pairs and len(BASE) == 1, pairs
plt.rcParams.update({"font.size": 6.5, "axes.labelsize": 6.5, "xtick.labelsize": 6, "ytick.labelsize": 6, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.linewidth": 0.6, "legend.fontsize": 6, "legend.frameon": False,
                     "font.family": "sans-serif", "pdf.fonttype": 42})
fig, axes = plt.subplots(1, 2, figsize=(3.33, 1.95))
t = np.arange(151) * DT
for ax, key, lab in zip(axes, ("root_mm", "rms_joint_deg"), ("difference in root position (mm)", "difference in joint angles (deg)")):
    a, b = table("B", key), table(BASE[0], key)
    for row in a:
        ax.plot(t[1:], row[1:], color="#2a78d6", lw=0.5, alpha=0.45)
    ax.plot(t[1:], np.nanmedian(a, 0)[1:], color="#2a78d6", lw=1.2, label="DiffNeuSim against MuJoCo")
    ax.plot(t[1:], np.nanmedian(b, 0)[1:], color="#222222", lw=0.8, ls="--", label="DiffNeuSim against itself, targets shifted by $10^{-9}$ rad")
    ax.set_yscale("log")
    ax.set_xlabel("time (s)", labelpad=1)
    ax.set_ylabel(lab, labelpad=1)
    ax.set_xlim(0, 3)
    n = np.sum(~np.isnan(a), 0)
    for s in (10, 50, 100, 150):
        numbers.append(f"{key} step {s}: B median {np.nanmedian(a[:, s]):.3e}, max {np.nanmax(a[:, s]):.3e}, starts {n[s]} of {a.shape[0]}; "
                       f"baseline {BASE[0]} median {np.nanmedian(b[:, s]):.3e}")
    last = [row[~np.isnan(row)][-1] for row in a]
    numbers.append(f"{key}: at each start's last step, worst {max(last):.3e}")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=1, handlelength=2.2, labelspacing=0.3, borderaxespad=0.2)
fig.subplots_adjust(left=0.15, right=0.99, top=0.80, bottom=0.17, wspace=0.55)
fig.savefig(HERE.parent / "fig_simsim.pdf")
(HERE / "fig_simsim_numbers.txt").write_text("\n".join(numbers) + "\n")
print("\n".join(numbers))
