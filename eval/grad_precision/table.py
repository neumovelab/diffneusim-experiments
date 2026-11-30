"""Supplementary Table S2: the precision of the production gradient over 1, 4 and 16 control steps, recomputed from the recorded run.

The run compared the engine's float32 production gradient with float64 central finite differences of the CPU float64 law over the
same N-step rollout, from the same start states: per state K = 4 random directional pairs (delta_k, w_k), the production's
<J' w_k, delta_k> against the central difference of <w_k, out_N(x + e delta_k)>, e in (1e-4, 1e-5, 1e-6, 1e-7), on 32 states with
foot contact ("contact") and the same states lifted 0.5 m with no floor pair in any substep ("air"). A pair whose +-e rollout changes
any substep's rigid decision or muscle branch is kinked at that e and left out. This script is the run's report step, its arithmetic
unchanged: it reads the recorded production derivatives (gpu.npz) and finite differences (fd_law.npz) and writes, per cell and N, the
clean pairs at e = 1e-6 and the median, 90th percentile and maximum relative error. The run itself (the start states' preparation,
the GPU derivatives and the CPU float64 finite differences) used the development tree's gate stack, which does not ship.
  python eval/grad_precision/table.py OUT.csv
"""
import csv
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import inputs  # noqa: E402

NS = (1, 4, 16)
EPS = (1e-4, 1e-5, 1e-6, 1e-7)
CELLS = ("contact", "air")


def rows_of(G, F, tag="law"):
    rows = []
    for c, N, rule in [(c, N, r) for c in CELLS for N in NS for r in ("strict", "relaxed_post_hoc")]:
        g = G[f"{c}_{N}"]
        if rule == "strict":
            f = F[f"{c}_{N}"]                      # [len(EPS), n, K]
        else:
            if f"{c}_{N}_all" not in F.files:
                continue
            f = np.where(F[f"{c}_{N}_relaxed"], F[f"{c}_{N}_all"], np.nan)
        i6 = EPS.index(1e-6)
        r6 = np.abs(g - f[i6]) / np.maximum(np.abs(f[i6]), 1e-300)
        rall = np.abs(g[None] - f) / np.maximum(np.abs(f), 1e-300)
        best = np.where(np.isfinite(rall), rall, np.inf).min(0)
        fl = np.abs(f[EPS.index(1e-7)] - f[i6]) / np.maximum(np.abs(f[i6]), 1e-300)
        ok6, okb = np.isfinite(r6), np.isfinite(best)
        q = lambda x, p: float(np.quantile(x, p)) if len(x) else float("nan")  # noqa: E731
        rows.append(dict(truth=tag, rule=rule, cell=c, N=N, pairs=int(r6.size), clean_1e6=int(ok6.sum()),
                         clean_fraction_1e6=float(ok6.mean()), kinked_all_eps=int((~okb).sum()),
                         rel_1e6_median=q(r6[ok6], 0.5), rel_1e6_p90=q(r6[ok6], 0.9), rel_1e6_max=float(r6[ok6].max()) if ok6.any() else float("nan"),
                         best_median=q(best[okb], 0.5), best_p90=q(best[okb], 0.9), best_max=float(best[okb].max()) if okb.any() else float("nan"),
                         floor_median=q(fl[np.isfinite(fl)], 0.5), gpu_nonfinite=int((~np.isfinite(g)).sum())))
    return rows


def main():
    if {"-h", "--help"} & set(sys.argv[1:]):
        sys.exit(print(__doc__) or 0)
    out = pathlib.Path(sys.argv[1])
    G = np.load(inputs.path("grad_precision", "gpu"))
    F = np.load(inputs.path("grad_precision", "fd_law"))
    rows = rows_of(G, F)
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(" ".join(f"{k}={v:.3e}" if isinstance(v, float) else f"{k}={v}" for k, v in r.items()), flush=True)


if __name__ == "__main__":
    main()
