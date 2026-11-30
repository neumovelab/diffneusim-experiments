"""The tracked jump (R7): tendon elastic energy per control step, whole body, triceps surae and knee extensors, on the CPU.

From a rollout record that keeps every substep's fibre length and activation (INPUTS.toml [jump] r7_*_energy: lce_in, lce, a per 2 ms
substep; its control-step q equals the scorer's rollout bitwise):
TENDON ENERGY (Millard 2013, the model's own curves): at each substep's solved state the tendon force equals the fibre side of the engine's
residual: F_T / F_max = cos(phi) (A f_L(l0) f_V(v0) + f_PE + beta v0), with l_ce the substep's output, v_ce = (l_ce - l_ce_in) / dt_sub, A the
substep's activation (diffneusim_experiments.rl.millard_curves_torch.mtu_forces, the reward's port of those curves). The tendon strain x = l_T / l_slack
is f_T's inverse at that force on the muscle's own tendon table (kMCurveTFL of its set), and the stored energy is
U = F_max l_slack integral_{x0}^{x} f_T(s) ds (trapezoid on a 1e-6 grid of the table's own Hermite evaluation). Where the fibre side is <= 0 the
tendon is slack: U = 0 (counted). A rigid-tendon muscle (case rigid = 1) stores nothing: U = 0 by construction.

Ported from the paper's read (jump_series_read.py of 2026-11-21, its tendon-energy part) to package imports; the arithmetic is unchanged.
The body's muscle case is the package's (its model fields equal the case the read used). Writes, per body, the per-step energies and
triceps surae activations (the columns of the paper's figure data, jump_*.csv of its figure sources; expected/ holds them) and the peaks.
  python eval/jump_r7/tendon_energy.py OUT_DIR
"""
import csv
import json
import pathlib
import sys
if sys.version_info >= (3, 11):
    import tomllib
else:                                   # Python 3.10: the same parser, as a package (a dependency there)
    import tomli as tomllib

import numpy as np
import torch
from diffneusim import _paths
from diffneusim.model import body_path
from diffneusim_experiments.rl import millard_curves_torch as M

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent)]
import inputs  # noqa: E402

OUT = pathlib.Path(sys.argv[1])
OUT.mkdir(parents=True, exist_ok=True)
BODIES = tomllib.loads((_paths.ROOT / "models" / "BODIES.toml").read_text())
peaks = {}
for name in ("r7_elastic_energy", "r7_rigid_energy"):
    e = inputs.TOML["jump"][name]
    body = e["body"]
    case = str(_paths.ROOT / "models" / BODIES[body]["case"])
    jm = body_path(body)
    E = np.load(inputs.path(e))
    names = [m["name"] for m in json.load(open(jm))["muscles"]]
    NM = len(names)
    lce_in, lce, a = E["lce_in"], E["lce"], E["a"]                      # [T, NSUB, NM]
    T, NSUB, _ = lce.shape
    dsub = float(E["sub_dt"]); dt = float(E["dt"])
    assert lce.shape[2] == NM and abs(NSUB * dsub - dt) < 1e-12 and int(E["gate_bitwise"]) == 1
    p = M.case_table(case, names, "cpu", torch.float64)
    C = M._kg().load_case(case)
    rigid = C["rigid"].astype(bool)
    L = torch.as_tensor(lce.reshape(-1, NM).T.copy()); V = torch.as_tensor(((lce - lce_in) / dsub).reshape(-1, NM).T.copy())
    A = torch.as_tensor(a.reshape(-1, NM).T.copy())
    F, _ = M.mtu_forces(L, V, A, p)                                      # (NM, T NSUB), N: the fibre side = F_max f_T at the solved state
    f = (F / p["F_max"]).numpy()
    U = np.zeros_like(f)
    nslack = 0
    for s in np.unique(C["mset"]):
        ci = 4 * int(s) + 2
        tv = M._curve_view(C, np.array([ci]), "cpu", torch.float64)
        x0, x1 = float(C["mc_f"][ci][0]), float(C["mc_f"][ci][1])
        xs = np.arange(x0, x1 + 0.05, 1e-6)
        fs = M.curve(torch.as_tensor(xs)[None, :], tv, p["knots"]).numpy()[0]
        assert np.all(np.diff(fs) >= -1e-12), "the tendon curve is not monotone on its grid"
        Us = np.concatenate([[0.0], np.cumsum(0.5 * (fs[1:] + fs[:-1]) * np.diff(xs))])
        m = np.flatnonzero((C["mset"] == s) & ~rigid)
        for i in m:
            y = f[i]
            pos = y > fs[0]
            nslack += int((~pos).sum())
            x = np.interp(y[pos], fs, xs)
            assert y[pos].max(initial=0) <= fs[-1], (names[i], float(y.max()), fs[-1])
            U[i, pos] = float(C["fmax"][i]) * float(C["lslack"][i]) * np.interp(x, xs, Us)
    U = U.T.reshape(T, NSUB, NM)
    G = {"whole_body": list(range(NM)),
         "triceps_surae": [names.index(f"{m}_{s}") for s in "rl" for m in ("gaslat", "gasmed", "soleus")],
         "knee_extensors": [names.index(f"{m}_{s}") for s in "rl" for m in ("recfem", "vasint", "vaslat", "vasmed")]}
    ts = G["triceps_surae"]
    with open(OUT / f"{name}_per_step.csv", "w", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["t_s"] + [f"ts_act_{names[i]}" for i in ts] + ["ts_act_mean"] + [f"U_{g}_J" for g in G])
        for k in range(T):
            act = a[k, -1, ts]
            w.writerow([round(dt * (k + 1), 4)] + [f"{x:.5f}" for x in act] + [f"{act.mean():.5f}"]
                       + [f"{U[k, -1, G[g]].sum():.4f}" for g in G])
    Ub = U[:, -1, G["whole_body"]].sum(1); Uc = U[:, -1, G["triceps_surae"]].sum(1)
    peaks[name] = dict(body=body, control_steps=T, substeps=NSUB, rigid_muscles=int(rigid.sum()), slack_muscle_substeps=nslack,
                       U_whole_body_peak_J=round(float(Ub.max()), 3), U_whole_body_peak_at_s=round(dt * (float(Ub.argmax()) + 1), 2),
                       U_triceps_surae_peak_J=round(float(Uc.max()), 3))
    print(name, json.dumps(peaks[name]), flush=True)
(OUT / "peaks.json").write_text(json.dumps(peaks, indent=1) + "\n")
