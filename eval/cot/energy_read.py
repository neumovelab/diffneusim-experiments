"""Per-muscle data for the energy reads (2026-11-21; the Bhargava / Umberger energies are computed from these data
elsewhere). Reads one start's <stem>_start{w}_energy.npz (eval_tw14.py D16_EVAL_ENERGY=1: u per control step, l_ce / a at the step's input
and at each of its NSUB substeps) and rebuilds each substep's force with the engine's own law, millard_curves_torch.mtu_forces (F_MTU and the
active fibre force F_max a f_L f_V), v_ce = (l_ce - l_ce_prev) / dt_sub as muscle.h defines it (> 0 lengthening). Window: control steps W0..W1-1
(default 500..999, the steady second half the speed read uses).
Writes OUT.npz (per substep over the window: u (held over the step), a, l_ce, v_ce, F_mtu, F_fib = F_MTU / cos(phi), F_ce_act, cos_phi; and per
muscle F_max, l_opt, v_max, names) and OUT.csv (per muscle: mean u, mean a, mean l_ce / l_opt, mean v / v_max signed and absolute, mean F_MTU / F_max,
positive and negative fibre power in W averaged over the window; fibre power = -F_fib v_ce, positive when shortening).
eval/: copied from the paper's capture tools unchanged except the import of millard_curves_torch, now the package's.
  python eval/cot/energy_read.py ENERGY.npz BODY_FILE CASE_DIR OUT_STEM [W0 W1]"""
import csv
import json
import sys

import numpy as np
import torch

from diffneusim_experiments.rl import millard_curves_torch as M  # noqa: E402  (eval/: the package's copy of the same module)

DT_CTRL, NSUB_EXPECT = 0.01, 5
if {"-h", "--help"} & set(sys.argv[1:]):   # usage: the docstring
    sys.exit(print(__doc__) or 0)
f_en, jmodel, case_dir, out = sys.argv[1:5]
w0, w1 = (int(sys.argv[5]), int(sys.argv[6])) if len(sys.argv) > 6 else (500, 1000)
E = np.load(f_en)
u, lce0, a0, lsub, asub = E["u"], E["lce0"], E["a0"], E["lce_sub"], E["a_sub"]        # [T, NM], [T, NM], [T, NM], [T, NSUB, NM] x2
T, NSUB, NM = lsub.shape
assert NSUB == NSUB_EXPECT and u.shape == (T, NM) and asub.shape == lsub.shape, (u.shape, lsub.shape, asub.shape)
assert 0 <= w0 < w1 <= T, (w0, w1, T)
dt = DT_CTRL / NSUB
names = [m["name"] for m in json.load(open(jmodel))["muscles"]]
assert len(names) == NM, (len(names), NM)
p = M.case_table(case_dir, names, "cpu", torch.float64)
# substep inputs: l_ce before substep k is substep k-1's output, or the control step's input for k = 0
prev = np.concatenate([lce0[:, None, :], lsub[:, :-1, :]], axis=1)                   # [T, NSUB, NM]
L = lsub[w0:w1].reshape(-1, NM).astype(np.float64)
V = ((lsub - prev)[w0:w1] / dt).reshape(-1, NM).astype(np.float64)
A = asub[w0:w1].reshape(-1, NM).astype(np.float64)
U = np.repeat(u[w0:w1], NSUB, axis=0).astype(np.float64)
lt, vt, at = (torch.as_tensor(x.T.copy()) for x in (L, V, A))                         # (NM, N), as mtu_forces takes them
F_mtu, F_ce = (x.numpy().T for x in M.mtu_forces(lt, vt, at, p))
cosp = M.cos_pennation(lt, p).numpy().T
# the active force-length factor f_L and the isometric force F_iso = F_max a f_L, the engine's own curve (millard_curves_torch)
fL = M.curve(lt / p["l_opt"], p["afl"], p["knots"]).numpy().T
F_iso = (p["F_max"] * at).numpy().T * fL
# the forward (x) COM distance over the window, from the reward's own world COM after each control step (energy npz key com, if present).
# com[t] = the COM after control step t. The LAST step of an episode is followed by the env's auto-reset, which re-baselines the reward's stored
# COM (com[T - 1] reads [0, 0, 0] on every time-limit record: v2's first read took 0 - COM(w0) and printed a negative distance). So the
# distance runs from the COM before step w0 (com[w0 - 1]) to the COM after step w1 - 2 (com[w1 - 2]), (w1 - 1 - w0) control steps, and no step
# inside that range may jump (a reset inside the window FAILS the read).
com_dist = com_dt = None
if "com" in E.files:
    cx = E["com"][w0 - 1:w1 - 1, 0].astype(np.float64)
    assert cx.shape[0] == w1 - w0 and np.abs(np.diff(cx)).max() < 0.5 and np.abs(E["com"][w1 - 2]).max() > 0, (f_en, np.abs(np.diff(cx)).max())
    com_dist, com_dt = float(cx[-1] - cx[0]), (w1 - 1 - w0) * DT_CTRL
F_fib = F_mtu / np.where(cosp > 0, cosp, np.nan)
P_fib = -F_fib * V                                                                      # > 0 when shortening under load
Fmax, lopt, vmax = (p[k].numpy()[:, 0] for k in ("F_max", "l_opt", "v_max"))
np.savez(out + ".npz", u=U.astype(np.float32), a=A.astype(np.float32), l_ce=L.astype(np.float32), v_ce=V.astype(np.float32),
         F_mtu=F_mtu.astype(np.float32), F_fib=F_fib.astype(np.float32), F_ce_act=F_ce.astype(np.float32), cos_phi=cosp.astype(np.float32),
         f_L=fL.astype(np.float32), F_iso=F_iso.astype(np.float32), com_dist_m=np.float64(np.nan if com_dist is None else com_dist),
         com_dt_s=np.float64(np.nan if com_dt is None else com_dt),
         F_max=Fmax, l_opt=lopt, v_max=vmax, names=np.array(names), dt_sub=dt, window=np.array([w0, w1]))
with open(out + ".csv", "w", newline="") as fh:
    wr = csv.writer(fh)
    wr.writerow(["muscle", "F_max_N", "l_opt_m", "v_max_lopt_per_s", "mean_u", "mean_a", "mean_lce_over_lopt", "mean_v_over_vmax_signed",
                 "mean_abs_v_over_vmax", "mean_Fmtu_over_Fmax", "pos_fibre_power_W", "neg_fibre_power_W"])
    for i, n in enumerate(names):
        vv = V[:, i] / (lopt[i] * vmax[i])
        pw = np.nan_to_num(P_fib[:, i])
        wr.writerow([n, f"{Fmax[i]:.2f}", f"{lopt[i]:.5f}", f"{vmax[i]:.2f}", f"{U[:, i].mean():.4f}", f"{A[:, i].mean():.4f}",
                     f"{(L[:, i] / lopt[i]).mean():.4f}", f"{vv.mean():+.4f}", f"{np.abs(vv).mean():.4f}", f"{(F_mtu[:, i] / Fmax[i]).mean():.4f}",
                     f"{pw.clip(min=0).mean():.3f}", f"{pw.clip(max=0).mean():.3f}"])
tot_pos, tot_neg = np.nan_to_num(P_fib).clip(min=0).sum(1).mean(), np.nan_to_num(P_fib).clip(max=0).sum(1).mean()
print(f"[energy_read] {f_en}: window {w0}-{w1} ({(w1 - w0) * DT_CTRL:.1f} s, {L.shape[0]} substeps), {NM} muscles; mean u {U.mean():.3f}, a {A.mean():.3f}; "
      f"summed fibre power positive {tot_pos:.1f} W, negative {tot_neg:.1f} W; non-finite F_fib {int((~np.isfinite(F_fib)).sum())}; "
      f"forward COM distance {com_dist if com_dist is None else round(com_dist, 4)} m over {com_dt} s (COM speed {None if com_dist is None else round(com_dist / com_dt, 3)} m/s) -> {out}.npz / .csv")
