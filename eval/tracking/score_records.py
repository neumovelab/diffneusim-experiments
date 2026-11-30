"""Supplementary Tables S8 (individual motions) and S12 (specialists): tracking accuracy from each policy's scoring record, on the CPU.

Each record (written by the run's scorer: one deterministic rollout, mean actions, from frame 0 on the policy's own clip) holds q /
q_ref per frame (T, 40), the per-step deviation triple mm (T-1, 3) = (mean ||rpos_sim - rpos_ref|| over the 16 non-pelvis sites,
||pelvis_sim - pelvis_ref||, root angle), rew, done, clip_end. q[t+1] is the post-step state of step t; the LAST row is the
automatic reset to frame 0.

Per record and rule (table2 = MuscleMimic's 0.5 m / 0.5 m / off; code = 1 m / 1 m / 1 rad, the paper's "completes"), over the steps
the rule counts: completion (no failure to the clip's end), coverage, MuscleMimic's relative site error err_rpos (cm: RMS over 16
sites and xyz, world axes), MPKPE = their absolute site error (mm, mean over 17 sites of ||p_sim - p_ref||), root-relative MPKPE (mm,
the record's mm[:,0]), root position error (cm, the record's mm[:,1]: Euclidean, and / sqrt(3) as MuscleMimic's code reports it),
joint-angle RMSE (deg, mm_metrics.err_joint_pos with rotation-vector balls, root excluded).
Site positions: eval/common/sites.py (the body's own forward kinematics and the imitation task's site placement). FAIL-CLOSED GATE:
the recomputed mean over 16 sites of ||rpos_sim - rpos_ref|| must equal the record's mm[t, 0] at every step that has a post-step q
(1e-5 m).

Ported from the paper's scorer (oneclip_metrics.py of 2026-11-25) to package imports; the arithmetic is unchanged.
  python eval/tracking/score_records.py OUT.csv        (records from INPUTS.toml [tracking.oneclip] and [tracking.specialists])
"""
import csv
import math
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parent / "common")]
import inputs  # noqa: E402
import mm_metrics as MM  # noqa: E402
from sites import sites  # noqa: E402

OUT = pathlib.Path(sys.argv[1])
MM_TERMS = (("qpos", 0.1, 10.0), ("qvel", 0.1, 2.0), ("root_pos", 0.1, 10.0), ("root_vel", 0.1, 10.0),
            ("rpos", 0.6, 100.0), ("rquat", 0.01, 10.0), ("rvel_rot", 0.1, 0.1), ("rvel_lin", 0.1, 0.1))   # the reward's terms
MAX_R = float(sum(w for _, w, _ in MM_TERMS))
RULES = {"table2": (0.5, 0.5, math.inf), "code": (1.0, 1.0, 1.0)}
LAYOUT = MM.layout_root_excluded(40, 0, ((3, 4), (24, 4), (32, 4)))


def score(rec, T, rule):
    """the run scorer's score() verbatim (its float32 accounting)"""
    ts, tr, ta = (np.float32(x) for x in rule)
    alive, failed, ret, steps, fail_step, phys = True, False, np.float32(0.0), 0, None, False
    for t, (r, (site, root, ang), done, ce) in enumerate(zip(rec["rew"], rec["mm"], rec["done"], rec["clip_end"])):
        if not alive:
            break
        fail_now = bool((np.float32(site) > ts) or (np.float32(root) > tr) or (np.float32(ang) > ta))
        if not fail_now:
            ret = np.float32(ret + np.float32(r))
            steps += 1
        phys_end = done and not ce and not fail_now
        if fail_now and fail_step is None:
            fail_step = t
        phys = bool(phys or phys_end)
        failed = failed or fail_now or phys_end
        alive = not fail_now and not done
    den = np.float32(np.float32(T - 1) * np.float32(MAX_R))
    return dict(norm_return=float(np.float32(ret / den)), failed=failed, steps=steps, fail_step=fail_step, phys_end=phys)


rows = []
for group in ("oneclip", "specialists"):
    for label, e in inputs.TOML["tracking"][group].items():
        if not isinstance(e, dict):
            continue
        rec = dict(np.load(inputs.path(e)))
        T = int(rec["q"].shape[0])   # frames: the record's own length
        assert T == e["frames"], (label, T)
        q, qr, mm = rec["q"], rec["q_ref"], rec["mm"].astype(np.float64)
        assert q.shape == qr.shape == (T, 40) and mm.shape == (T - 1, 3), (label, q.shape, mm.shape, T)
        # the post-step states that exist: q[1 .. T-2] (q[T-1] is the reset row)
        P, R = sites(q[1:T - 1]), sites(qr[1:T - 1])
        rel_s, rel_r = MM.rel_site_pos(P), MM.rel_site_pos(R)
        gate = np.linalg.norm(rel_s - rel_r, axis=-1).mean(-1)                 # (T-2,) the record's mm[:, 0] for steps 0 .. T-3
        gmax = float(np.abs(gate - mm[:T - 2, 0]).max())
        assert gmax <= 1e-5, f"{label}: the CPU site geometry is not the scorer's (max |d| {gmax:.3g} m against mm[:,0])"
        err_rpos = MM.err_rpos(rel_s, rel_r)
        err_abs = np.linalg.norm(P - R, axis=-1).mean(-1)
        err_jnt = MM.err_joint_pos(q[1:T - 1], qr[1:T - 1], LAYOUT, "rotvec")
        for rn, rule in RULES.items():
            s = score(rec, T, rule)
            n = s["steps"] if s["failed"] else T - 1                            # steps the rule counts (a completed clip: all T - 1)
            nq = min(n, T - 2)                                                  # those with a recorded post-step q
            rows.append(dict(
                group=group, policy=label, rule=rn, frames=T,
                completed=int(not s["failed"]), fail_step="" if s["fail_step"] is None else s["fail_step"],
                coverage=round((n + 1) / T, 4), norm_return=round(s["norm_return"], 4),
                site_err_cm=round(100 * float(err_rpos[:nq].mean()), 3),
                mpkpe_mm=round(1000 * float(err_abs[:nq].mean()), 2),
                rel_mpkpe_mm=round(1000 * float(mm[:n, 0].mean()), 2),
                root_err_cm=round(100 * float(mm[:n, 1].mean()), 3),
                root_err_mm_code_cm=round(100 * float(mm[:n, 1].mean()) / math.sqrt(3), 3),
                joint_rmse_deg=round(float(np.degrees(err_jnt[:nq].mean())), 3),
                steps_counted=n, steps_with_q=nq, fk_gate_max_m=f"{gmax:.2e}"))
        print(f"{label}: gate {gmax:.1e} m; table2 {'complete' if rows[-2]['completed'] else 'fail@' + str(rows[-2]['fail_step'])}, "
              f"site {rows[-2]['site_err_cm']} cm, MPKPE {rows[-2]['mpkpe_mm']} mm, joint {rows[-2]['joint_rmse_deg']} deg", flush=True)
OUT.parent.mkdir(parents=True, exist_ok=True)
with open(OUT, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
print("wrote", OUT, len(rows), "rows")
