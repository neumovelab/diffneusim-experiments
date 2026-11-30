"""Compare one policy's rollout in MuJoCo with DiffNeuSim's rollout of the same clip, state by state.

Inputs: MuJoCo's states (run/held_out.py or run/single_clip.py --states: q, qd, lce, activation per control step, row k = after
k steps) and DiffNeuSim's record of the same rollout (q, a and, where recorded, lce; its last row is the env's auto-reset state,
so it is dropped). q is DiffNeuSim's fullbody layout (40 coordinates: root position, root quaternion wxyz, then the joints in
body order), which MuJoCo's states use too (run/r14model.R14.get_q40).

  python check/compare_rollouts.py MUJOCO_STATES.npz DIFFNEUSIM_RECORD.npz [--json out.json] [--policy NAME]

--policy NAME (a single-clip policy of INPUTS.toml) adds its checkpoint sha256, clip, length and each simulator's return and
completion under the code rule 1 m / 1 m / 1 rad, read from results/single_clip.json.
"""
import argparse
import json
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "run"), str(HERE.parent)]
import inputs  # noqa: E402
import r14_policy as P  # noqa: E402


def compare(mj, dn):
    qm, qd = np.asarray(mj["q"], np.float64), np.asarray(dn["q"], np.float64)
    L = min(len(qm), len(qd) - 1)            # DiffNeuSim's last row is the auto-reset state
    droot = np.linalg.norm(qm[:L, :3] - qd[:L, :3], axis=1)
    dq = np.degrees(np.abs(qm[:L, P.HINGE] - qd[:L, P.HINGE]))
    out = dict(frames=L, seconds=L * 0.01,
               root_mm=dict(mean=1e3 * float(droot.mean()), max=1e3 * float(droot.max()), t_max_s=0.01 * int(droot.argmax()),
                            end=1e3 * float(droot[-1])),
               hinge_deg=dict(mean=float(dq.mean()), max=float(dq.max()), t_max_s=0.01 * int(dq.max(1).argmax()),
                              mean_at_end=float(dq[-1].mean())))
    # inverted frames (DiffNeuSim's root z axis pointing down: 1 - 2 (qx^2 + qy^2) < 0), e.g. a handstand
    w, x, y, z = qd[:L, 3:7].T
    inv = (1.0 - 2.0 * (x * x + y * y)) < 0.0
    if inv.any():
        out["inverted"] = dict(frames=int(inv.sum()), t_first_s=0.01 * int(np.argmax(inv)), t_last_s=0.01 * int(L - 1 - np.argmax(inv[::-1])),
                               root_mm_mean=1e3 * float(droot[inv].mean()), root_mm_max=1e3 * float(droot[inv].max()),
                               hinge_deg_mean=float(dq[inv].mean()))
    if "a" in dn:
        da = np.abs(np.asarray(mj["activation"])[:L] - np.asarray(dn["a"])[:L])
        out["activation_abs"] = dict(mean=float(da.mean()), max=float(da.max()))
    if "lce" in dn:
        lm, ld = np.asarray(mj["lce"])[:L], np.asarray(dn["lce"], np.float64)[:L]
        dl = np.abs(lm - ld) / np.abs(ld)
        out["lce_rel"] = dict(mean=float(dl.mean()), max=float(dl.max()))
    # per 0.5 s windows: how the difference grows
    out["by_half_second"] = [dict(t=round(0.5 * (i + 1), 1), root_mm_max=1e3 * float(droot[s:s + 50].max()),
                                  hinge_deg_mean=float(dq[s:s + 50].mean())) for i, s in enumerate(range(0, L, 50))]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mujoco")
    ap.add_argument("diffneusim")
    ap.add_argument("--json", default=None)
    ap.add_argument("--policy", default=None)
    a = ap.parse_args()
    res = compare(np.load(a.mujoco), np.load(a.diffneusim))
    if a.policy:
        row = next(x for x in json.loads((HERE.parent / "results/single_clip.json").read_text()) if x["policy"] == a.policy)
        e = inputs.TOML["single"][a.policy]
        assert row["checkpoint_sha256"] == e["checkpoint"]["sha256"]
        res = dict(policy=a.policy, group=e["group"], checkpoint_sha256=e["checkpoint"]["sha256"], clip=row["clip"],
                   clip_seconds=0.01 * (row["T"] - 1),
                   code_rule={sim: dict(norm_return=row["code"][k]["norm_return"], completes=not row["code"][k]["failed"])
                              for sim, k in (("mujoco", "mj"), ("diffneusim", "dn"))},
                   mujoco_states=pathlib.Path(a.mujoco).name, diffneusim_record_sha256=inputs.sha256(a.diffneusim), **res)
    print(json.dumps({k: v for k, v in res.items() if k != "by_half_second"}))
    if a.json:
        pathlib.Path(a.json).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
