"""One-shot sim2sim of DiffNeuSim's 30 single-clip imitation policies on the R14 MJCF, against DiffNeuSim's own records.

The policies (INPUTS.toml [single.*]), all on the R14 body, law and 708 observations:
  specialist  the paper's specialists and the R7 jump, fine-tuned from the R14 generalist on one clip
  fig2a       the paper's Fig. 2a policies, one clip learned from scratch (the reported checkpoint)
  benchmark   the imitation-time benchmark (19 runs): per clip the reported checkpoint (first of three
              completing ones) or, for a clip that never passed, the last scored one
Each is scored as the run's quick scorer (jump_score14) does: the EMA actor, one deterministic rollout from frame 0 to the
clip's end, three termination rules replayed on the record, E0_TERM=mm (no height and no upright end) for every policy but the
jump. DiffNeuSim's own record of the same rollout (reward and deviations per step, q and, except for the benchmark,
activation) is scored by the same accounting.

  python run/single_clip.py [--only name,...] [--out results.json] [--states DIR]
"""
import argparse
import json
import pathlib
import sys
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import held_out as S  # noqa: E402
import inputs  # noqa: E402
import r14_policy as P  # noqa: E402
from r14model import R14  # noqa: E402

SINGLE = inputs.TOML["single"]


def sources(n):
    """(checkpoint, clip, E0_TERM=mm, DiffNeuSim record) of a policy"""
    e = SINGLE[n]
    return inputs.path(e["checkpoint"]), inputs.path(e["clip"]), e["e0_term_mm"], inputs.path(e["record"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--states", default=None)
    a = ap.parse_args()
    names = a.only.split(",") if a.only else list(SINGLE)
    r = R14()
    rows = []
    for n in names:
        ck, clip, tmm, dn_path = sources(n)
        pol = P.R14Policy(ck)
        t0 = time.time()
        T, rec, tr = S.rollout(r, pol, clip, e0_term_mm=tmm, trace=True)
        dn_rec = np.load(dn_path)
        dn = dict(rew=[float(x) for x in dn_rec["rew"]], mm=[tuple(float(y) for y in x) for x in dn_rec["mm"]], done=[bool(x) for x in dn_rec["done"]], clip_end=[bool(x) for x in dn_rec["clip_end"]],
                  jerr=[0.0] * len(dn_rec["rew"]))      # DiffNeuSim's record, scored by the same accounting (= jump_score14's to float32)
        row = dict(policy=n, group=SINGLE[n]["group"], clip=pathlib.Path(clip).stem, epoch=pol.epoch,
                   checkpoint_kind=SINGLE[n]["checkpoint_kind"], checkpoint_sha256=SINGLE[n]["checkpoint"]["sha256"],
                   T=T, e0_term_mm=tmm, steps_run=len(rec["rew"]), dn_steps_run=len(dn["rew"]))
        for k, rule in S.RULES.items():
            s, sd = S.score(rec, T, rule), S.score(dn, T, rule)
            row[k] = dict(mj=dict(norm_return=round(s["norm_return"], 4), failed=s["failed"], fail_step=s["fail_step"]),
                          dn=dict(norm_return=round(sd["norm_return"], 4), failed=sd["failed"], fail_step=sd["fail_step"]))
        # the state against DiffNeuSim's own record of the same rollout
        qm, qd_ = tr["q"], dn_rec["q"].astype(np.float64)
        L = min(len(qm), len(qd_)) - 1          # DiffNeuSim's record ends on the env's auto-reset state
        H = P.HINGE
        dq = np.degrees(np.abs(qm[:L, H] - qd_[:L, H]))
        droot = np.linalg.norm(qm[:L, :3] - qd_[:L, :3], axis=1)
        da = np.abs(tr["a"][:L] - dn_rec["a"][:L]) if "a" in dn_rec.files else np.full(1, np.nan)   # the benchmark's records keep no activations
        dev_mj = np.array(rec["mm"]); dev_dn = np.asarray(dn_rec["mm"])
        row["vs_dn_state"] = dict(frames=L, root_cm_max=round(100 * float(droot.max()), 2), root_cm_end=round(100 * float(droot[-1]), 2),
                                  hinge_deg_mean=round(float(dq.mean()), 3), hinge_deg_max=round(float(dq.max()), 2),
                                  act_max=round(float(da.max()), 4), first_frame_hinge_over_1deg=int(np.argmax(dq.max(1) > 1)) if (dq.max(1) > 1).any() else None)
        row["root_dev_max_m"] = dict(mj=round(float(dev_mj[:, 1].max()), 3), dn=round(float(dev_dn[:, 1].max()), 3))
        row["site_dev_mean_cm"] = dict(mj=round(100 * float(dev_mj[:, 0].mean()), 2), dn=round(100 * float(dev_dn[:, 0].mean()), 2))
        row["wall_s"] = round(time.time() - t0, 1)
        print(json.dumps(row), flush=True)
        rows.append(row)
        if a.states:
            pathlib.Path(a.states).mkdir(parents=True, exist_ok=True)
            S.states_npz(pathlib.Path(a.states) / f"{n}_mujoco.npz", tr)
    if a.out:
        pathlib.Path(a.out).write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
