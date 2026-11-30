"""MuscleMimic's Table 2 protocol on our generalists, re-pooled on the CPU from the scorer's per-clip errors.

The scorer (mmproto14.py: the 108 held-out KIT clips, each from its first frame, actions sampled from the policy, evaluation seeds 0 to
2) writes per checkpoint a JSON (per-clip rows and the summaries the paper quotes) and per evaluation seed an npz with every clip's
per-step errors (jp_rotvec, jp_w_only, jp_exclude, rpos), its deviation triple mm (site, root, angle) and the valid-step count per
rule. Rolling the policy out again needs a GPU; this script checks everything after the rollout:
  1. per clip and rule, the first step at which the rule fires, recomputed from mm (float32, as the scorer's accounting), equals the
     JSON's fail_step, and the npz's valid-step count equals the JSON's (the failing step included);
  2. the scorer's own summarize() (verbatim), fed the JSON's per-clip rows and the npz's errors, gives every seed's summary exactly;
  3. the across-seeds block (mean and s.d. over evaluation seeds) is recomputed exactly.
Then it prints the values the paper quotes (rule table2: success, site error, joint error).

Ported from the paper's scorer (mmproto14.py, sha256 904521d0...) to package imports; summarize() and the across-seeds arithmetic are
unchanged.
  python eval/table2/repool.py [NAME ...]      (NAME: a [table2.*] entry of INPUTS.toml; default all)
"""
import json
import math
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parent / "common")]
import inputs  # noqa: E402
import mm_metrics as MM  # noqa: E402

RULES = {"table2": (0.5, 0.5, math.inf), "ours": (1.0, 1.0, 1.0)}


def summarize(rows, steps_npz):
    """mmproto14.summarize verbatim"""
    out = {}
    for k in RULES:
        R = list(rows.values())
        fails = [x for x in R if x[f"{k}_failed"]]
        s = dict(n_clips=len(R), success=float(np.mean([x[f"{k}_success"] for x in R])), n_failed=len(fails),
                 n_phys_end=int(sum(x[f"{k}_phys_end"] for x in R)),
                 fail_on={c: int(sum(c in x.get(f"{k}_fail_on", []) for x in fails)) for c in ("site", "root", "ang")},
                 frame_coverage=float(sum(x[f"{k}_mm_valid_steps"] + 1 for x in R) / sum(x["frames"] for x in R)),
                 norm_return=float(np.mean([x[f"{k}_norm_return"] for x in R])), mm_valid_steps=int(sum(x[f"{k}_mm_valid_steps"] for x in R)))
        for name in [f"jp_{b}" for b in MM.BALL_MODES] + ["rpos"]:
            per = [steps_npz[c][name][:steps_npz[c]["nv"][k]] for c in rows]
            s[f"err_{name}_mean"] = MM.pool_mean(per)
            s[f"err_{name}_rms"] = MM.pool_rms(per)
        s["err_joint_pos_deg"] = math.degrees(s["err_jp_rotvec_mean"])
        s["err_rpos_cm"] = 100.0 * s["err_rpos_mean"]
        out[k] = s
    return out


def first_fail(mm, rule):
    """the first step whose deviation exceeds the rule (the scorer's float32 comparison), or None"""
    ts, tr, ta = (np.float32(x) for x in rule)
    m = mm.astype(np.float32)
    bad = (m[:, 0] > ts) | (m[:, 1] > tr) | (m[:, 2] > ta)
    return int(np.argmax(bad)) if bad.any() else None


def repool(name, E):
    res = json.loads(inputs.path(E["json"]).read_text())
    assert res["mode"] == "sto" and res["seeds"] == [0, 1, 2], name
    assert {k: tuple(math.inf if x is None else x for x in v) for k, v in res["rules"].items()} == RULES, name
    runs = []
    for run in res["runs"]:
        seed = run["seed"]
        rows = res["per_clip_by_seed"][str(seed)]
        z = np.load(inputs.path(E[f"errors_s{seed}"]))
        assert sorted(str(c) for c in z["clips"]) == sorted(rows), f"{name} s{seed}: clip set"
        steps_npz = {}
        for c, row in rows.items():
            d = {k: z[f"{c}__{k}"] for k in [f"jp_{b}" for b in MM.BALL_MODES] + ["rpos", "mm"]}
            d["nv"] = {k: int(z[f"{c}__nv_{k}"]) for k in RULES}
            for k, rule in RULES.items():
                assert d["nv"][k] == row[f"{k}_mm_valid_steps"], f"{name} s{seed} {c} {k}: valid steps"
                if not row[f"{k}_phys_end"]:
                    assert first_fail(d["mm"], rule) == row[f"{k}_fail_step"], f"{name} s{seed} {c} {k}: fail step"
            steps_npz[c] = d
        summ = summarize(rows, steps_npz)
        assert summ == run["summary"], f"{name} s{seed}: summary differs: " + str(
            {k: {f: (summ[k][f], run["summary"][k][f]) for f in summ[k] if summ[k][f] != run["summary"][k][f]} for k in RULES})
        runs.append(dict(seed=seed, summary=summ))
    across = {}
    for k in RULES:
        for f in ("success", "frame_coverage", "norm_return", "err_joint_pos_deg", "err_rpos_cm", "err_jp_w_only_mean", "err_jp_exclude_mean"):
            v = np.array([r["summary"][k][f] for r in runs], dtype=np.float64)
            across[f"{k}_{f}"] = dict(per_seed=v.tolist(), mean=float(v.mean()), sd_ddof1=float(v.std(ddof=1)) if len(v) > 1 else None)
    assert across == res["across_seeds"], f"{name}: across_seeds differs"
    a = res["across_seeds"]
    print(f"{name}: 3 seeds x {len(rows)} clips re-pooled, every summary and across_seeds equal; table2 success "
          f"{100 * a['table2_success']['mean']:.2f} % (per seed {[round(100 * x, 2) for x in a['table2_success']['per_seed']]}), "
          f"site {a['table2_err_rpos_cm']['mean']:.4f} cm, joint {a['table2_err_joint_pos_deg']['mean']:.3f} deg")
    return a


if __name__ == "__main__":
    if {"-h", "--help"} & set(sys.argv[1:]):   # usage: the docstring
        sys.exit(print(__doc__) or 0)
    T = inputs.TOML["table2"]
    names = sys.argv[1:] or [k for k, v in T.items() if isinstance(v, dict)]
    out = {n: repool(n, T[n]) for n in names}
    gen = [out[n] for n in ("generalist_s2", "generalist_s3", "generalist_s4") if n in out]
    if len(gen) == 3:
        succ = np.array([g["table2_success"]["mean"] for g in gen])
        site = np.array([g["table2_err_rpos_cm"]["mean"] for g in gen])
        print(f"generalist, training seeds 2 to 4 (each the mean of 3 evaluation seeds): success {100 * succ.mean():.2f} +- "
              f"{100 * succ.std(ddof=1):.2f} %, site error {site.mean():.4f} +- {site.std(ddof=1):.4f} cm")
