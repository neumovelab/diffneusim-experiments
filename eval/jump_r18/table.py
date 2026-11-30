"""The jump for height (R18): Supplementary Note 11's table and the abstract's heights (0.536 m elastic, 0.413 m rigid).

Per run (three per arm) the best Polyak checkpoint's centre-of-mass apex rise above standing, read from the scorer's apex curves
(INPUTS.toml [jump_r18]: one deterministic rollout per saved checkpoint, the apex over the first flight; actor epoch = save epoch -
2,230); then the mean and sample s.d. (n - 1) of the unrounded values and the maximum over the three runs. Ported from the paper's
table read (r18_table_v2.py) with its arithmetic unchanged.

The scoring environment ends an episode when the pelvis rises above a ceiling (1.4 m, the env's HIGH_Z; training ran with that
termination off). One scored rollout of all 51 reached it: run 2's elastic best (epoch 452 save), cut mid-rise at 0.511 m. Run 2 of
each arm was therefore scored twice, at the 1.4 m ceiling and with the ceiling lifted to 10 m (the paper's values); runs 1 and 3 have
one scoring each, valid for both because none of their rollouts reached 1.4 m (the truncation check of every scored rollout: its
apex frame against its done frame). --ceiling picks run 2's scoring and is recorded in the output.
  python eval/jump_r18/table.py OUT.json [--ceiling 1.4|10]      (default 1.4; the paper's table: --ceiling 10)
"""
import argparse
import json
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import inputs  # noqa: E402

RUNS = {   # arm -> per run: the curve files read together (run 2: per ceiling); s4b = run 2's later saves, scored apart
    "elastic": [{1.4: ["elastic_run1"], 10.0: ["elastic_run1"]},
                {1.4: ["elastic_run2_ceiling1p4", "elastic_run2_late"], 10.0: ["elastic_run2_ceiling10", "elastic_run2_late"]},
                {1.4: ["elastic_run3"], 10.0: ["elastic_run3"]}],
    "rigid": [{1.4: ["rigid_run1"], 10.0: ["rigid_run1"]},
              {1.4: ["rigid_run2_ceiling1p4"], 10.0: ["rigid_run2_ceiling10"]},
              {1.4: ["rigid_run3"], 10.0: ["rigid_run3"]}]}


def best(keys):
    pts = []
    for k in keys:
        c = json.loads(inputs.path("jump_r18", k).read_text())
        pts += [dict(p, src=k) for p in (c["points"] if isinstance(c, dict) else c) if p.get("apex") is not None]
    p = max(pts, key=lambda x: x["apex"])
    return dict(src=p["src"], ckpt=p["ckpt"], abs_epoch=int(p["epoch"]), actor_epoch=int(p["epoch"]) - 2230, apex_m=float(p["apex"]))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("out")
    ap.add_argument("--ceiling", type=float, default=1.4, choices=(1.4, 10.0), help="the scoring env's pelvis ceiling for run 2 (m)")
    a = ap.parse_args()
    res = {"ceiling_m": a.ceiling}
    for arm, runs in RUNS.items():
        b = [best(r[a.ceiling]) for r in runs]
        x = np.array([r["apex_m"] for r in b])
        res[arm] = dict(runs=b, mean=float(x.mean()), sd=float(x.std(ddof=1)), max=float(x.max()), rounded=[round(v, 3) for v in x])
    pathlib.Path(a.out).write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8", newline="\n")
    for arm in RUNS:
        o = res[arm]
        print(f"{arm} (ceiling {a.ceiling} m): " + " / ".join(f"{r['apex_m']:.6f} (actor epoch {r['actor_epoch']}, {r['src']})" for r in o["runs"])
              + f"; mean {o['mean']:.6f}, s.d. {o['sd']:.6f}; max {o['max']:.6f}")


if __name__ == "__main__":
    main()
