"""The numbers RESULT.md quotes, recomputed from the run records in results/ (run/held_out.py and run/single_clip.py --out).

  python check/agreement.py [results/heldout_r14.json] [results/single_clip.json]
"""
import json
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
R = HERE.parent / "results"
if {"-h", "--help"} & set(sys.argv[1:]):   # usage: the docstring
    sys.exit(print(__doc__) or 0)
ho = json.loads(pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else R / "heldout_r14.json").read_text())
sc = json.loads(pathlib.Path(sys.argv[2] if len(sys.argv) > 2 else R / "single_clip.json").read_text())

c = ho["clips"]
mj = np.array([x["norm_return"] for x in c])
dn = np.array([x["diffneusim"]["norm_return"] for x in c])
d = mj - dn
fm = sorted(x["clip"] for x in c if x["failed"])
fd = sorted(x["clip"] for x in c if x["diffneusim"]["failed"])
print("held-out (R14 ep1320 EMA, %d clips, %s)" % (len(c), ho["summary"]["mujoco"]))
print(f"  mean normalised return: MuJoCo {mj.mean():.5f}, DiffNeuSim {dn.mean():.5f}")
print(f"  failed: MuJoCo {len(fm)} {fm}, DiffNeuSim {len(fd)} {fd}, same clips: {fm == fd}")
print(f"  per-clip difference: mean {d.mean():+.5f}, sd {d.std():.5f}, min {d.min():+.5f}, max {d.max():+.5f}; "
      f"within 0.001 on {int((np.abs(d) <= 0.001).sum())} clips")
print(f"  mean site deviation: MuJoCo {np.mean([x['site_dev_cm'] for x in c]):.2f} cm")

print("single-clip policies (%d, %d distinct checkpoints)" % (len(sc), len({x["checkpoint_sha256"] for x in sc})))
for rule in ("code", "own", "table2"):
    agree = [x for x in sc if x[rule]["mj"]["failed"] == x[rule]["dn"]["failed"]]
    same_step = [x for x in sc if x[rule]["mj"]["fail_step"] == x[rule]["dn"]["fail_step"]]
    print(f"  rule {rule}: pass/fail agrees on {len(agree)}/{len(sc)}, same fail step on {len(same_step)}/{len(sc)}; "
          f"disagree: {[x['policy'] for x in sc if x not in agree]}")
for g in ("specialist", "fig2a", "benchmark"):
    xs = [x for x in sc if x["group"] == g]
    dr = np.array([x["code"]["mj"]["norm_return"] - x["code"]["dn"]["norm_return"] for x in xs])
    print(f"  {g} ({len(xs)}): code-rule return difference max |d| {np.abs(dr).max():.4f}; "
          f"hinge deg mean vs DiffNeuSim's record {min(x['vs_dn_state']['hinge_deg_mean'] for x in xs):.3f} to "
          f"{max(x['vs_dn_state']['hinge_deg_mean'] for x in xs):.3f}")
