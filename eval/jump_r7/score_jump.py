"""The tracked jump (R7): pelvis rise and flight time of the elastic- and rigid-tendon policies and of the reference, on the CPU.

From each record's q (the policy) and q_ref (the reference clip), as the jump scorer computes them (jump_score14.jump): the bodies'
world poses from the package's forward kinematics on the run's own body (diffneusim.viz.rl_env_render.build_from_dnmodel), then
../common/jump_metrics.metrics on the pelvis height and the four foot bodies' heights (clearance 0.03 m, dt from the record).
  python eval/jump_r7/score_jump.py OUT.json
"""
import json
import pathlib
import sys

import numpy as np
from diffneusim.model import body_path
from diffneusim.viz.rl_env_render import build_from_dnmodel

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parent / "common")]
import inputs  # noqa: E402
import jump_metrics as JM  # noqa: E402


def jump(q, dt, body):
    """jump_score14.jump, on the package's forward kinematics of the given body"""
    pose, bodies, _, _, _ = build_from_dnmodel(body_path(body), "fullbody_rl", np.asarray(q, dtype=np.float64))
    feet = [JM.foot_index(bodies, m) for m in JM.FEET]
    return JM.metrics(pose[:, 1, 2], np.stack([pose[:, i, 2] for i in feet], 1), dt, 0.03)


out = {}
for name in ("r7_elastic", "r7_rigid"):
    e = inputs.TOML["jump"][name]
    z = np.load(inputs.path(e))
    dt = float(z["dt"])
    assert abs(dt - 0.01) < 1e-9, dt
    out[name] = {"policy": jump(z["q"], dt, e["body"]), "reference": jump(z["q_ref"], dt, e["body"])}
    print(name, json.dumps(out[name]))
pathlib.Path(sys.argv[1]).write_text(json.dumps(out, indent=1) + "\n")
