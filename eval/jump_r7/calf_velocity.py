"""The tracked jump (R7): the calf fibres' length and peak shortening velocity in push-off, elastic and rigid tendons (Supplementary Note 11).

From each body's substep record (INPUTS.toml [jump] r7_*_energy: per 2 ms substep l_ce at its input and output; per control step the
state q_env), on the CPU:
  calf length    the F_max-weighted mean of l_ce / l_opt over the six triceps surae muscles (gaslat, gasmed, soleus, both legs), one
                 trajectory per body; F_max and l_opt from the body's muscle case in the package;
  window         from the lowest pelvis before take-off to the last state before flight (the first flight of jump_metrics on the record's
                 own states: every foot body more than 3 cm above standing), states at the 10 ms control rate;
  velocity       that trajectory's shortening rate per substep, -(L_out - L_in) / dt_sub, over v_max (10 l_opt/s, the same for all six in
                 both cases; asserted); the peak over the window's substeps. The control-rate value (np.gradient of L at 10 ms) is
                 reported beside it.
The measure and the window reproduce the earlier jump's push-off read exactly (its lengths 1.19 -> 0.66 rigid, 0.99 -> 0.58 elastic on its
records); that read's velocity normalisation was not found, so the velocity is defined here as above.
  python eval/jump_r7/calf_velocity.py OUT.json
"""
import json
import pathlib
import sys
if sys.version_info >= (3, 11):
    import tomllib
else:                                   # Python 3.10: the same parser, as a package (a dependency there)
    import tomli as tomllib

import numpy as np
from diffneusim import _paths
from diffneusim.model import body_path
from diffneusim_experiments.rl import millard_curves_torch as M
from diffneusim.viz.rl_env_render import build_from_dnmodel

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parent / "common")]
import inputs  # noqa: E402
import jump_metrics as JM  # noqa: E402

BODIES = tomllib.loads((_paths.ROOT / "models" / "BODIES.toml").read_text())
out = {}
for name in ("r7_elastic_energy", "r7_rigid_energy"):
    e = inputs.TOML["jump"][name]
    body = e["body"]
    E = np.load(inputs.path(e))
    names = [m["name"] for m in json.load(open(body_path(body)))["muscles"]]
    C = M._kg().load_case(str(_paths.ROOT / "models" / BODIES[body]["case"]))
    ii = [names.index(f"{m}_{s}") for s in "rl" for m in ("gaslat", "gasmed", "soleus")]
    w = C["fmax"][ii] / C["fmax"][ii].sum()
    lo, vm = C["lopt"][ii], C["vmax"][ii]
    assert np.all(vm == vm[0]), vm
    lce_in, lce = E["lce_in"], E["lce"]                                   # (T, NSUB, NM): substep input and output
    T, NSUB, _ = lce.shape
    dsub, dt = float(E["sub_dt"]), float(E["dt"])
    q = np.asarray(E["q_env"], np.float64)                                  # (T + 1, nq): state k = before control step k
    pose, bodies, _, _, _ = build_from_dnmodel(body_path(body), "fullbody_rl", q)
    feet = [JM.foot_index(bodies, m) for m in JM.FEET]
    jm = JM.metrics(pose[:, 1, 2], np.stack([pose[:, i, 2] for i in feet], 1), dt, 0.03)
    k_fl = int(round(jm["flights"][0][0] / dt))                            # the first airborne state
    k_end = k_fl - 1                                                       # the last state before flight
    k_low = int(np.argmin(pose[:k_fl, 1, 2]))                              # the lowest pelvis before take-off
    L_state = np.r_[(lce_in[0, 0, ii] / lo) @ w, (lce[:, -1, ii] / lo) @ w]   # L at every state (state k + 1 = after step k)
    v_sub = (-(lce - lce_in)[:, :, ii] / (dsub * lo)) @ w / vm[0]          # (T, NSUB) shortening rate of L over v_max
    v_ctrl = -np.gradient(L_state, dt) / vm[0]
    out[name] = dict(body=body, lowest_pelvis_s=round(k_low * dt, 2), last_state_before_flight_s=round(k_end * dt, 2),
                     L_start=round(float(L_state[k_low]), 4), L_end=round(float(L_state[k_end]), 4),
                     peak_shortening_over_vmax_substep=round(float(v_sub[k_low:k_end].max()), 4),
                     peak_shortening_over_vmax_control_rate=round(float(v_ctrl[k_low:k_end + 1].max()), 4))
    print(name, json.dumps(out[name]), flush=True)
pathlib.Path(sys.argv[1]).write_text(json.dumps(out, indent=1) + "\n")
