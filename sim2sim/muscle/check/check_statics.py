"""Static checks of the R14 MJCF (build/r14_mjcf.xml) against the run's muscle case (1,820 stored states): tendon lengths
(path + knee-driven via points), and the muscle force at each state's (l_mtu, l_ce_prev, u, a_prev) through the full model,
against DiffNeuSim's float64 law.

  python check/check_statics.py
"""
import json
import pathlib
import sys

import mujoco
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "run"), str(HERE.parent)]
import inputs  # noqa: E402
from r14model import R14  # noqa: E402

inputs.path("body", "case_bin")
CASE = inputs.path("body", "case_json").parent


def load_case(d=CASE):
    meta = json.load(open(d / "case.json"))
    raw = (d / "case.bin").read_bytes()
    C = {}
    for a in meta["arrays"]:
        dt = np.dtype(a["dtype"]).newbyteorder("<")
        C[a["name"]] = np.frombuffer(raw, dtype=dt, count=int(np.prod(a["shape"])), offset=a["offset"]).reshape(a["shape"]).copy()
    return C


C = load_case()
r = R14()
print('model', r.m.nu, 'muscles, <millard2012 tausmooth actearly>, mujoco', mujoco.__version__)
m, d = r.m, r.d
S = C["q"].shape[0]
print("case states", S, "q", C["q"].shape, "ref40_l", C["ref40_l"].shape)
dl = np.zeros((S, r.nm))
dF = np.zeros((S, r.nm))
for s in range(S):
    r.set_q40(C["q"][s])
    mujoco.mj_kinematics(m, d)
    mujoco.mj_comPos(m, d)
    mujoco.mj_tendon(m, d)
    dl[s] = d.ten_length - C["ref40_l"][s]
    # force: fibre state = l_ce_prev, activation a_prev, excitation u, as a substep would
    d.act[r.fadr] = C["lce_prev"][s] / r.lopt - 1.0
    d.act[r.aadr] = C["a_prev"][s]
    d.ctrl[:] = C["u"][s]
    mujoco.mj_forward(m, d)
    dF[s] = (-d.actuator_force - C["refc_F"][s]) / C["fmax"]
comp = C["rigid"] == 0
print(f"tendon length vs case: max |d| {np.abs(dl).max():.3e} m (moving-site muscles included)")
moving = [i for i, mu in enumerate(r.meta["muscles"]) if any(c for c in r.meta["carriers"] if any(s.startswith(mu["name"] + "-") for s in c["sites"]))]
print(f"  of which knee-driven muscles ({len(moving)}): max |d| {np.abs(dl[:, moving]).max():.3e} m")
print(f"muscle force vs case refc_F (f64 law), compliant: max {np.abs(dF[:, comp]).max():.3e} F_max, p99 {np.quantile(np.abs(dF[:, comp]), 0.99):.3e}")
print(f"rigid muscles: max {np.abs(dF[:, ~comp]).max():.3e} F_max (case velocity is a backward difference of the rigid fibre; not comparable at a single state)")
