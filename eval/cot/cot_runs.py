"""Cost of transport of the recorded runs with the Bhargava 2004 and Umberger 2003 models (energy_models.py).

For each run folder and start: the window's per-substep series (<stem>_start{w}_read.npz), the full excitation history
(<stem>_start{w}_energy.npz, for Bhargava's stimulation time), the reward's muscle table (<stem>_muscles.csv/.json).
Prints per run the mean over starts (and the spread) of the muscles' metabolic power (W) and cost of transport
(J per kg body mass per m), for both models, with negative work subtracted and with the work rate floored at zero.
"""
import csv
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from energy_models import bhargava, stim_time, umberger  # noqa: E402

NSUB = 5


def load_table(rec):
    (csv_path,) = glob.glob(os.path.join(rec, "*_muscles.csv"))
    (json_path,) = glob.glob(os.path.join(rec, "*_muscles.json"))
    rows = {r["muscle"]: r for r in csv.DictReader(open(csv_path, encoding="utf8"))}
    meta = json.load(open(json_path, encoding="utf8"))
    return rows, meta["body_mass_kg"]


def one_start(read_path, energy_path, table):
    d = np.load(read_path)
    names = [str(n) for n in d["names"]]
    assert set(names) == set(table), set(names) ^ set(table)
    m = np.array([float(table[n]["mass_kg"]) for n in names])[None, :]
    f_ft = np.array([float(table[n]["fast_twitch_fraction"]) for n in names])[None, :]
    assert np.allclose([float(table[n]["F_max_N"]) for n in names], d["F_max"], rtol=1e-4)
    assert np.allclose([float(table[n]["l_opt_m"]) for n in names], d["l_opt"], rtol=1e-4)
    l_opt = d["l_opt"][None, :]
    u, a, l_ce, v_ce = (d[k].astype(np.float64) for k in ("u", "a", "l_ce", "v_ce"))
    F_ce, F_iso, f_L = (d[k].astype(np.float64) for k in ("F_ce_act", "F_iso", "f_L"))
    dt = float(d["dt_sub"])
    w0, w1 = (int(x) for x in d["window"])
    # Bhargava's stimulation time from the start of the rollout, not from the window
    u_full = np.repeat(np.load(energy_path)["u"].astype(np.float64), NSUB, axis=0)
    t_stim = stim_time(u_full, dt)[w0 * NSUB:w1 * NSUB]
    assert t_stim.shape == u.shape and np.array_equal(u_full[w0 * NSUB:w1 * NSUB], u), "window excitation mismatch"
    A, M, S, W = bhargava(u, a, l_ce, v_ce, F_ce, F_iso, m, f_ft, l_opt, dt, t_stim=t_stim)
    heat_kg, work_kg = umberger(u, a, l_ce, v_ce, F_ce, f_L, m, f_ft, l_opt)
    speed = float(d["com_dist_m"]) / float(d["com_dt_s"])
    out = {
        "speed": speed,
        "bhar": float((A + M + S + W).sum(1).mean()),
        "bhar_pos": float((A + M + S + np.maximum(W, 0)).sum(1).mean()),
        "umbe": float(((heat_kg + work_kg) * m).sum(1).mean()),
        "umbe_pos": float(((heat_kg + np.maximum(work_kg, 0)) * m).sum(1).mean()),
        "work_pos": float(np.maximum(W, 0).sum(1).mean()),
        "work_neg": float(np.minimum(W, 0).sum(1).mean()),
        "bhar_A": float(A.sum(1).mean()), "bhar_M": float(M.sum(1).mean()), "bhar_S": float(S.sum(1).mean()),
    }
    return out


def run(rec, label):
    table, body = load_table(rec)
    reads = sorted(glob.glob(os.path.join(rec, "*_start*_read.npz")))
    res = []
    for rp in reads:
        ep = rp.replace("_read.npz", "_energy.npz")
        assert os.path.exists(ep), ep
        res.append(one_start(rp, ep, table))
    keys = res[0].keys()
    mean = {k: np.mean([r[k] for r in res]) for k in keys}
    sd = {k: np.std([r[k] for r in res], ddof=1) if len(res) > 1 else 0.0 for k in keys}
    cot = {k: np.mean([r[k] / (body * r["speed"]) for r in res]) for k in ("bhar", "bhar_pos", "umbe", "umbe_pos")}
    cot_sd = {k: np.std([r[k] / (body * r["speed"]) for r in res], ddof=1) for k in cot}
    print(f"\n== {label}: {len(res)} starts, body {body:.2f} kg, speed {mean['speed']:.3f} m/s")
    print(f"   power (W): Bhargava {mean['bhar']:.0f} (+-{sd['bhar']:.0f}), floored work {mean['bhar_pos']:.0f};"
          f" Umberger {mean['umbe']:.0f} (+-{sd['umbe']:.0f}), floored work {mean['umbe_pos']:.0f}")
    print(f"   Bhargava parts (W): activation {mean['bhar_A']:.0f}, maintenance {mean['bhar_M']:.0f},"
          f" shortening/lengthening {mean['bhar_S']:.0f}, work +{mean['work_pos']:.0f} / {mean['work_neg']:.0f}")
    print(f"   cost of transport (J/kg/m): Bhargava {cot['bhar']:.2f} +-{cot_sd['bhar']:.2f} (floored {cot['bhar_pos']:.2f});"
          f" Umberger {cot['umbe']:.2f} +-{cot_sd['umbe']:.2f} (floored {cot['umbe_pos']:.2f})")
    return {"label": label, "n": len(res), "speed": mean["speed"], **{f"cot_{k}": v for k, v in cot.items()},
            **{f"cot_{k}_sd": v for k, v in cot_sd.items()}, **{f"P_{k}": v for k, v in mean.items() if k != "speed"}}


if __name__ == "__main__":
    if {"-h", "--help"} & set(sys.argv[1:]):   # usage: the docstring
        sys.exit(print(__doc__) or 0)
    base = sys.argv[1]
    runs = [("v2_r4_v0p75_ema/energy/rec", "walk 0.75 m/s command"), ("v2_x016_1_ema/energy/rec", "walk x016.1, 1.3 m/s command"),
            ("v2_rig_ema_mean/rec", "sprint, rigid tendons"), ("v2_a01_ema_mean/rec", "sprint, elastic tendons")]
    out = [run(os.path.join(base, r), lab) for r, lab in runs]
    if len(sys.argv) > 2:
        with open(sys.argv[2], "w", newline="", encoding="utf8") as f:
            w = csv.DictWriter(f, fieldnames=list(out[0]))
            w.writeheader()
            w.writerows(out)
