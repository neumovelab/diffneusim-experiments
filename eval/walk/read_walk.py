"""Walking speed, cadence, stride length and toe-off from a walking policy's evaluation records (8 starts, 10 s each), on the CPU.

Two reads of the same records, both the paper's:
  read_w (the cell's own read, result.json): per record the mean forward COM speed over the second half (v_fwd_second_half), the gait
    events, the strike-count cadence and every whole stride of the second half (both feet, strike to strike of the same foot); pooled
    over the records, the cadence from the mean whole-stride time (cadence_strides_spm). The cell's summary takes the median over the
    records of v_fwd_second_half and stride_m (the median stride length of each record).
  r9 (the tendon-gait export, Fig. 4 and the predictive table): right heel strike to the next right heel strike, strides starting at or
    after frame 200 (2 s), pooled over the records: mean speed (each record's COM travel between its first and last steady strike over
    their time), mean stride time and length, cadence 120 / stride time, toe-off (the first unloaded frame of the stride) in % of it.
Gait events: fb_contact.loaded (20 N, cleaned runs, a stance peaks above 0.25 BW) on each foot's vertical ground reaction from the body's
own contact law at every recorded state (common/d16_grf.py: one CPU-engine substep from the recorded q, v, l_ce, a). COM and travel
direction from the package's forward kinematics (the second half's COM displacement).

Ported from the paper's readers (read_w.py's record_metrics and its stride pooling; r9_export_c.py's stride, speed and toe-off part) to
package imports; the arithmetic is unchanged. The CPU engine for the body's build comes from the package's cached builder
(diffneusim.engine.cpu_lib, with the Millard flag and without -ftrivial-auto-var-init, as the paper's reads were built), so it runs on
Linux (WSL on Windows) with a C++ compiler.
  python eval/walk/read_walk.py WALK OUT.json      (WALK: an [walk.*] entry of INPUTS.toml)
"""
import json
import pathlib
import sys
if sys.version_info >= (3, 11):
    import tomllib
else:                                   # Python 3.10: the same parser, as a package (a dependency there)
    import tomli as tomllib

import numpy as np
import torch
from diffneusim import _paths
from diffneusim.model import body_path
from diffneusim.model import monitor as MON
from diffneusim.viz.dnrec_io import load_dnrec

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parent / "common")]
import inputs  # noqa: E402
import fb_contact  # noqa: E402
from d16_grf import D16Grf  # noqa: E402

H0 = 200   # r9: strides that start at or after frame 200 (2 s)


def com_and_dir(q, mon):
    """read_w.com_and_dir: the COM through the body's FK at float64 and the travel direction from the second half's COM displacement"""
    _, _, com = mon.body_poses_subset(torch.tensor(q.T.copy(), dtype=torch.float64), (), True)
    com = com.numpy().T
    h0 = len(q) // 2
    u = com[-1, :2] - com[h0, :2]
    u = u / max(np.linalg.norm(u), 1e-9)
    return com, u


def law_forces(q, qd, A, MF, u, env14):
    """read_w.law_forces: each foot's vertical and fore-aft ground reaction per frame"""
    T = len(q)
    qt, vt = env14.old_to_law(torch.tensor(q.T.copy()), torch.tensor(qd.T.copy()))
    ql, vl = qt.t().numpy(), vt.t().numpy()
    Fz, Ff = {"r": np.zeros(T), "l": np.zeros(T)}, {"r": np.zeros(T), "l": np.zeros(T)}
    w = np.zeros((1, MF.E.nv))
    for t in range(T):
        F, w = MF.forces(ql[t:t + 1], vl[t:t + 1], w, A[t:t + 1, :, 3], A[t:t + 1, :, 0])
        for s in "rl":
            Fz[s][t], Ff[s][t] = F[0][s][2], F[0][s][:2] @ u
    return Fz, Ff


def record_metrics(name, q, dt, Fz, Ff, com, u, bw):
    """read_w.record_metrics without the kinematic curves"""
    T = len(q)
    h0 = T // 2
    vfwd = np.gradient(com[:, :2] @ u, dt)
    res = dict(record=name, frames=T, survived=bool(T >= 1000), v_fwd_second_half=float(vfwd[h0:].mean()))
    on = {s: fb_contact.loaded(Fz[s], dt, bw) for s in "rl"}
    hs = {s: np.flatnonzero(on[s][1:] & ~on[s][:-1]) + 1 for s in "rl"}
    strides = []
    if T >= 1000:
        for s in "rl":
            h = hs[s][hs[s] >= h0]
            for a0, b0 in zip(h[:-1], h[1:]):
                strides.append(dict(side=s, frames=int(b0 - a0), length=float((com[b0, :2] - com[a0, :2]) @ u),
                                    flight=float((~on["r"] & ~on["l"])[a0:b0].mean())))
    both = on["r"] & on["l"]
    brake = []
    for v_, a0, b0 in fb_contact._runs(both):
        if v_ and b0 - a0 >= 2:
            for s in "rl":
                brake.append(float(max(0.0, -Ff[s][a0:b0].min()) / bw))
    res.update(strikes_second_half={s: int((hs[s] >= h0).sum()) for s in "rl"}, n_strides=len(strides),
               cadence_spm=float(60.0 * sum(int((hs[s] >= h0).sum()) for s in "rl") / ((T - h0) * dt)) if T >= 1000 else None,
               stride_m=float(np.median([x["length"] for x in strides])) if strides else None,
               brake_ds_bw_median=float(np.median(brake)) if brake else None, brake_ds_bw_p90=float(np.percentile(brake, 90)) if brake else None,
               duty={s: float(on[s][h0:].mean()) for s in "rl"}, flight=float((~on["r"] & ~on["l"])[h0:].mean()),
               flight_per_right_stride=[x["flight"] for x in strides if x["side"] == "r"])
    if strides:
        t_s = np.array([x["frames"] for x in strides], np.float64) * dt
        L = np.array([x["length"] for x in strides], np.float64)
        res.update(n_whole_strides=len(strides), stride_time_mean_s=float(t_s.mean()), cadence_strides_spm=float(120.0 / t_s.mean()),
                   speed_strides=float(L.sum() / t_s.sum()), stride_length_mean_m=float(L.mean()))
    else:
        res.update(n_whole_strides=0, stride_time_mean_s=None, cadence_strides_spm=None, speed_strides=None, stride_length_mean_m=None)
    return res


def r9_strides(Fz_r, com, u, dt, bw):
    """r9_export_c's right-stride part: (stride times, stride lengths, toe-off %, the record's speed or None)"""
    on = fb_contact.loaded(Fz_r, dt, bw)
    hs = np.flatnonzero(on[1:] & ~on[:-1]) + 1
    hs = hs[hs >= H0]
    st_s, st_m, toe = [], [], []
    for a0, b0 in zip(hs[:-1], hs[1:]):
        off = np.flatnonzero(~on[a0:b0])
        toe.append(100.0 * (off[0] if len(off) else b0 - a0) / (b0 - a0))
        st_s.append((b0 - a0) * dt)
        st_m.append(float((com[b0, :2] - com[a0, :2]) @ u))
    spd = float((com[hs[-1], :2] - com[hs[0], :2]) @ u / ((hs[-1] - hs[0]) * dt)) if len(hs) >= 2 else None
    return st_s, st_m, toe, spd


def main():
    name, out = sys.argv[1], pathlib.Path(sys.argv[2])
    W = inputs.TOML["walk"][name]
    body = W["body"]
    BODIES = tomllib.loads((_paths.ROOT / "models" / "BODIES.toml").read_text())
    tag = BODIES[body]["tag"]
    from diffneusim import options
    options.set(D16_BODY=tag)            # the engine's body build, read at the first engine import (env14 below)
    from diffneusim_experiments.env import env14
    from diffneusim.engine import cpu_lib
    lib = cpu_lib.build(tag, ["-DD16_X14_MILLARD"], no_varinit=True)
    law = _paths.ROOT / "models" / "derived" / W["law"]
    MF = D16Grf(law, lib, str(_paths.ROOT / "models" / BODIES[body]["case"]))
    jm_path = body_path(body)
    mon = MON.DnModelMonitor(str(jm_path), device="cpu")
    jm = MON._load_jsonc(jm_path)
    bw = fb_contact.body_weight(jm)
    recs, r9 = [], dict(st_s=[], st_m=[], toe=[], spd=[], per_record=[])
    for k in sorted(x for x in W if x.startswith("start")):
        c = load_dnrec(str(inputs.path(W[k])))
        ch, dt = c["channels"], float(c["dt"])
        q = np.asarray(ch["qpos"], np.float64)
        qd = np.asarray(ch["qvel"], np.float64)
        A = np.asarray(ch["activation"], np.float64)                         # [A, rad_vol, l_mtu, l_ce] per muscle
        com, u = com_and_dir(q, mon)
        Fz, Ff = law_forces(q, qd, A, MF, u, env14)
        r = record_metrics(pathlib.Path(W[k]["path"]).name, q, dt, Fz, Ff, com, u, bw)
        recs.append(r)
        st_s, st_m, toe, spd = r9_strides(Fz["r"], com, u, dt, bw)
        r9["st_s"] += st_s; r9["st_m"] += st_m; r9["toe"] += toe
        if spd is not None:
            r9["spd"].append(spd)
        r9["per_record"].append(len(toe))
        print(f"[read] {r['record']}: v_fwd {r['v_fwd_second_half']:.4f}, strides {r['n_whole_strides']}, right strides (r9) {len(toe)}", flush=True)
    ok = [r for r in recs if r.get("n_whole_strides")]
    tot_t = sum(r["stride_time_mean_s"] * r["n_whole_strides"] for r in ok)
    tot_n = sum(r["n_whole_strides"] for r in ok)
    tot_L = sum(r["speed_strides"] * r["stride_time_mean_s"] * r["n_whole_strides"] for r in ok)
    strides = dict(n_whole_strides=tot_n, n_records=len(ok), stride_time_mean_s=tot_t / tot_n, cadence_strides_spm=120.0 * tot_n / tot_t,
                   speed_strides=tot_L / tot_t, cadence_strike_count_spm_median=float(np.median([r["cadence_spm"] for r in ok if r["cadence_spm"]])))
    med = lambda k: float(np.median([r[k] for r in recs if isinstance(r[k], (int, float))]))  # noqa: E731  (xresult23's median: numbers only)
    surv = [round((r["frames"] - 1) * dt, 3) for r in recs]                 # xresult23's survival_s (9.99 = the whole 10 s)
    done = [r["v_fwd_second_half"] for r, s in zip(recs, surv) if s == 9.99]
    cell = dict(v_fwd_second_half=med("v_fwd_second_half"), cadence_spm=med("cadence_spm"), cadence_strides_spm=strides["cadence_strides_spm"],
                stride_m=med("stride_m"), v_per_start=[r["v_fwd_second_half"] for r in recs], survival_s=surv,
                n_completed=len(done), v_median_completed=float(np.median(done)) if done else None)   # the sprint's quoted speed
    n = len(r9["toe"])
    r9m = dict(n_right_strides=n, right_strides_per_record=r9["per_record"], speed_mps_mean=round(float(np.mean(r9["spd"])), 4),
               stride_time_s_mean=round(float(np.mean(r9["st_s"])), 4), stride_length_m_mean=round(float(np.mean(r9["st_m"])), 4),
               cadence_steps_per_min=round(float(120.0 / np.mean(r9["st_s"])), 2), toe_off_pct_mean=round(float(np.mean(r9["toe"])), 2),
               toe_off_pct_sd=round(float(np.std(r9["toe"], ddof=1)), 2), toe_off_pct_values=[round(x, 2) for x in r9["toe"]])
    out.write_text(json.dumps(dict(walk=name, body=body, records=recs, strides=strides, cell=cell, r9=r9m), indent=1) + "\n")
    print(json.dumps(dict(cell={k: v for k, v in cell.items() if k != "v_per_start"}, r9={k: v for k, v in r9m.items() if k != "toe_off_pct_values"})))


if __name__ == "__main__":
    if {"-h", "--help"} & set(sys.argv[1:]):   # usage: the docstring
        sys.exit(print(__doc__) or 0)
    main()
