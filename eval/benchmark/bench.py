"""The step-time benchmark behind Fig. 1c, on the released engine: DiffNeuSim's time per 10 ms control step (five 2 ms physics steps)
of the 356-muscle body, forward and with gradients, for each muscle law.

The muscle arm of the development tree's driver (tools/bench_final/arms.py x14_ours, as Fig. 1c's run used it),
on diffneusim.engine: the same calls, the same start states and the same timing protocol (bench_core.py, the development core):
  fwd_untaped  one untaped control step, as a CUDA graph replay
  fwd_taped    one taped control step (the forward a gradient window records), as a CUDA graph replay
  step_grad_a  one Step14 control step and the backward of a fixed random linear functional of (q, v, l_ce, a) (seed 0), eager,
               as training calls it (form (a), horizon 1)
Every call starts from the same corpus states, so every call does the same work. The bodies: M356C-SRC (Millard et al.) and
G356-SRC (Geyer and Herr), both on the ramped floor build a944653edd64_mmfloor_rampsb3l_n6t12, so the two differ in the muscle law
only. The start states: the first n states of the held-out corpus (INPUTS.toml [benchmark]), fibres equilibrated on each case.

  python eval/benchmark/bench.py run --law millard --n 4096 --process 1 --out R.json
  python eval/benchmark/bench.py collect --runs DIR --out table.csv      (the median over the processes of each process's median)
"""
import argparse
import csv
import json
import pathlib
import statistics
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]

BODY = {"millard": ("M356C-SRC", None), "geyer": ("G356-SRC", "rampsb3l_n6t12")}


def x14_arms(law, Z, n):
    import torch

    import diffneusim as dn
    from bench_core import first_n, graph_of
    body, floor = BODY[law]
    m = dn.Model.load(body, floor=floor)   # sets the body build before the first engine import
    assert m.build == "a944653edd64_mmfloor_rampsb3l_n6t12" and m.law == law, (m.build, m.law)
    from diffneusim.engine import d16_body as B, engine14 as E, step14 as S14
    assert tuple(B.QUATS) == (3, 24, 32), B.QUATS
    X, src = first_n(Z, ("q", "qd_law", "warm", "lce", "a", "u"), n)
    q = X["q"].astype(np.float64)
    for i in (3, 24, 32):   # the corpus's f32 quaternions normalized, as the development arm did
        q[:, i:i + 4] /= np.linalg.norm(q[:, i:i + 4], axis=1, keepdims=True)
    T32 = lambda x: torch.tensor(np.ascontiguousarray(x), dtype=torch.float32, device="cuda")  # noqa: E731
    X = dict(q=T32(q), v=T32(X["qd_law"]), w=T32(X["warm"]), lce=T32(X["lce"]), a=T32(X["a"]), u=T32(X["u"]))
    e = E.Engine14(n, torch.float32, case_dir=str(m.case_dir))
    args = [X[k] for k in ("q", "v", "w", "lce", "a", "u")]
    o = e.control_step(*args)
    torch.cuda.synchronize()
    s = o["stats"].cpu().numpy().reshape(-1, E.NSUB, 6).astype(np.float64)
    work = dict(ncon_mean=float(s[:, :, 0].mean()), nefc_mean=float(s[:, :, 1].mean()), niter_mean=float(s[:, :, 2].mean()),
                niter_mean_last_substep=float(s[:, -1, 2].mean()), ncon_mean_last_substep=float(s[:, -1, 0].mean()),
                warm_kept_frac=float(s[:, :, 3].mean()), niter_max=int(s[:, :, 2].max()), nefc_max=int(s[:, :, 1].max()))
    tape = E.alloc_tape(E.tape_plan(n, 1))[0]
    graphs = dict(fwd_untaped=graph_of(lambda: e.control_step(*args)), fwd_taped=graph_of(lambda: e.control_step(*args, tape=tape)))
    C = S14.Chart14(json.loads(pathlib.Path(m.law_path).read_text()))
    g = torch.Generator(device="cuda").manual_seed(0)
    cq, cv = torch.randn(n, m.nq, device="cuda", generator=g), torch.randn(n, m.nv, device="cuda", generator=g)
    cl, ca = torch.randn(n, m.nmus, device="cuda", generator=g), torch.randn(n, m.nmus, device="cuda", generator=g)
    win = S14.Window14(n, 1)

    def window():
        win.reset()
        qk, vk, lk, ak, u = [X[k].clone().requires_grad_(True) for k in ("q", "v", "lce", "a", "u")]
        qk, vk, lk, ak, _wk = S14.Step14.apply(qk, vk, lk, ak, u, X["w"], e, win, C)
        ((cq * qk).sum() + (cv * vk).sum() + (cl * lk).sum() + (ca * ak).sum()).backward()

    arms = {k: gr.replay for k, gr in graphs.items()}
    arms["step_grad_a"] = window
    window()
    torch.cuda.synchronize()
    return arms, dict(src=src, work=work, nsub=E.NSUB, substep_ms=2.0, body=body, build=m.build, case=str(m.case_dir))


def run(a):
    import torch

    import bench_core as BC
    import inputs
    out = pathlib.Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    clock = BC.Clock(out.with_suffix(".smi.csv"))
    corpus = inputs.path("benchmark", f"corpus_{a.law}")
    rec = dict(prov=BC.provenance(), device_start=BC.device_state(), law=a.law, n=a.n, corpus=str(corpus), precision="f32",
               process=a.process)
    arms, info = x14_arms(a.law, np.load(corpus), a.n)
    torch.cuda.reset_peak_memory_stats()
    res = BC.time_arms(arms, clock)
    rec.update(info=info, arms=res, max_mem_gb=torch.cuda.max_memory_allocated() / 2**30)
    clock.stop()
    rec.update(device_end=BC.device_state(), clock_file=str(clock.path))
    BC.write(out, rec)
    print(f"[bench] {a.law} n {a.n} p {a.process}: " + ", ".join(f"{k} {v['ms_median']:.3f} ms (SM {v['sm_clock_median']})"
                                                             for k, v in res.items()), flush=True)


def collect(a):
    """worlds, law, arm, ms_per_env_step (Fig. 1c's CSV form): per cell the median over the processes of each process's median"""
    R = {}
    for p in sorted(pathlib.Path(a.runs).glob("*.json")):
        r = json.loads(p.read_text())
        for k, arm in (("fwd_untaped", "forward"), ("step_grad_a", "gradient")):
            R.setdefault((r["law"], r["n"], arm), []).append((r["arms"][k]["ms_median"], r["arms"][k]["sm_clock_median"], r["info"]["work"]))
    rows = []
    for (law, n, arm), v in sorted(R.items(), key=lambda x: ({"millard": 0, "geyer": 1}[x[0][0]], {"forward": 0, "gradient": 1}[x[0][2]], x[0][1])):
        rows.append(dict(worlds=n, law=law, arm=arm, ms_per_env_step=round(statistics.median(x[0] for x in v), 3), processes=len(v),
                         sm_clock_medians=" ".join(str(x[1]) for x in v)))
    with open(a.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"[bench] wrote {a.out} ({len(rows)} rows)")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sp = ap.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("run")
    r.add_argument("--law", choices=sorted(BODY), required=True)
    r.add_argument("--n", type=int, required=True)
    r.add_argument("--process", type=int, default=1)
    r.add_argument("--out", required=True)
    c = sp.add_parser("collect")
    c.add_argument("--runs", required=True)
    c.add_argument("--out", required=True)
    a = ap.parse_args()
    dict(run=run, collect=collect)[a.cmd](a)


if __name__ == "__main__":
    main()
