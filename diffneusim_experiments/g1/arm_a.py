"""Arm A's runner: InstantMimic's PPO recipe (diffneusim/rl/g1_ppo.py) on the G1 env (g1_soft_env, production GPU
law) for one clip and seed, to InstantMimic's criterion.
  every iteration   a JSON line: iteration, active seconds (CLOCK_MONOTONIC_RAW, a device sync at each iteration's end), stats
  every 5 iterations the benchmark (g1_soft_eval.benchmark: 32 worlds from frame 0, no noise, mean action, BeyondMimic's terms, the whole
                    clip), outside the active time; and the perturbed-start pass fraction (Q1's noise law) beside it
  stop              at the first benchmark with success >= 0.9 (the criterion), or at --max-active seconds, or --max-iters
  at the first pass after the clock: first_pass.pt (the model, both standardisers, the config) and
                    Q1-u (g1_soft_eval.q1u) on the same 32 worlds; the benchmark row already holds MPKPE and r_mpkpe
The first iteration (compiles, allocations) runs before the clock starts; its learning is kept and it is iteration 1.
  python -m diffneusim_experiments.g1.arm_a --npz side_kick.npz --out DIR [--seed 42] [--n 2048] [--max-active 120] [--pf-every 5]
The paper's G1 PPO rows (Supplementary Table S9): A1c = --capture, A1all = --capture --all; this file is
A1all's (added in 1.1.0), the A1c path unchanged by A1all's additions. meta.json also records run_env.
"""
import argparse
import json
import pathlib
import time

import torch

from diffneusim_experiments.rl import g1_ppo as P  # noqa: E402
from diffneusim_experiments.rl import g1_ppo_all as PA  # noqa: E402
from diffneusim_experiments.rl import g1_soft_env as G  # noqa: E402
from diffneusim_experiments.rl import g1_soft_eval as E  # noqa: E402
from diffneusim.run_env import describe as env_line, run_env  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n", type=int, default=P.CFG["n_env"])
    ap.add_argument("--rollouts", type=int, default=P.CFG["rollouts"], help="steps per world per iteration (InstantMimic's 6)")
    ap.add_argument("--max-active", type=float, default=120.0)
    ap.add_argument("--max-iters", type=int, default=3000)
    ap.add_argument("--bench-every", type=int, default=5)
    ap.add_argument("--pf-every", type=int, default=5)
    ap.add_argument("--cpu", action="store_true", help="the f64 CPU law (a CPU smoke test of this runner; no timing meaning)")
    ap.add_argument("--eval-n", type=int, default=32)
    ap.add_argument("--success-threshold", type=float, default=0.9,
                    help="the criterion's 0.9; any other value is a smoke of the first-pass path, recorded in meta.json")
    ap.add_argument("--capture", action="store_true", help="capture the rollout and the update after iteration 1 (outside the clock)")
    ap.add_argument("--all", action="store_true", help="A1all: g1_ppo_all.PPOAll (fused env regions, compiled "
                    "loss and Newton-Schulz) + TF32 process-wide; needs --capture")
    ap.add_argument("--dry", action="store_true", help="CHECK_ONLY: imports, the law map and the motion on the CPU; no engine, no GPU")
    a = ap.parse_args()
    if a.dry:
        lm0 = G.LawMap()
        m0 = G.Motion(a.npz, lm0)
        print(f"DRY ok: {m0.T} frames, {len(lm0.joints)} joints, cfg rollouts {P.CFG['rollouts']}, out {a.out}")
        return
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.all:
        assert a.capture and not a.cpu, "--all is the captured GPU arm"
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    dev = "cpu" if a.cpu else "cuda"
    dt = torch.float64 if a.cpu else torch.float32
    sync = (lambda: None) if a.cpu else torch.cuda.synchronize
    lm = G.LawMap(device=dev)
    m = G.Motion(a.npz, lm, device=dev, dtype=dt)
    tr = lm.ids(G.TRACKED)
    law = (lambda k: G.CpuLaw(tr)) if a.cpu else (lambda k: G.GpuLaw(k, tr))
    env = G.G1SoftTrack(law(a.n), m, lm, a.n, device=dev, dtype=dt)
    ev = G.G1SoftTrack(law(a.eval_n), m, lm, a.eval_n, early_termination=False, device=dev, dtype=dt)
    cfg = dict(P.CFG, n_env=a.n, rollouts=a.rollouts)
    ppo = (PA.PPOAll if a.all else P.PPO)(env, cfg, seed=a.seed)
    act = lambda o: ppo.model(ppo.obs_rms(o))[0]  # noqa: E731  (the mean action)
    meta = dict(cfg={k: v for k, v in cfg.items()}, seed=a.seed, n=a.n, npz=a.npz, gpu="cpu" if a.cpu else torch.cuda.get_device_name(),
                obs_dim=ppo.obs_dim, horizon=m.T - 1, torch=torch.__version__, capture=a.capture, all=a.all,
                success_threshold=a.success_threshold, smoke=a.success_threshold != 0.9, run_env=run_env())
    print(env_line(meta["run_env"]), flush=True)
    (out / "meta.json").write_text(json.dumps(meta, indent=1, default=str))
    log = open(out / "train.jsonl", "a")
    s = ppo.iteration()                                   # iteration 1: compiles and allocations, before the clock
    sync()
    if a.capture:
        ppo.capture()                                     # graph capture: setup, outside the clock (InstantMimic excludes it too)
        sync()
    active, first_pass, first_pf = 0.0, None, None
    log.write(json.dumps(dict(it=ppo.it, active_s=0.0, warmup=True, **s)) + "\n")
    while ppo.it < a.max_iters and active < a.max_active:
        t0 = P.raw_now()
        s = ppo.iteration()
        sync()
        active += P.raw_now() - t0
        row = dict(it=ppo.it, active_s=active, **s)
        if ppo.it % a.bench_every == 0:
            row["bench"] = E.benchmark(ev, act)
            if a.pf_every and ppo.it % a.pf_every == 0:
                row["pass_fraction"] = E.pass_fraction(ev, act)
            if first_pass is None and row["bench"]["success"] >= a.success_threshold:
                first_pass = dict(it=ppo.it, active_s=active, bench=row["bench"], pass_fraction=row.get("pass_fraction"))
        log.write(json.dumps(row) + "\n"); log.flush()
        if first_pass is not None:
            break
    if first_pass is not None:                            # after the clock: the checkpoint and Q1-u
        torch.save(dict(model=ppo.model.state_dict(), obs_rms=ppo.obs_rms.state_dict(), val_rms=ppo.val_rms.state_dict(),
                        cfg=cfg, it=ppo.it, seed=a.seed, npz=a.npz), out / "first_pass.pt")
        first_pass["q1u"] = E.q1u(ev, act)
    res = dict(first_pass=first_pass, iterations=ppo.it, active_s=active, s_per_iter=active / max(ppo.it - 1, 1))
    (out / "result.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res))


if __name__ == "__main__":
    main()
