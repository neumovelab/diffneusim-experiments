"""The G1 sim2sim rerun under MuJoCo 3.16.0 on the law's source scene (after openloop_drift.py's split showed
the 11-11 rows' MuJoCo 3.10.0 carries their whole open-loop gap): every recorded R-G1 sim2sim row, the same rule (rg1_sim2sim.robust:
arm_a3.easy_bench, 32 worlds, N(0, 1e-6) starts with noise seed = the run's seed, 296 steps, the mean action; PASS = >= 29 / 32 and
MPKPE <= 80.5 mm; the secondary bars) on two backends: our f64 CPU law (the in-process control) and MjSim (mjlab 8bb2bc9e, MuJoCo
3.16.0, foot friction 0.6; openloop_drift.MjSimLaw). For the crossing policies, rg1_sim2sim's open-loop drift from the unperturbed
frame-0 start too, on MjSim, at steps 10 / 25 / 50 / 100 / 200 / 295 (295, not 296: at 296 the env's motion-end rewrite replaces both
states by frame 0's reference, so the 11-11 script's step-296 value was not a drift). One JSON line per (run, policy, actor, backend);
then a table beside the 11-11 records (OUT/table316.md).
  uv run --python 3.12 --with "mjlab @ git+https://github.com/mujocolab/mjlab@8bb2bc9e187797689ec82c78c35019afd2fd0376" \
    python sim2sim/g1/transfer_table.py --npz NPZ --records s2s_sapo.jsonl s2s_ppo.jsonl --out DIR RUN_DIR [RUN_DIR ...]"""
import argparse
import json
import pathlib
import sys
import time

import mujoco
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import openloop_drift as A  # noqa: E402

B, G, A3 = A.B, A.G, A.A3
AT = (10, 25, 50, 100, 200, 295)


def agent_for(meta, snap, lm, m):
    """rg1_sim2sim.agent_for (its import pulls the 3.10.0-pinned exporter): SAPO's two actors or PPO's current one."""
    if "actor_ema" in snap:
        return A.agent_for(meta, snap, lm, m)
    from diffneusim_experiments.rl import g1_bm_ppo as P
    env = B.BMTrack(G.CpuLaw(B.ROBOT_BODIES), m, lm, int(meta["n"]), ship=meta["ship"], device="cpu", dtype=A.DT, seed=meta["seed"],
                    residual=meta.get("residual", False))
    ag = P.BMPPO(env, meta["cfg"], seed=meta["seed"])
    ag.restore(snap)
    return {"current": ag.act_mean}


@torch.no_grad()
def open_loop(lm, m, meta, act):
    """rg1_sim2sim.open_loop with MjSim: the mean actions recorded on our f64 law from the unperturbed frame-0 start, replayed in MuJoCo"""
    mk = lambda law: B.BMTrack(law, m, lm, 1, ship=False, device="cpu", dtype=A.DT, seed=meta["seed"], sampling="start",  # noqa: E731
                               pushes=False, obs_noise=False, reset_noise=False, residual=meta.get("residual", False))
    eo = mk(G.CpuLaw(B.ROBOT_BODIES))
    ob = eo.reset_all()["actor"]
    acts, qo, term_o = [], [eo.qpos.clone()], None
    for k in range(1, max(AT) + 1):
        a = act(ob)
        acts.append(a.clone())
        out = eo.step(a)
        if bool((out["terminated"] | out["truncated"]).any()):
            term_o = k
            break
        qo.append(eo.qpos.clone())
        ob = out["actor"]
    em = mk(A.MjSimLaw(1, lm))
    em.reset_all()
    qm, term_m = [em.qpos.clone()], None
    for k, a in enumerate(acts, 1):
        out = em.step(a)
        if bool((out["terminated"] | out["truncated"]).any()):
            term_m = k
            break
        qm.append(em.qpos.clone())
    rows = {}
    for k in AT:
        if k < len(qo) and k < len(qm):
            a, b = qo[k][0], qm[k][0]
            dq = float(2 * torch.arccos(torch.clamp(torch.abs((a[3:7] * b[3:7]).sum()), max=1.0)))
            rows[str(k)] = dict(root_pos_m=float((a[:3] - b[:3]).norm()), root_ori_rad=dq, joint_linf_rad=float((a[7:] - b[7:]).abs().max()))
    return dict(drift=rows, ours_end_step=term_o, mujoco_end_step=term_m, actions=len(acts))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True)
    ap.add_argument("--records", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("runs", nargs="+")
    a = ap.parse_args()
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    lm = G.LawMap()
    m = G.Motion(a.npz, lm, dtype=A.DT)
    rec = [json.loads(x) for p in a.records for x in pathlib.Path(p).read_text().splitlines() if x.strip()]
    mj = dict(mujoco=mujoco.__version__, model="sim2sim/g1/mujoco_scene.py MjSim (mjlab 8bb2bc9e), foot friction 0.6")
    new = []
    with open(out / "s2s316.jsonl", "w") as f:
        for rd in map(pathlib.Path, a.runs):
            meta = json.loads((rd / "meta.json").read_text())
            for pf in sorted(rd.glob("policy_*.pt")):
                ck = torch.load(pf, weights_only=False, map_location="cpu")
                acts = agent_for(meta, ck["snapshot"], lm, m)
                for w in ([ck["which"]] if "which" in ck else list(acts)):
                    base = dict(run=rd.name, policy=pf.stem, actor=w, it=ck.get("it"), seed=meta["seed"])
                    for name, law in (("ours CPU f64", G.CpuLaw(B.ROBOT_BODIES)), ("MuJoCo 3.16.0", A.MjSimLaw(A3.EASY_N, lm))):
                        r = A.robust(law, lm, m, meta, acts[w])
                        row = dict(base, backend=name, **r, **(mj if name.startswith("MuJoCo") else {}))
                        new.append(row)
                        f.write(json.dumps(row, default=float) + "\n")
                        f.flush()
                        print(f"{rd.name} {pf.stem} {w} {name}: {r['n_success']}/32 MPKPE {1e3 * r['mpkpe']:.2f} mm pass {r['passed']} "
                              f"({time.time() - t0:.0f} s)", flush=True)
                    if pf.stem.startswith("policy_crossing"):
                        ol = open_loop(lm, m, meta, acts[w])
                        row = dict(base, backend="open loop ours f64 -> MuJoCo 3.16.0", **ol, **mj)
                        new.append(row)
                        f.write(json.dumps(row, default=float) + "\n")
                        print(f"{rd.name} {pf.stem} {w} open loop: end ours {ol['ours_end_step']} mujoco {ol['mujoco_end_step']}; "
                              f"{json.dumps(ol['drift'])[:260]}", flush=True)
    # the table beside the 11-11 records
    key = lambda d: (d["run"], d["policy"], d["actor"])  # noqa: E731
    cell = lambda d: "-" if d is None else f"{d['n_success']}/32, {1e3 * d['mpkpe']:.2f} mm, {'PASS' if d['passed'] else 'fail'}"  # noqa: E731
    pick = lambda rows, k, b: next((d for d in rows if key(d) == k and d["backend"].startswith(b)), None)  # noqa: E731
    lines = ["run | policy | actor | it | ours GPU f32 (11-11 run row) | ours CPU f64 (11-11) | ours CPU f64 (now) | MuJoCo 3.10.0 (11-11, "
             "mj_law rebuild) | MuJoCo 3.16.0 (now, source scene) | 3.16.0 MPKPE - CPU f64 (mm)",
             "--- | --- | --- | --- | --- | --- | --- | --- | --- | ---"]
    for k in dict.fromkeys(key(d) for d in new if "n_success" in d):
        c_now, j_now = pick(new, k, "ours CPU f64"), pick(new, k, "MuJoCo 3.16.0")
        it = (c_now or j_now)["it"]
        lines.append(" | ".join([*k, str(it), cell(pick(rec, k, "ours GPU f32")), cell(pick(rec, k, "ours CPU f64")), cell(c_now),
                                 cell(pick(rec, k, "MuJoCo")), cell(j_now), f"{1e3 * (j_now['mpkpe'] - c_now['mpkpe']):+.4f}"]))
    lines += ["", "open loop (frame 0, crossing policies): run | policy | actor | MuJoCo end step 3.10.0 (11-11) / 3.16.0 | root m at step 50 "
              "3.10.0 / 3.16.0 | root m at step 100 3.10.0 / 3.16.0"]
    for d in new:
        if d["backend"].startswith("open loop"):
            o = pick(rec, key(d), "open loop")
            g = lambda x, s: "-" if x is None or s not in x["drift"] else f"{x['drift'][s]['root_pos_m']:.2e}"  # noqa: E731
            lines.append(f"{d['run']} | {d['policy']} | {d['actor']} | {o and o['mujoco_end_step']} / {d['mujoco_end_step']} | "
                         f"{g(o, '50')} / {g(d, '50')} | {g(o, '100')} / {g(d, '100')}")
    (out / "table316.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"RG1 SIM2SIM 3.16.0 DONE ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
