"""The G1 open-loop drift check (evaluation only): how fast our engine and stock MuJoCo diverge on one
open-loop action sequence, read against each simulator's divergence from ITSELF under a tiny target perturbation.

MuJoCo side = the law's own source model: mujoco_scene.py's MjSim (mjlab 8bb2bc9e's compiled G1 tracking scene, MuJoCo 3.16.0;
models/derived/unitree_g1_soft_law.json was exported from it), foot friction 0.6 (the law's train_foot_friction). NOT mj_law.py's
rebuild of g1.xml (the 11-11 sim2sim records ran that one on MuJoCo 3.10.0). Our side = the f64 CPU law (CpuLaw). Same controller by
construction: the scene's PD servos are asserted equal to the law's gain table, actuator to actuator.

  0 contact check  the effective parameters of a settled foot contact on each side, in both simulators at the SAME state (MuJoCo's
                   state after 50 control steps holding frame 0's reference pose from frame 0's reference state): the contact list,
                   condim, friction, solref, solimp, margin - gap (MuJoCo's includemargin) and the rows' R, D, aref. Any difference over 1e-9 (relative) stops
                   the script before any rollout
  1 row A          per start frame (STARTS), the policy's mean actions recorded closed loop on our f64 law (BMTrack, one world, the
                   clip's reference state, zero warm start, no noise / pushes; the R-G1 run's residual action), then the same actions
                   replayed open loop in: our law again (must equal the recording bitwise), MuJoCo, and each simulator with every
                   control target shifted by delta * s (s a fixed +-1 pattern over the 29 actuators, rng 0) for delta in DELTAS
                   (the same-engine baselines). Horizon H control steps, cut before the motion-end rewrite (step 295 - frame) and at
                   the first termination on either side (BeyondMimic's rule as BMTrack: anchor height 0.25 m, gravity-z 0.8, end
                   effector height 0.25 m)
  2 reverse        (labelled symmetry check) actions recorded closed loop in MuJoCo, replayed open loop on our law; whether those
                   actions equal row A's bitwise is recorded (the policy acts in float32, so a state difference far below its rounding
                   gives the same actions and the reverse pair is then row A's pair again)
  3 closed loop    the R-G1 robust rule (arm_a3.easy_bench: 32 worlds, N(0, 1e-6) starts, 296 steps, mean action; pass =
                   >= 29 / 32 and MPKPE <= 80.5 mm) for the crossing EMA policy on this MuJoCo 3.16.0 model, with our CPU f64 law as
                   the in-process control (the torch here is the uv env's, not the 11-11 venv's)
Outputs (no run labels in the series): OUT/series.csv (one row per start, pair, step), OUT/series.npz, OUT/summary.json, and the
contact check / closed-loop rows in OUT/summary.json. Run from the repo root (mjlab pins MuJoCo 3.16.0):
  uv run --python 3.12 --with "mjlab @ git+https://github.com/mujocolab/mjlab@8bb2bc9e187797689ec82c78c35019afd2fd0376" \
    python sim2sim/g1/openloop_drift.py --npz <their side_kick_motion.npz> --run <R-G1 sapo_s42 dir> --out <dir>"""
import argparse
import csv
import hashlib
import json
import pathlib
import sys
import time

import mujoco
import numpy as np
import torch

from diffneusim._paths import ROOT
from diffneusim_experiments.g1 import arm_a3 as A3
from diffneusim_experiments.rl import g1_bm_env as B
from diffneusim_experiments.rl import g1_soft_env as G

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from mujoco_scene import MjSim  # noqa: E402

STARTS = (0, 37, 74, 111, 148, 185, 222, 259)
H = 150
DELTAS = (1e-12, 1e-9, 1e-6)
SETTLE = 50
DT = torch.float64
RTOL = 1e-9


# rg1_sim2sim.py's agent_for (SAPO branch) and robust, verbatim in effect: importing that module pulls mj_law -> export_g1, which is
# pinned to MuJoCo 3.10.0 and refuses this 3.16.0 environment
def agent_for(meta, snap, lm, m):
    assert "actor_ema" in snap, "SAPO snapshots only (the R-G1 SAPO run)"
    from diffneusim_experiments.rl import g1_bm_sapo as S
    env = B.BMTrack(G.CpuLaw(B.ROBOT_BODIES), m, lm, 2, ship=meta["ship"], device="cpu", dtype=DT, seed=meta["seed"],
                    residual=meta.get("residual", False))
    ag = S.SapoBM(env, dict(meta["cfg"], n_env=2), seed=meta["seed"])
    ag.load_policy(snap)
    return {w: (lambda o, _w=w: ag.act_mean(o, which=_w)) for w in ("ema", "raw")}


def robust(law, lm, m, meta, act):
    e = A3.EasyTrack(law, m, lm, A3.EASY_N, ship=False, device="cpu", dtype=DT, seed=meta["seed"], sampling="start", pushes=False,
                     obs_noise=False, reset_noise=False, sigma=A3.EASY_SIGMA, noise_seed=meta["seed"], residual=meta.get("residual", False))
    r = A3.easy_bench(e, act, mpkpe=True)
    r["passed"] = bool(r["success_rate"] >= A3.EASY_PASS and r["mpkpe"] <= A3.RG1_MPKPE_BAR)
    r["secondary"] = {k: bool(r["success_rate"] >= A3.EASY_PASS and f(r)) for k, f in A3.RG1_SECONDARY.items()}
    return r


class MjSimLaw:
    """n worlds of MjSim's model (mjlab 8bb2bc9e, MuJoCo 3.16.0) behind CpuLaw's step / frames signature, as mj_law.MjLaw; frames from
    our own FK (CpuLaw.frames) so BMTrack reads the same quantities on both sides. delta: [29] added to every ctrl (actuator order)."""
    taped = False

    def __init__(self, n, lm, delta=None):
        sim = MjSim(1, foot_friction=lm.train_foot_friction)
        m = self.m = sim.m
        assert (m.nq, m.nv, m.nu) == (G.NQ, G.NV, G.NU), (m.nq, m.nv, m.nu)
        free = [j for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE]
        assert len(free) == 1 and m.jnt_qposadr[free[0]] == 0 and m.jnt_dofadr[free[0]] == 0
        for j in lm.L["joints"]:                                        # the law's layout IS this scene's
            jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "robot/" + j["name"])
            assert jid >= 0 and m.jnt_qposadr[jid] == j["qadr"] and m.jnt_dofadr[jid] == j["dof"], j["name"]
        act_of_dof = {int(m.jnt_dofadr[m.actuator_trnid[a, 0]]): a for a in range(m.nu)}
        acts = sorted(lm.L["actuators"], key=lambda a: a["index"])
        self.perm = np.array([act_of_dof[a["dof"]] for a in acts])      # law actuator k -> scene actuator perm[k]
        for k, a in enumerate(acts):                                    # one gain table: the same PD servo per actuator
            s = self.perm[k]
            assert m.actuator_gaintype[s] == mujoco.mjtGain.mjGAIN_FIXED and m.actuator_biastype[s] == mujoco.mjtBias.mjBIAS_AFFINE
            assert np.allclose([m.actuator_gainprm[s, 0], -m.actuator_biasprm[s, 1], -m.actuator_biasprm[s, 2]], [a["kp"], a["kp"], a["kd"]],
                               rtol=1e-12, atol=0), (k, a)
            assert bool(m.actuator_forcelimited[s]) == bool(a["forcelimited"]) and np.allclose(m.actuator_forcerange[s], a["forcerange"])
        self.feet = sim.feet
        assert np.all(m.geom_friction[self.feet, 0] == lm.train_foot_friction)
        self.lm, self.n = lm, int(n)
        self.d = [mujoco.MjData(m) for _ in range(self.n)]
        self.fk = G.CpuLaw(B.ROBOT_BODIES)
        self.delta = None if delta is None else np.asarray(delta, np.float64)
        self.bodies = np.asarray(B.ROBOT_BODIES, np.int32)

    def step(self, slot, qpos, qvel, warm, ctrl, foot):
        qp, qv, u = (t.detach().cpu().double().numpy() for t in (qpos, qvel, ctrl))
        assert np.allclose(foot.detach().cpu().double().numpy(), self.lm.train_foot_friction)
        if self.delta is not None:
            u = u + self.delta
        oq, ov = np.empty_like(qp), np.empty_like(qv)
        for i, d in enumerate(self.d):
            d.qpos[:], d.qvel[:] = qp[i], qv[i]
            d.ctrl[self.perm] = u[i]
            for _ in range(4):
                mujoco.mj_step(self.m, d)
            oq[i], ov[i] = d.qpos, d.qvel
        q, v = torch.as_tensor(oq, dtype=qpos.dtype), torch.as_tensor(ov, dtype=qpos.dtype)
        fr = self.fk.frames(q, v)
        return dict(qpos=q, qvel=v, warm=warm.clone(), **{k: fr[k] for k in ("xpos", "xquat", "xvel", "xangvel")})

    def frames(self, qpos, qvel):
        return self.fk.frames(qpos, qvel)


class Shifted:
    """CpuLaw with every ctrl shifted by delta (actuator order)."""
    taped = False

    def __init__(self, delta):
        self.law, self.delta = G.CpuLaw(B.ROBOT_BODIES), torch.as_tensor(delta, dtype=DT)
        self.bodies = self.law.bodies

    def step(self, slot, qpos, qvel, warm, ctrl, foot):
        return self.law.step(slot, qpos, qvel, warm, ctrl + self.delta, foot)

    def frames(self, qpos, qvel):
        return self.law.frames(qpos, qvel)


def contact_check(lm, m, sim_law):
    """Section 0. Returns the printed dict; asserts agreement."""
    mm, d = sim_law.m, mujoco.MjData(sim_law.m)
    qp, qv = m.state(torch.tensor([0]))
    d.qpos[:], d.qvel[:] = qp[0].numpy(), qv[0].numpy()
    d.ctrl[sim_law.perm] = lm.ctrl(m.joint_pos[torch.tensor([0])])[0].numpy()
    for _ in range(4 * SETTLE):
        mujoco.mj_step(mm, d)
    mujoco.mj_forward(mm, d)
    soft = G.CpuLaw(B.ROBOT_BODIES).soft
    r, c = soft.rows(d.qpos.copy(), d.qvel.copy(), lm.train_foot_friction)
    nc = d.ncon
    mj_pairs = [(int(d.contact[i].geom1), int(d.contact[i].geom2)) for i in range(nc)]
    assert mj_pairs == list(zip(c["g1"].tolist(), c["g2"].tolist())), ("contact lists differ", mj_pairs, list(zip(c["g1"], c["g2"])))
    ne = d.nefc
    assert len(r["type"]) == ne and (r["type"] == d.efc_type[:ne]).all(), "row types differ"
    rel = lambda a, b: float(np.abs(a - b).max() / max(np.abs(b).max(), 1e-300)) if a.size else 0.0  # noqa: E731
    err = dict(dist=float(np.abs(c["dist"] - np.array([d.contact[i].dist for i in range(nc)])).max()) if nc else 0.0,
               R=rel(r["R"], d.efc_R[:ne]), D=rel(r["D"], d.efc_D[:ne]), aref=rel(r["aref"], d.efc_aref[:ne]))
    name = lambda g: mujoco.mj_id2name(mm, mujoco.mjtObj.mjOBJ_GEOM, g) or str(g)  # noqa: E731
    pairs = {(p["g1"], p["g2"]): p for p in lm.L["pairs"]}
    out = dict(state="MuJoCo after %d control steps holding frame 0's reference pose from frame 0's reference state" % SETTLE,
               n_contacts=nc, n_rows=ne, max_err=err, sides={})
    for side in ("left", "right"):
        idx = [i for i in range(nc) if f"{side}_foot" in name(d.contact[i].geom2) or f"{side}_foot" in name(d.contact[i].geom1)]
        idx = [i for i in idx if "terrain" in name(d.contact[i].geom1) or "terrain" in name(d.contact[i].geom2)
               or d.contact[i].geom1 == 0 or d.contact[i].geom2 == 0]
        assert idx, f"no settled {side} foot-floor contact"
        i = min(idx, key=lambda i: d.contact[i].dist)                   # the deepest
        ct = d.contact[i]
        rows = [k for k in range(ne) if d.efc_id[k] == i]
        p = pairs[(int(ct.geom1), int(ct.geom2))]
        fric = [lm.train_foot_friction if p.get("foot_geom", -1) >= 0 else p["friction"][0]] + list(p["friction"][1:])
        mj = dict(geoms=[name(ct.geom1), name(ct.geom2)], dist=float(ct.dist), condim=int(ct.dim), friction=ct.friction[:5].tolist(),
                  solref=ct.solref.tolist(), solimp=ct.solimp.tolist(), includemargin=float(ct.includemargin),
                  R=d.efc_R[rows].tolist(), D=d.efc_D[rows].tolist(), aref=d.efc_aref[rows].tolist())
        # friction as MuJoCo's per-contact 5-vector (slide, slide, spin, roll, roll) from the pair's (slide, spin, roll)
        ours = dict(geoms=mj["geoms"], dist=float(c["dist"][i]), condim=int(p["condim"]), friction=[fric[0], fric[0], fric[1], fric[2], fric[2]],
                    solref=list(p["solref"]), solimp=list(p["solimp"]), includemargin=float(p["margin"]) - float(p["gap"]),
                    R=r["R"][rows].tolist(), D=r["D"][rows].tolist(), aref=r["aref"][rows].tolist())
        for k in ("condim", "includemargin"):
            assert mj[k] == ours[k], (side, k, mj[k], ours[k])
        for k in ("friction", "solref", "solimp", "R", "D", "aref"):
            assert np.allclose(mj[k], ours[k], rtol=RTOL, atol=0), (side, k, mj[k], ours[k])
        out["sides"][side] = dict(mujoco=mj, ours=ours)
    for k, v in err.items():
        assert v <= RTOL, ("row / contact mismatch", k, v)
    return out


def reset_at(env, f):
    """BMTrack.reset_all at start frame f (reference state, zero warm start; no noise in these envs)."""
    allw = torch.ones(env.n, dtype=torch.bool)
    env.reset_terminated.zero_()
    env.time = torch.full_like(env.time, int(f))
    env._write_reference_state(allw)
    env.action.zero_()
    env.prev_action.zero_()
    env.length.zero_()
    env._refresh_frames(allw)
    env._update_command()
    env.initial_reset_done = True
    return env._observe()


def mk_env(law, lm, m, meta):
    return B.BMTrack(law, m, lm, 1, ship=False, device="cpu", dtype=DT, seed=meta["seed"], sampling="start", pushes=False,
                     obs_noise=False, reset_noise=False, residual=meta.get("residual", False))


@torch.no_grad()
def record(law, lm, m, meta, act, f):
    env = mk_env(law, lm, m, meta)
    ob = reset_at(env, f)["actor"]
    K = min(H, 295 - f)
    acts, qs, end = [], [env.qpos[0].clone()], None
    for k in range(1, K + 1):
        a = act(ob)
        acts.append(a.clone())
        out = env.step(a)
        if bool((out["terminated"] | out["truncated"]).any()):
            end = k
            break
        qs.append(env.qpos[0].clone())
        ob = out["actor"]
    return acts, torch.stack(qs), end


@torch.no_grad()
def replay(law, lm, m, meta, acts, f):
    env = mk_env(law, lm, m, meta)
    reset_at(env, f)
    qs, end = [env.qpos[0].clone()], None
    for k, a in enumerate(acts, 1):
        out = env.step(a)
        if bool((out["terminated"] | out["truncated"]).any()):
            end = k
            break
        qs.append(env.qpos[0].clone())
    return torch.stack(qs), end


def diff(qa, qb):
    """per common step: root position difference (mm), RMS joint-angle difference (deg), root orientation difference (rad)."""
    n = min(len(qa), len(qb))
    a, b = qa[:n], qb[:n]
    root = 1e3 * (a[:, :3] - b[:, :3]).norm(dim=1)
    rms = torch.rad2deg(((a[:, 7:] - b[:, 7:]) ** 2).mean(1).sqrt())
    ori = 2 * torch.arccos(torch.clamp((a[:, 3:7] * b[:, 3:7]).sum(1).abs(), max=1.0))
    return root.numpy(), rms.numpy(), ori.numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True)
    ap.add_argument("--run", required=True, help="the R-G1 SAPO seed-42 run dir (meta.json, policy_crossing_ema.pt)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--skip-closed", action="store_true")
    a = ap.parse_args()
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    lm = G.LawMap()
    m = G.Motion(a.npz, lm, dtype=DT)
    rd = pathlib.Path(a.run)
    meta = json.loads((rd / "meta.json").read_text())
    ck = torch.load(rd / "policy_crossing_ema.pt", weights_only=False, map_location="cpu")
    assert ck.get("which") == "ema", ck.get("which")
    act = agent_for(meta, ck["snapshot"], lm, m)["ema"]
    sim = MjSimLaw(1, lm)
    summ = dict(mujoco=mujoco.__version__, torch=torch.__version__, model="sim2sim/g1/mujoco_scene.py MjSim (mjlab 8bb2bc9e), foot friction "
                f"{lm.train_foot_friction}", law_sha256=hashlib.sha256((ROOT / "models/derived/unitree_g1_soft_law.json").read_bytes()).hexdigest(),
                clip_sha256=hashlib.sha256(pathlib.Path(a.npz).read_bytes()).hexdigest(), policy="crossing EMA, update %s" % ck.get("it"),
                starts=STARTS, horizon=H, deltas=DELTAS, settle_steps=SETTLE)
    # ---- 0 contact check (asserts; stops before any rollout on a difference)
    summ["contact_check"] = cc = contact_check(lm, m, sim)
    print("CONTACT CHECK PASS:", json.dumps({k: cc[k] for k in ("n_contacts", "n_rows", "max_err")}), flush=True)
    for side, v in cc["sides"].items():
        for who in ("mujoco", "ours"):
            x = v[who]
            print(f"  {side} {who:6s} {x['geoms']} dist {x['dist']:.3e} condim {x['condim']} friction {x['friction']} solref {x['solref']} "
                  f"solimp {x['solimp']} includemargin {x['includemargin']} R[0] {x['R'][0]:.9e} D[0] {x['D'][0]:.9e}", flush=True)
    (out / "summary.json").write_text(json.dumps(summ, indent=1, default=float))
    sgn = np.where(np.random.default_rng(0).random(G.NU) < 0.5, -1.0, 1.0)
    summ["delta_pattern"] = sgn.tolist()
    # ---- 1 row A + baselines, 2 reverse
    rows, ends = [], {}
    for f in STARTS:
        acts, q_rec, e_rec = record(G.CpuLaw(B.ROBOT_BODIES), lm, m, meta, act, f)
        q_rep, e_rep = replay(G.CpuLaw(B.ROBOT_BODIES), lm, m, meta, acts, f)
        assert e_rep == e_rec and len(q_rep) == len(q_rec) and torch.equal(q_rep, q_rec), "our open-loop replay is not the recording"
        q_mj, e_mj = replay(MjSimLaw(1, lm), lm, m, meta, acts, f)
        traj = {"ours": (q_rec, e_rec), "mujoco": (q_mj, e_mj)}
        for dl in DELTAS:
            traj[f"ours+{dl:g}"] = replay(Shifted(dl * sgn), lm, m, meta, acts, f)
            traj[f"mujoco+{dl:g}"] = replay(MjSimLaw(1, lm, dl * sgn), lm, m, meta, acts, f)
        acts_m, q_mrec, e_mrec = record(MjSimLaw(1, lm), lm, m, meta, act, f)
        traj["rev:mujoco"] = (q_mrec, e_mrec)
        traj["rev:ours"] = replay(G.CpuLaw(B.ROBOT_BODIES), lm, m, meta, acts_m, f)
        pairs = [("A", "ours", "mujoco")] + [(f"self_ours_{dl:g}", "ours", f"ours+{dl:g}") for dl in DELTAS] + \
                [(f"self_mujoco_{dl:g}", "mujoco", f"mujoco+{dl:g}") for dl in DELTAS] + [("reverse", "rev:mujoco", "rev:ours")]
        ends[f] = {k: (None if v[1] is None else int(v[1])) for k, v in traj.items()}
        ends[f]["actions"], ends[f]["actions_rev"] = len(acts), len(acts_m)
        ends[f]["actions_rev_bitwise_equal"] = len(acts) == len(acts_m) and all(torch.equal(x, y) for x, y in zip(acts, acts_m))
        for lab, x, y in pairs:
            root, rms, ori = diff(traj[x][0], traj[y][0])
            for k in range(len(root)):
                rows.append(dict(start=f, pair=lab, step=k, root_mm=root[k], rms_joint_deg=rms[k], root_ori_rad=ori[k],
                                 root_z_a=float(traj[x][0][k, 2]), root_z_b=float(traj[y][0][k, 2])))
        pick = lambda lab, k: next((r for r in rows if r["start"] == f and r["pair"] == lab and r["step"] == k), None)  # noqa: E731
        s = " ".join(f"{k}:" + "/".join("-" if pick(lab, k) is None else f"{pick(lab, k)['root_mm']:.2e}" for lab in
                                        ("A", "self_ours_1e-09", "self_mujoco_1e-09")) for k in (10, 25, 50, 100, 150))
        print(f"start {f}: ends {ends[f]}; root mm A / self-ours 1e-9 / self-mujoco 1e-9 at {s}  ({time.time() - t0:.0f} s)", flush=True)
    with open(out / "series.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    np.savez(out / "series.npz", **{k: np.array([r[k] for r in rows]) for k in rows[0]})
    summ["ends"] = ends
    (out / "summary.json").write_text(json.dumps(summ, indent=1, default=float))
    # ---- 3 closed loop (the R-G1 robust rule) on MuJoCo 3.16.0, with our CPU f64 law as the in-process control
    if not a.skip_closed:
        summ["closed_loop"] = {}
        for name, law in (("ours CPU f64", G.CpuLaw(B.ROBOT_BODIES)), ("MuJoCo 3.16.0 (MjSim)", MjSimLaw(A3.EASY_N, lm))):
            r = robust(law, lm, m, meta, act)
            summ["closed_loop"][name] = r
            print(f"CLOSED LOOP {name}: {r['n_success']}/32, MPKPE {1e3 * r['mpkpe']:.2f} mm, pass {r['passed']} ({time.time() - t0:.0f} s)",
                  flush=True)
            (out / "summary.json").write_text(json.dumps(summ, indent=1, default=float))
    print(f"RG1 OPENLOOP DRIFT DONE ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
