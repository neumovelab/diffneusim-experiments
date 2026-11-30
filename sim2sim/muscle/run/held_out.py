"""Replay DiffNeuSim's R14 imitation policy (imitation_kit/imitation_kit_r14_s2.toml, ep1320 EMA) in MuJoCo (mujoco-neumove) on the R14 MJCF.

Protocol = the run's held-out evaluation (eval_mimic): each clip once from frame 0, deterministic action, the env's
terminations, normalised return = sum r / ((T - 1) * 1.21), compared clip by clip with DiffNeuSim's own score of the checkpoint.

  python run/held_out.py [--clips stem,...|all] [--out results.json] [--states DIR]

--states writes each rollout's states (q, qd in the env chart, fibre length lce in metres, activation, excitation u, reward
per control step, dt) as DIR/<clip>_mujoco.npz, the arrays DiffNeuSim's record writer takes (run/write_records.py).
"""
import argparse
import importlib.metadata
import json
import pathlib
import sys
import time

import importlib.util
assert importlib.util.find_spec("mujoco"), 'the MuJoCo replay needs the sim2sim extra: pip install -e ".[sim2sim]"'
import mujoco
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import inputs  # noqa: E402
import r14_policy as P  # noqa: E402
from r14model import R14  # noqa: E402



def site_frames(r):
    """the 17 mimic sites: world position, quaternion (wxyz), world linear and angular velocity (at the site)"""
    m, d = r.m, r.d
    Pw, Qw, Vw, Ww = (np.zeros((17, k)) for k in (3, 4, 3, 3))
    v6 = np.zeros(6)
    for i, s in enumerate(r.site_ids):
        Pw[i] = d.site_xpos[s]
        mujoco.mju_mat2Quat(Qw[i], d.site_xmat[s])
        mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_SITE, s, v6, 0)
        Ww[i], Vw[i] = v6[:3], v6[3:]
    return Pw, Qw, Vw, Ww


def ref_tables(r, ref_q, ref_qd):
    """the reward's and the goal observation's reference tables from MuJoCo's FK of the clip (env chart in)"""
    T = ref_q.shape[0]
    out = {k: np.zeros((T, 16, 3)) for k in ("rpos", "rrot", "ang", "lin")}
    out.update(root_q=np.zeros((T, 4)), root_vw=np.zeros((T, 3)), RP=np.zeros((T, 3)), G=np.zeros((T, 48)), RV=np.zeros((T, 6)))
    for k in range(T):
        q, v = P.env_to_mujoco(ref_q[k], ref_qd[k])
        r.set_q40(q, v)
        mujoco.mj_forward(r.m, r.d)
        Pw, Qw, Vw, Ww = site_frames(r)
        rpos, rrot, ang, lin = P.site_quantities(Pw, Qw, Vw, Ww)
        out["rpos"][k], out["rrot"][k], out["ang"][k], out["lin"][k] = rpos, rrot, ang, lin
        out["root_q"][k] = q[3:7] / np.linalg.norm(q[3:7])
        out["root_vw"][k] = v[0:3]
        out["RP"][k] = q[0:3]
        out["G"][k] = (Pw[1:] - Pw[:1]).ravel()
        out["RV"][k] = np.concatenate([v[0:3], ref_qd[k, 0:3]])
    return out


RULES = {"own": (1.0, 0.15, 1.0), "code": (1.0, 1.0, 1.0), "table2": (0.5, 0.5, np.inf)}   # jump_score14.RULES (site m, root m, ang rad)


def rollout(r, pol, clip, e0_term_mm=False, trace=False):
    """one deterministic rollout of a clip from frame 0, as the run's scorers build it (eval_mimic / jump_score14): in eval mode
    the deviations end nothing, so it runs to the clip's end (float32 phase, P.clip_end_step) or a physical end and records the
    reward and MuscleMimic's three deviations per control step; each termination rule is scored afterwards (score()).
    e0_term_mm: E0_TERM=mm, the specialists' scoring env: no pelvis-height and no upright end (non-finite and |qd| > 60 remain)."""
    z = np.load(clip)
    ref_q, ref_qd = z["q"].astype(np.float64), z["qd"].astype(np.float64)
    T = ref_q.shape[0]
    tab = ref_tables(r, ref_q, ref_qd)
    gtab = {k: tab[k].astype(np.float32) for k in ("G", "RP", "RV")}
    # reset: clip frame 0, no noise, limit clamp; activation 0.05; the run's 8-round fibre start; contact warm start zero
    mujoco.mj_resetData(r.m, r.d)
    q_env, qd_env = P.reset_state(ref_q, ref_qd)
    q, v = P.env_to_mujoco(q_env, qd_env)
    r.set_q40(q, v)
    r.reset_muscles()
    rec = dict(rew=[], mm=[], done=[], clip_end=[], jerr=[])
    tr = dict(q=[], qd=[], a=[], lce=[], u=[], r=[]) if trace else None
    for k in range(T):
        q, v = r.get_q40()
        q_env, qd_env = P.mujoco_to_env(q, v)
        if trace:
            tr["q"].append(q.copy()); tr["qd"].append(qd_env.copy()); tr["a"].append(r.activation()); tr["lce"].append(r.lce())
        obs = P.build_obs(q_env, qd_env, r.lce(), gtab, k)
        u = pol.act(obs)
        r.control_step(u.astype(np.float64))
        mujoco.mj_forward(r.m, r.d)
        q, v = r.get_q40()
        q_env, qd_env = P.mujoco_to_env(q, v)
        Pw, Qw, Vw, Ww = site_frames(r)
        kf = min(k + 1, T - 1)
        rew, dev, _ = P.mimic_reward(q_env, qd_env, Pw, Qw, Vw, Ww, ref_q, ref_qd, tab, kf)
        _, phys, clip_end = P.eval_terminations(q_env, qd_env, dev, k + 1, T)
        if e0_term_mm:
            phys = not (np.all(np.isfinite(q_env)) and np.all(np.isfinite(qd_env))) or np.abs(qd_env).max() > P.QD_MAX
        if trace:
            tr["u"].append(u); tr["r"].append(rew)
        rec["rew"].append(rew); rec["mm"].append(dev); rec["done"].append(bool(phys or clip_end)); rec["clip_end"].append(bool(clip_end))
        rec["jerr"].append(np.degrees(np.abs(q_env[P.HINGE] - ref_q[kf, P.HINGE]).mean()))
        if phys or clip_end:
            break
    if trace:
        q, v = r.get_q40()
        tr["q"].append(q.copy()); tr["qd"].append(P.mujoco_to_env(q, v)[1]); tr["a"].append(r.activation()); tr["lce"].append(r.lce())
        tr = {k: np.asarray(x) for k, x in tr.items()}
    return T, rec, tr


def score(rec, T, rule):
    """jump_score14.score / eval_mimic's accounting under one rule: a step whose deviation passes the rule is not counted and
    fails the clip; a physical end before the clip's end counts its step and fails the clip"""
    ts, tr_, ta = rule
    ret, steps, failed, fail_step, phys, devs, jerr = 0.0, 0, False, None, False, [], []
    for t, (r_, (site, root, ang), done, ce) in enumerate(zip(rec["rew"], rec["mm"], rec["done"], rec["clip_end"])):
        fail_now = site > ts or root > tr_ or ang > ta
        if not fail_now:
            ret += r_; steps += 1; devs.append(site); jerr.append(rec["jerr"][t])
        else:
            fail_step = t
        phys_end = done and not ce and not fail_now
        phys = phys or phys_end
        failed = failed or fail_now or phys_end
        if fail_now or done:
            break
    return dict(norm_return=ret / ((T - 1) * P.MM_MAX_STEP_REWARD), failed=failed, steps=steps, fail_step=fail_step, phys_end=phys,
                site_dev_cm=100 * float(np.mean(devs)) if devs else None, joint_err_deg=float(np.mean(jerr)) if jerr else None)


def states_npz(path, tr):
    """a rollout's states, per control step (row k = after k steps), as DiffNeuSim's record writer takes them"""
    np.savez_compressed(path, q=tr["q"], qd=tr["qd"], lce=tr["lce"], activation=tr["a"], u=tr["u"], reward=tr["r"],
                        dt=np.float64(0.01), simulator=np.str_(f"mujoco {importlib.metadata.version('mujoco')}"))   # 10 ms control step


def run_clip(r, pol, stem, trace=False):
    """the R14 held-out evaluation of one clip (eval_mimic, MuscleMimic's code rule 1 m / 1 m / 1 rad, the env's own ends)"""
    T, rec, tr = rollout(r, pol, inputs.path("heldout", "clips", stem), trace=trace)
    s = score(rec, T, RULES["code"])
    res = dict(clip=stem, T=T, steps=s["steps"], failed=s["failed"],
               why="" if not s["failed"] else (f"deviation at step {s['fail_step'] + 1}" if s["fail_step"] is not None else "physical end"),
               norm_return=s["norm_return"], site_dev_cm=s["site_dev_cm"], joint_err_deg=s["joint_err_deg"],
               coupling_residual=float(r.coupling_residual()))
    return res, tr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", default="KIT_348_walking_run02_poses")
    ap.add_argument("--out", default=None)
    ap.add_argument("--states", default=None)
    a = ap.parse_args()
    stems = sorted(inputs.TOML["heldout"]["clips"]) if a.clips == "all" else a.clips.split(",")
    r = R14()
    pol = P.R14Policy(inputs.path("r14", "checkpoint"))
    out = []
    for stem in stems:
        t0 = time.time()
        res, tr = run_clip(r, pol, stem, trace=a.states is not None)
        res["wall_s"] = round(time.time() - t0, 1)
        print(json.dumps(res), flush=True)
        out.append(res)
        if tr is not None:
            pathlib.Path(a.states).mkdir(parents=True, exist_ok=True)
            states_npz(pathlib.Path(a.states) / f"{stem}_mujoco.npz", tr)
    nr = [x["norm_return"] for x in out]
    summ = dict(clips=len(out), norm_return=float(np.mean(nr)), failed=sum(x["failed"] for x in out),
                mujoco=importlib.metadata.version("mujoco"),
                checkpoint_sha256=inputs.entry("r14", "checkpoint")["sha256"])
    print("SUMMARY", json.dumps(summ))
    dn = json.loads(inputs.path("r14", "score").read_text())["per_clip"]   # DiffNeuSim's own held-out score of the checkpoint
    for x in out:
        x["diffneusim"] = dict(norm_return=dn[x["clip"]]["norm_return"], failed=dn[x["clip"]]["failed"])
    dd = np.array([x["norm_return"] - dn[x["clip"]]["norm_return"] for x in out])
    summ["vs_diffneusim"] = dict(diffneusim_norm_return=float(np.mean([dn[x["clip"]]["norm_return"] for x in out])),
                                 diffneusim_failed=sum(dn[x["clip"]]["failed"] for x in out),
                                 failed_same_clips=all(x["failed"] == dn[x["clip"]]["failed"] for x in out),
                                 per_clip_diff_mean=float(dd.mean()), per_clip_diff_sd=float(dd.std()),
                                 per_clip_diff_min=float(dd.min()), per_clip_diff_max=float(dd.max()))
    print("VS DIFFNEUSIM", json.dumps(summ["vs_diffneusim"]))
    if a.out:
        pathlib.Path(a.out).write_text(json.dumps(dict(summary=summ, clips=out), indent=1))


if __name__ == "__main__":
    main()
