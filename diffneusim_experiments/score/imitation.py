"""Score imitation policies the way the paper scored its own: every clip of a list once from its first frame, under MuscleMimic's
Table 2 protocol and under the paper's rule, on the GPU.

    python -m diffneusim_experiments.score CONFIG_OR_TASK --refs LIST --out DIR [--mode sto|det] [--seeds 0,1,2] [--ema] CKPT [CKPT ...]

CONFIG_OR_TASK is the policy's training config (training_configs/...) or its run's task.toml; LIST names the clips to score (one path
per line, absolute; for the KIT generalists the 108 held-out clips, clips/kit_test.txt). One world per clip.

Modes (the paper's two):
  sto  MuscleMimic's Table 2 protocol: actions SAMPLED from the policy's own distribution (SAPO's squashed Gaussian), evaluation
       seeds 0, 1, 2; headline rule "table2" = mean relative site deviation 0.5 m, root position 0.5 m, no orientation check.
  det  the mean action, one rollout; headline rule "ours" = 1 m / 1 m / 1 rad (the paper's "completes", and the held-out return
       of Fig. 2b).
Both rules are scored in both modes, post hoc on the recorded deviations, by the evaluation's own accounting in float32. The
observation normalizer is the checkpoint's, frozen.

This is the paper's scorer, ported to the package: mmproto14.py (sha256 904521d0...) for the rollout, the per-clip rows and the
summaries; mclip_score14.py (md5 01f023a7) for the construction; jump_score14.py (md5 7c5d8090) for the rule accounting. The
arithmetic is unchanged. The settings are the policy's training config reduced to what the paper's scoring jobs set (SCORING_KEEP):
the body, its build and contact law, the reset schedule and precision, the observation and network sizes, and the termination mode;
the training-only settings (fused reward, captured window, masked reset, levers, learner) are dropped, the env14 glue is off as in
scoring, and the list, the horizon and the start (no noise) are the scorer's.

Writes, per checkpoint, DIR/<ckpt stem>_score_<mode>.json (summary per rule, per-clip rows per seed, the mean and s.d. over seeds)
and per seed DIR/<ckpt stem>_score_<mode>_s<seed>.npz (every clip's per-step errors and deviation triple). README.md (Scoring an
imitation policy) says what each number means.
"""
import argparse
import dataclasses
import json
import math
import os
import pathlib
import time

import numpy as np
import torch

from diffneusim_experiments.score import mm_metrics as MM

# The settings the paper's scoring jobs had (their env file plus their exports), in this package's names. Every other setting of a
# training config is training-only and is dropped; their values come from the policy's own training config.
SCORING_KEEP = (
    "D16_BODY", "FULLBODY_DNMODEL", "FULLBODY_QK", "E0_MUSCLE_CASE", "E0_TREE14", "ENGINE14_KFIB", "X14_VARIANT",
    "X14_MILLARD_EQUIL_SCHEDULE", "X14_MILLARD_RESET_F32", "E0_ENGINE14", "E0_ENV14_EQUIL14", "E0_TERM",
    "DN_PATH", "DN_IMITATION", "DN_IM_MIMIC", "DN_CONTROL_HZ", "DN_SUBSTEPS", "DN_ACTOR_UNITS", "DN_CRITIC_UNITS",
    "DN_ACTION_GRAD_CLIP", "DN_OUT_BIAS", "SAPO_INIT_ALPHA", "DN_FK_COMPILE", "DN_FK_POINTWISE", "DN_TWIST_COMPILE",
    "DN_MIMIC_COMPILE", "SUITE_SKIP_DNREC",
)
# E0_ENV14_ACT14: the paper's scoring jobs ran the env's per-substep activation (the reward's a_sum / 5) on the earlier engine's filter,
# which DiffNeuSim does not ship; the engine's own activation op (env14.py, ACT14) owns it here.
SCORING_SET = {"E0_ENV14_GLUE": "0", "E0_ENV14_ACT14": "1", "DN_EPISODE": "30000", "DN_RSI_NO_NOISE": "1"}

RULES = {"table2": (0.5, 0.5, math.inf), "ours": (1.0, 1.0, 1.0)}
HEADLINE = {"sto": "table2", "det": "ours"}
EXPECT_NQ, EXPECT_QUATS = 40, ((3, 4), (24, 4), (32, 4))   # the free root's and the two Ball hips' quaternions (verified at build)
LS_BINS, LS_LO, LS_HI = 1400, -5.0, 2.0
DA_BINS, DA_LO, DA_HI = 2000, 0.0, 2.0
PCT = (1, 5, 25, 50, 75, 95, 99)
CAP, CAP_S = [], []
E14 = None


def scoring_settings(train, refs):
    """the scoring settings from a training config's resolved settings"""
    assert train.get("DN_IMITATION") == "1" and train.get("DN_IM_MIMIC") == "1", "an imitation config (MuscleMimic's tracking task)"
    assert "E0_APEX" not in train, "a jump config: the paper scored the jumps by height (eval/jump_r7, eval/jump_r18), not by tracking"
    s = {k: v for k, v in train.items() if k in SCORING_KEEP}
    s.update(SCORING_SET, DN_REF=str(refs))
    return s


def score(rec, T, max_r, rule):
    """the evaluation's accounting for one env under one rule, replayed on the record in its float32 arithmetic: the thresholds compared
    as float32, the return summed step by step in float32, divided by float32(T - 1) * float32(max step reward) (jump_score14.score)"""
    ts, tr, ta = (np.float32(x) for x in rule)
    alive, failed, ret, steps, fail_step, phys = True, False, np.float32(0.0), 0, None, False
    for t, (r, (site, root, ang), done, ce) in enumerate(zip(rec["rew"], rec["mm"], rec["done"], rec["clip_end"])):
        if not alive:
            break
        fail_now = bool((np.float32(site) > ts) or (np.float32(root) > tr) or (np.float32(ang) > ta))
        if not fail_now:
            ret = np.float32(ret + np.float32(r))
            steps += 1
        phys_end = done and not ce and not fail_now
        if fail_now and fail_step is None:
            fail_step = t
        phys = bool(phys or phys_end)
        failed = failed or fail_now or phys_end
        alive = not fail_now and not done
    den = np.float32(np.float32(T - 1) * np.float32(max_r))
    return dict(norm_return=float(np.float32(ret / den)), failed=failed, steps=steps, fail_step=fail_step, phys_end=phys)


def build(paths):
    """the evaluation's construction (mclip_score14.build): one env per clip, each from its FIRST frame on the reference with no reset
    noise, the policy's network, the engine installed after the algorithm"""
    global E14
    from diffneusim_experiments.env import env14
    from diffneusim_experiments.settings_store import SETTINGS as _SET
    from diffneusim_experiments.train import eval_mimic as EM
    from diffneusim_experiments.train import rl_algorithm_suite as S
    assert torch.cuda.is_available() and _SET.get("DN_IM_MIMIC") == "1" and _SET.get("E0_ENGINE14") == "1"
    n = len(paths)
    cfg = dataclasses.replace(S.DEFAULT_CONFIGS["fullbody"], n_env=n, episode_length=int(_SET["DN_EPISODE"]))
    env = S.make_env("fullbody", cfg, 1 + 12345, stochastic_init=True)
    env.stochastic_init = False
    task = env.imitation_task
    assert task.IM_MIMIC and task.n_clips == n, (task.n_clips, n)
    algo = S.make_algo("sapo", env, cfg, 1)
    e14 = env14.install_from_env(env, 1)
    assert e14 is not None
    print(f"[score] engine installed (glue {e14.glue}), {n} clips", flush=True)
    E14 = e14
    task.rsi = EM.first_frames(task)
    return env, task, algo, S


def install_capture(task):
    """record, per reward evaluation, the q / q_ref the reward read and the sim's and reference's root-relative site positions"""
    orig_core, orig_sites = task._mimic_core, task._mm_sites

    def sites(pos, quat, tw):
        out = orig_sites(pos, quat, tw)
        CAP_S.append(out[0])
        return out

    def core(q, qd, q_ref, qd_ref, pos, quat, i0, i1, wf):
        n0 = len(CAP_S)
        out = orig_core(q, qd, q_ref, qd_ref, pos, quat, i0, i1, wf)
        assert len(CAP_S) == n0 + 1, "one _mm_sites call per reward evaluation expected"
        rpos = CAP_S.pop()
        R = task._mm_ref["rpos"]
        ref = R[..., i0] * (1.0 - wf) + R[..., i1] * wf          # _mimic_core's lerp, the same expression on the same tensors
        assert torch.equal(rpos - ref, out[2]), "the captured site positions are not the ones the reward used"
        CAP.append(torch.cat([q.detach(), q_ref.detach(), rpos.detach().reshape(-1, q.shape[1]), ref.detach().reshape(-1, q.shape[1])], 0))
        return out
    task._mm_sites = sites
    task._mimic_core = core


def layout_of(task):
    m = task.m
    qb = tuple((int(s), int(L)) for s, L in m.quat_blocks)
    assert m.nq == EXPECT_NQ and qb == EXPECT_QUATS, (m.nq, qb)
    root = task.monitor.bodies[task._mm_root_body]
    assert root["joint"] in ("free", "freejoint") and int(root["qadr"]) == 0, root.get("joint")
    lay = MM.layout_root_excluded(m.nq, 0, qb)
    names = {}
    for b in task.monitor.bodies:
        if b.get("joint") not in (None, "fixed", "free", "freejoint"):
            names.setdefault(int(b["qadr"]), []).append(b["joint_name"])
    assert all(i in names for i in lay.scalar) and all(s in names for s in lay.balls), (sorted(names), lay)
    desc = dict(nq=m.nq, quat_blocks=qb, scalar=list(lay.scalar), balls=list(lay.balls),
                n_elements={b: lay.n_elements(b) for b in MM.BALL_MODES}, joints_per_coordinate={str(k): v for k, v in sorted(names.items())})
    return lay, desc


class StdStats:
    """the SAPO actor's std over visited states (pre-tanh) and, when sampled, the squashed spread"""
    def __init__(self, n_act, dev):
        self.h_ls = torch.zeros(LS_BINS, dtype=torch.float64, device=dev)
        self.h_da = torch.zeros(DA_BINS, dtype=torch.float64, device=dev)
        self.sum_std_act = torch.zeros(n_act, dtype=torch.float64, device=dev)
        self.k = dict(n=0, std=0.0, ls=0.0, lo=0, hi=0, da=0.0, da2=0.0, sat_a=0, sat_mu=0, z=0.0, z2=0.0)

    def add(self, ls_raw, mu, a, live):
        ls_raw, mu = ls_raw[live].double(), mu[live].double()
        ls = ls_raw.clamp(LS_LO, LS_HI)
        std = ls.exp()
        k = self.k
        k["n"] += ls.numel()
        k["std"] += float(std.sum())
        k["ls"] += float(ls.sum())
        k["lo"] += int((ls_raw <= LS_LO).sum())
        k["hi"] += int((ls_raw >= LS_HI).sum())
        self.sum_std_act += std.sum(0)
        self.h_ls += torch.histc(ls, LS_BINS, LS_LO, LS_HI)
        k["sat_mu"] += int((mu.tanh().abs() > 0.99).sum())
        if a is not None:
            a = a[live].double()
            d = (a.tanh() - mu.tanh()).abs()
            self.h_da += torch.histc(d, DA_BINS, DA_LO, DA_HI)
            k["da"] += float(d.sum())
            k["da2"] += float((d * d).sum())
            k["sat_a"] += int((a.tanh().abs() > 0.99).sum())
            z = (a - mu) / std
            k["z"] += float(z.sum())
            k["z2"] += float((z * z).sum())

    @staticmethod
    def pct(h, lo, hi):
        c = np.cumsum(h.cpu().numpy())
        edges = np.linspace(lo, hi, len(c) + 1)
        return {f"p{p}": float(edges[int(np.searchsorted(c, p / 100.0 * c[-1])) + 1]) for p in PCT}

    def report(self, sampled):
        k, n = self.k, self.k["n"]
        assert n > 0
        ls_p = self.pct(self.h_ls, LS_LO, LS_HI)
        out = dict(units="pre-tanh (the Normal before the squash)", logstd_clamp=[LS_LO, LS_HI], n_values=n,
                   std_mean=k["std"] / n, logstd_mean=k["ls"] / n, std_pct={p: math.exp(v) for p, v in ls_p.items()},
                   share_at_clamp_low=k["lo"] / n, share_at_clamp_high=k["hi"] / n, mean_action_saturated_share=k["sat_mu"] / n,
                   std_mean_per_action=[round(float(x), 5) for x in (self.sum_std_act / (n / self.sum_std_act.numel())).cpu()])
        if sampled:
            out.update(squashed_abs_delta_mean=k["da"] / n, squashed_delta_rms=math.sqrt(k["da2"] / n),
                       squashed_abs_delta_pct=self.pct(self.h_da, DA_LO, DA_HI), sampled_action_saturated_share=k["sat_a"] / n,
                       noise_z_mean=k["z"] / n, noise_z_sd=math.sqrt(max(k["z2"] / n - (k["z"] / n) ** 2, 0.0)))
        return out


def rollout(env, task, algo, S, ck, mode, seed, rule):
    actor = algo.actor
    assert type(actor).__name__ == "ActorSquashedMLP", type(actor).__name__
    assert getattr(algo, "latent", None) is None and not getattr(algo, "ltask", False), "a latent policy's sampling is not SAPO's"
    algo.actor.load_state_dict(ck["actor"])
    _r = ck["obs_rms"]
    algo.obs_rms.mean, algo.obs_rms.var, algo.obs_rms.count = _r["mean"], _r["var"], _r["count"]
    rms0 = (algo.obs_rms.mean.clone(), algo.obs_rms.var.clone(), float(algo.obs_rms.count))
    task.MM_ET = rule
    det = mode == "det"
    torch.manual_seed(seed)
    obs = env.reset()
    env.eval_mode = True
    CAP.clear()
    n = task.n_clips
    T = task.clip_T.cpu().numpy().astype(int)
    rew, mm, done, ce, cap, ovf, nefc, nonfin = [], [], [], [], [], [], [], []
    stats = StdStats(env.num_actions, env.device)
    E14.eng.zero_flags()
    live = torch.ones(n, dtype=torch.bool, device=env.device)
    with torch.no_grad():
        for _ in range(int(T.max())):
            on = algo.obs_rms.normalize(obs)
            x = actor.feature_net(on)
            mu, ls_raw = actor.mu(x), actor.logstd(x)
            a = S.policy_action(env, algo, obs, det)
            if det:
                assert torch.equal(a, mu), "the deterministic action is not the actor's mu"
            stats.add(ls_raw, mu, None if det else a, live)
            CAP.clear()
            obs, r, d, extra = env.step(torch.tanh(a))
            assert len(CAP) == 1, f"{len(CAP)} reward evaluations captured in one step (a fused reward bypasses task._mimic_core)"
            assert not bool(extra["term_desync"].any()), "the deviation rule ended an episode: eval_mode is off"
            ovf.append(((E14.eng.i["flags"] & 0x101) != 0).cpu().numpy().copy())
            nefc.append(E14.eng.i["stats"][..., 1].max(dim=1).values.cpu().numpy().copy())
            E14.eng.zero_flags()
            task.ref_at(env.phase)
            rew.append(r.cpu().numpy().copy())
            mm.append(np.stack([z.cpu().numpy() for z in task._mm_last], 1))
            done.append(d.cpu().numpy().copy())
            ce.append(extra["term_clip_end"].cpu().numpy().copy())
            nonfin.append(extra["term_nonfinite"].cpu().numpy().copy())
            cap.append(CAP[0].cpu().numpy())
            live = live & ~d
            if not bool(live.any()):
                break
    assert torch.equal(algo.obs_rms.mean, rms0[0]) and torch.equal(algo.obs_rms.var, rms0[1]) and float(algo.obs_rms.count) == rms0[2], \
        "the observation normalizer changed during evaluation"
    rew, mm, done, ce, nonfin, cap, ovf, nefc = (np.stack(z) for z in (rew, mm, done, ce, nonfin, cap, ovf, nefc))
    nq = task.m.nq
    S1 = (cap.shape[1] - 2 * nq) // 6
    assert cap.shape[1] == 2 * nq + 6 * S1 and S1 == len(task.mm_site_names) - 1, (cap.shape, S1)
    per = []
    for i in range(n):
        di = np.nonzero(done[:, i])[0]
        L = int(di[0]) + 1 if len(di) else len(rew)
        c = cap[:L, :, i]
        per.append(dict(T=int(T[i]), L=L, rec=dict(rew=[float(z) for z in rew[:L, i]], mm=[tuple(float(v) for v in mm[t, i]) for t in range(L)],
                                                   done=[bool(z) for z in done[:L, i]], clip_end=[bool(z) for z in ce[:L, i]]),
                        q=c[:, :nq], q_ref=c[:, nq:2 * nq], rpos=c[:, 2 * nq:2 * nq + 3 * S1].reshape(L, S1, 3),
                        rpos_ref=c[:, 2 * nq + 3 * S1:].reshape(L, S1, 3), nonfinite_end=bool(nonfin[L - 1, i]),
                        row_overflow_steps=int(ovf[:L, i].sum()), row_overflow_first=int(np.argmax(ovf[:L, i])) if ovf[:L, i].any() else None,
                        nefc_max=int(nefc[:L, i].max())))
    return per, stats.report(not det)


def score_seed(per, paths, task, lay):
    """per clip and rule: the evaluation's accounting (score) and MuscleMimic's errors over its valid steps"""
    rows, eval_view, steps_npz = {}, {k: {} for k in RULES}, {}
    max_r = task.mm_max_step_reward
    for p, r in zip(paths, per):
        stem = pathlib.Path(p).stem
        T, L = r["T"], r["L"]
        e = {f"jp_{b}": MM.err_joint_pos(r["q"], r["q_ref"], lay, ball=b) for b in MM.BALL_MODES}
        e["rpos"] = MM.err_rpos(r["rpos"], r["rpos_ref"])
        # cross-check: the termination measure (mean site distance) from the captured positions equals task._mm_last[0]
        site = np.linalg.norm(r["rpos"].astype(np.float64) - r["rpos_ref"], axis=-1).mean(-1)
        rec_site = np.array([m[0] for m in r["rec"]["mm"]])
        assert np.allclose(site, rec_site, rtol=1e-4, atol=1e-6, equal_nan=True), (stem, np.nanmax(np.abs(site - rec_site)))
        row = dict(clip=stem, frames=T, steps_recorded=L, nonfinite_end=r["nonfinite_end"], row_overflow_steps=r["row_overflow_steps"],
                   row_overflow_first=r["row_overflow_first"], nefc_max=r["nefc_max"], valid=r["row_overflow_steps"] == 0)
        for k, rule in RULES.items():
            s = score(r["rec"], T, max_r, rule)
            nv = s["fail_step"] + 1 if s["fail_step"] is not None else L          # MuscleMimic's valid steps, the ending step included
            if r["nonfinite_end"] and nv == L:
                nv = L - 1                                                          # a non-finite state has no error; listed per clip
            assert nv >= 1, (stem, k)
            row.update({f"{k}_{f}": s[f] for f in ("failed", "fail_step", "steps", "phys_end")})
            row[f"{k}_success"] = not s["failed"]
            row[f"{k}_norm_return"] = round(float(s["norm_return"]), 4)
            row[f"{k}_mm_valid_steps"] = nv
            row[f"{k}_frame_coverage"] = (nv + 1) / T
            if s["fail_step"] is not None:
                dv = r["rec"]["mm"][s["fail_step"]]
                row[f"{k}_fail_on"] = [nm for nm, xv, th in zip(("site", "root", "ang"), dv, rule) if np.float32(xv) > np.float32(th)]
                row[f"{k}_fail_dev"] = [round(float(xv), 4) for xv in dv]
            for name, v in e.items():
                assert np.isfinite(v[:nv]).all(), (stem, k, name)
                row[f"{k}_{name}_mean"] = MM.clip_mean(v[:nv])
                row[f"{k}_{name}_rms"] = MM.clip_rms(v[:nv])
            eval_view[k][stem] = dict(norm_return=row[f"{k}_norm_return"], failed=s["failed"], steps=s["steps"], frames=T)
        rows[stem] = row
        steps_npz[stem] = dict(e, mm=np.asarray(r["rec"]["mm"]), nv={k: row[f"{k}_mm_valid_steps"] for k in RULES})
    return rows, eval_view, steps_npz


def summarize(rows, steps_npz):
    out = {}
    for k in RULES:
        R = list(rows.values())
        fails = [x for x in R if x[f"{k}_failed"]]
        s = dict(n_clips=len(R), success=float(np.mean([x[f"{k}_success"] for x in R])), n_failed=len(fails),
                 n_phys_end=int(sum(x[f"{k}_phys_end"] for x in R)),
                 fail_on={c: int(sum(c in x.get(f"{k}_fail_on", []) for x in fails)) for c in ("site", "root", "ang")},
                 frame_coverage=float(sum(x[f"{k}_mm_valid_steps"] + 1 for x in R) / sum(x["frames"] for x in R)),
                 norm_return=float(np.mean([x[f"{k}_norm_return"] for x in R])), mm_valid_steps=int(sum(x[f"{k}_mm_valid_steps"] for x in R)))
        for name in [f"jp_{b}" for b in MM.BALL_MODES] + ["rpos"]:
            per = [steps_npz[c][name][:steps_npz[c]["nv"][k]] for c in rows]
            s[f"err_{name}_mean"] = MM.pool_mean(per)
            s[f"err_{name}_rms"] = MM.pool_rms(per)
        s["err_joint_pos_deg"] = math.degrees(s["err_jp_rotvec_mean"])
        s["err_rpos_cm"] = 100.0 * s["err_rpos_mean"]
        out[k] = s
    return out


def setup(config, refs):
    """the policy's training config (or a run's task.toml) -> the scoring settings, set as a run sets them; returns the clip paths"""
    from diffneusim import options as engine_options
    from diffneusim_experiments._paths import LEARN_ROOT
    from diffneusim_experiments.settings_store import SETTINGS
    from diffneusim_experiments.tasks import Task
    from diffneusim_experiments.tasks.settings import is_setting
    inherited = sorted(k for k in os.environ if is_setting(k))
    assert not inherited, f"the shell already sets {inherited}: scoring takes its settings from the config only (unset them first)"
    refs = pathlib.Path(refs).resolve()
    paths = [ln.strip() for ln in refs.read_text().splitlines() if ln.strip() and not ln.startswith("#")]
    assert paths and all(pathlib.Path(p).is_absolute() for p in paths), f"{refs}: one absolute clip path per line"
    stems = [pathlib.Path(p).stem for p in paths]
    assert len(set(stems)) == len(stems), "clip stems must be unique (per-clip rows are keyed by stem)"
    train, _ = Task.load(config).resolved(refs=refs, out=pathlib.Path("score_out").resolve(), init="none")
    settings = scoring_settings(train, refs)
    assert not SETTINGS.items() and not engine_options.current(), "one scoring per process"
    SETTINGS.update(settings)
    engine_options.set(**{k: v for k, v in settings.items() if k in engine_options.ENGINE_OPTIONS})
    os.chdir(LEARN_ROOT)                       # where the runs ran (data/ paths)
    return paths, settings


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("config", help="the policy's training config, or its run's task.toml")
    ap.add_argument("ckpts", nargs="+", help="checkpoints (a run's ckpt/fullbody_sapo_ep<N>.pt)")
    ap.add_argument("--refs", required=True, help="the clips to score: a list file, one absolute path per line")
    ap.add_argument("--out", required=True, help="the output directory")
    ap.add_argument("--mode", default="sto", choices=("sto", "det"), help="sto: MuscleMimic's Table 2 protocol (default); det: the mean action")
    ap.add_argument("--seeds", default=None, help="comma list; sto default 0,1,2, det default 0 (one value)")
    ap.add_argument("--ema", action="store_true", help="score the checkpoint's averaged policy (actor_ema), as the paper scored its policies")
    a = ap.parse_args()
    seeds = [int(x) for x in (a.seeds or ("0,1,2" if a.mode == "sto" else "0")).split(",")]
    assert len(set(seeds)) == len(seeds) and seeds, seeds
    assert a.mode == "sto" or len(seeds) == 1, "det is deterministic: one rollout (--seeds takes one value)"
    out = pathlib.Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    ckpts = [str(pathlib.Path(c).resolve()) for c in a.ckpts]
    paths, settings = setup(a.config, a.refs)
    env, task, algo, S = build(paths)
    dt = float(env.SUBSTEPS * env.dt)
    assert abs(dt - 0.01) < 1e-9, dt
    lay, lay_desc = layout_of(task)
    install_capture(task)
    head = HEADLINE[a.mode]
    print(f"[score] mode {a.mode}, seeds {seeds}, headline rule {head} {RULES[head]}, {len(paths)} clips, layout {lay_desc['n_elements']}",
          flush=True)
    for c in ckpts:
        t0 = time.time()
        ck = torch.load(c, map_location="cuda")
        if a.ema:
            assert "actor_ema" in ck, f"{c}: no actor_ema (a run with learn.ema off, or a slim export that already is the average)"
            ck["actor"] = ck["actor_ema"]
        runs = []
        for seed in seeds:
            per, std = rollout(env, task, algo, S, ck, a.mode, seed, RULES[head])
            rows, view, steps_npz = score_seed(per, paths, task, lay)
            summ = summarize(rows, steps_npz)
            runs.append(dict(seed=seed, summary=summ, action_std=std, per_clip=rows, eval_mimic_view=view))
            np.savez_compressed(out / f"{pathlib.Path(c).stem}_score_{a.mode}_s{seed}.npz", clips=np.array(list(steps_npz)),
                                **{f"{stem}__{k}": v for stem, d in steps_npz.items() for k, v in d.items() if k != "nv"},
                                **{f"{stem}__nv_{k}": v for stem, d in steps_npz.items() for k, v in d["nv"].items()})
            h = summ[head]
            print(f"[score] {pathlib.Path(c).stem} seed {seed}: {head} success {h['success']:.4f} ({h['n_failed']} failed, "
                  f"fail_on {h['fail_on']}, phys {h['n_phys_end']}), joint {h['err_joint_pos_deg']:.3f} deg, rpos {h['err_rpos_cm']:.3f} cm, "
                  f"std mean {std['std_mean']:.4f}", flush=True)
        across = {}
        for k in RULES:
            for f in ("success", "frame_coverage", "norm_return", "err_joint_pos_deg", "err_rpos_cm", "err_jp_w_only_mean", "err_jp_exclude_mean"):
                v = np.array([r["summary"][k][f] for r in runs], dtype=np.float64)
                across[f"{k}_{f}"] = dict(per_seed=v.tolist(), mean=float(v.mean()), sd_ddof1=float(v.std(ddof=1)) if len(v) > 1 else None)
        res = dict(ckpt=c, epoch=ck.get("epoch"), mode=a.mode, deterministic=a.mode == "det", seeds=seeds, headline_rule=head,
                   rules={k: [x if math.isfinite(x) else None for x in v] for k, v in RULES.items()}, rules_note="site m, root m, angle rad; None = off",
                   seeding="torch.manual_seed(seed) before env.reset(); the actor's Normal.rsample draws on the default CUDA generator",
                   normalizer="frozen (the checkpoint's obs_rms; asserted unchanged)", joint_layout=lay_desc, across_seeds=across,
                   runs=[{k: v for k, v in r.items() if k not in ("per_clip", "eval_mimic_view")} for r in runs],
                   per_clip_by_seed={str(r["seed"]): r["per_clip"] for r in runs},
                   eval_mimic_view=runs[0]["eval_mimic_view"] if a.mode == "det" else None,
                   row_overflow=dict(mask="0x101", invalid_clips_by_seed={str(r["seed"]): [x for x, y in r["per_clip"].items() if not y["valid"]]
                                                                         for r in runs},
                                     note="a listed clip passed the row or hand capacity: it rewound at least one substep, so its score is invalid"),
                   seconds=round(time.time() - t0, 1), config=str(pathlib.Path(a.config).resolve()), refs=str(pathlib.Path(a.refs).resolve()),
                   ema=a.ema, scoring_settings=settings)
        (out / f"{pathlib.Path(c).stem}_score_{a.mode}.json").write_text(json.dumps(res, indent=1))
        print(f"[score] {pathlib.Path(c).stem}: " + ", ".join(f"{k} success {across[f'{k}_success']['mean']:.4f}" for k in RULES)
              + f"; {res['seconds']} s", flush=True)
    print("[score] DONE", flush=True)


if __name__ == "__main__":
    main()
