"""The scorers shared by every arm of the G1 comparison (seconds.md section 4), on a values-only g1_soft_env.G1SoftTrack of its own:
  benchmark      InstantMimic's criterion: every world from frame 0 with no noise (its deterministic reset), the policy's
                 deterministic action, BeyondMimic's G1 terminations only, until the clip's last frame; returns the fraction of
                 worlds that complete, the APE (root excluded) in two frames and the global MPJPE over the steps alive:
                   ape       translation frame (root position subtracted, world-aligned), the scorer's original APE
                   ape_root  InstantMimic's metric_frame "root": each side's bodies in its own root's frame (position and
                             rotation), so a root orientation error drops out (envs/tracking/metrics.py, 947430ee). Its
                             aggregation over steps and worlds here is ours (per-world mean over alive steps); theirs is
                             not checked
  pass_fraction  Q1's robustness column: the same, from frame 0 with N(0, sd) on the joint positions and N(0, 2.5 sd) on their
                 rates (the base untouched; tools/e0speed/oneclip/mclip_score14_pf.first_frames_pf's law), a fixed seed
`act(obs) -> action` is the arm's deterministic policy on the env's raw observation (the arm applies its own normaliser)."""
from __future__ import annotations

import torch

from . import g1_soft_env as G


def ape_frames(xpos, xquat, rp, rq):
    """Per-world APE over the non-root tracked bodies at one step, [n] each: (translation frame, root frame). Body 0 is the root."""
    d_tr = ((xpos - xpos[:, :1]) - (rp - rp[:, :1])).norm(dim=-1)[:, 1:]
    ls = G.qrot_inv(xquat[:, :1].expand_as(xquat), xpos - xpos[:, :1])
    lr = G.qrot_inv(rq[:, :1].expand_as(rq), rp - rp[:, :1])
    d_root = (ls - lr).norm(dim=-1)[:, 1:]
    return d_tr.mean(1), d_root.mean(1)


def mpkpe_frames(xpos, rp):
    """BeyondMimic's MPKPE at one step, [n]: the global position error averaged over every tracked body (pelvis included)."""
    return (xpos - rp).norm(dim=-1).mean(1)


def r_mpkpe_frames(xpos, rp, rq, anchor_pos_pre, anchor_quat_pre, i_anchor):
    """BeyondMimic's r_mpkpe at one step, [n] (beyondmimic_tracking/reference.py motion_relative_to_robot_anchor, then
    metrics.py compute_root_relative_mpkpe): the reference re-anchored on the robot's pre-step anchor (its horizontal position,
    the reference anchor's height, the yaw of q_robot_anchor * q_ref_anchor^-1), against the post-step bodies."""
    ra_p, ra_q = rp[:, i_anchor], rq[:, i_anchor]
    dp = torch.cat([anchor_pos_pre[:, :2], ra_p[:, 2:3]], -1)
    dq = G.yaw_quat(G.qmul(anchor_quat_pre, G.qconj(ra_q)))
    tgt = dp[:, None] + G.qrot(dq[:, None].expand_as(rq), rp - ra_p[:, None])
    return (tgt - xpos).norm(dim=-1).mean(1)


def _failed(info):
    return info["anchor_z"] | info["anchor_ori"] | info["ee_z"] | info["nonfinite"]


@torch.no_grad()
def benchmark(env_eval, act, horizon=None, q_noise=None):
    """From frame 0, deterministic (q_noise None) or with a joint-position offset [n, 29]. mpjpe is BeyondMimic's MPKPE
    (also returned as mpkpe); r_mpkpe is theirs; each scored step compares the post-step bodies with the frame the step
    advances to (the frame our reward uses), r_mpkpe's anchor taken before the step."""
    e, n = env_eval, env_eval.n
    e.reset(torch.ones(n, dtype=torch.bool, device=e.dev), torch.zeros(n, dtype=torch.long, device=e.dev),
            q_noise=None if q_noise is None else q_noise.to(e.dt))
    alive = torch.ones(n, dtype=torch.bool, device=e.dev)
    H = horizon or (e.m.T - 1)
    ia = e.i_anchor
    ape_sum, apr_sum, gmp_sum, rmp_sum, cnt = (torch.zeros(n, device=e.dev) for _ in range(5))
    for _ in range(H):
        pre = e.frames if e.frames is not None else e.be.frames(e.qpos, e.qvel)
        ap, aq = pre["xpos"][:, ia].clone(), pre["xquat"][:, ia].clone()
        fr, r, term, tout, info = e.step(act(e.observe().float()).to(e.dt))
        rp, rq = e.ref(e.t)[:2]
        a_tr, a_root = ape_frames(fr["xpos"], fr["xquat"], rp, rq)
        live = alive.float()
        ape_sum += a_tr.float() * live
        apr_sum += a_root.float() * live
        gmp_sum += mpkpe_frames(fr["xpos"], rp).float() * live
        rmp_sum += r_mpkpe_frames(fr["xpos"], rp.to(fr["xpos"].dtype), rq.to(fr["xpos"].dtype), ap.to(fr["xpos"].dtype),
                                  aq.to(fr["xpos"].dtype), ia).float() * live
        cnt += live
        alive = alive & ~_failed(info)
    c = cnt.clamp_min(1)
    mp = float((gmp_sum / c).mean())
    return dict(success=float(alive.float().mean()), ape=float((ape_sum / c).mean()), ape_root=float((apr_sum / c).mean()),
                mpjpe=mp, mpkpe=mp, r_mpkpe=float((rmp_sum / c).mean()), horizon=H,
                survival_steps=float(cnt.mean()))       # the scored steps up to and including the first failure (H if none)


@torch.no_grad()
def q1u(env_eval, act, seed=20261110, half=0.0087):
    """Q1-u: the benchmark from frame 0 with a uniform offset in [-half, half] rad on each joint (sd
    0.005 at half 0.0087), the root and every velocity the reference's; its success is the pass fraction. Not Q1 (no rate noise)."""
    g = torch.Generator(device=env_eval.dev).manual_seed(seed)
    qn = (2.0 * torch.rand(env_eval.n, G.NU, generator=g, device=env_eval.dev) - 1.0) * half
    return benchmark(env_eval, act, q_noise=qn)


@torch.no_grad()
def pass_fraction(env_eval, act, seed=20261110, sd=0.005):
    e, n = env_eval, env_eval.n
    g = torch.Generator(device=e.dev).manual_seed(seed)
    qn = sd * torch.randn(n, G.NU, generator=g, device=e.dev)
    vn = 2.5 * sd * torch.randn(n, G.NU, generator=g, device=e.dev)
    e.reset(torch.ones(n, dtype=torch.bool, device=e.dev), torch.zeros(n, dtype=torch.long, device=e.dev), q_noise=qn.to(e.dt),
            qd_noise=vn.to(e.dt))
    alive = torch.ones(n, dtype=torch.bool, device=e.dev)
    for _ in range(e.m.T - 1):
        fr, r, term, tout, info = e.step(act(e.observe().float()).to(e.dt))
        alive &= ~_failed(info)
    return float(alive.float().mean())
