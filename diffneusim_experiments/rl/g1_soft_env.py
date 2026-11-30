"""Unitree G1 one-clip tracking on the D16 soft law.

Physics is the production law (models/derived/unitree_g1_soft_law.json) in MuJoCo's native layout, batch-first:
  qpos [n, 36] = root position, root quaternion (w x y z), the 29 joints; qvel [n, 35] = root linear velocity (world), root angular
  velocity (body), the 29 joint rates; warm [n, 35] the solver's warm start; ctrl [n, 29] the position actuators' setpoints in the
  law's ACTUATOR order (LawMap.ctrl permutes from the joint order). The law's joint order is the dnmodel's actuator order (asserted).
Backends share one signature (tools/d16/soft_capi.py Soft.control_step_batch):
  CpuLaw   the f64 CPU law (soft_capi), for CPU tests; values only
  GpuLaw   the production GPU extension (tools/d16_binding/soft_engine.py's ext), with one output / tape / foot-friction slot per
           window step, so that step k's adjoint reads step k's own buffers (the reading of the extension: the adjoint reads only
           what it is passed, except the foot friction, which SoftEngine keeps global). Host-side only: no kernel is touched.
The env (G1SoftTrack) is the same for both arms:
  action     residual PD: setpoint = q_ref(t + 1) + half_range * a, clamped to the joint range (InstantMimic's
             _apply_action_ref_kernel, with the next reference frame as NablaMimic's residual recipe)
  reward     InstantMimic's body-state power sum (envs/tracking/reward_kernels.py, base.yaml weights): E = 100 e_pos + 5 e_rot +
             0.1 e_lin + 0.1 e_ang, each a mean over the tracked bodies and 3 components of the squared world-frame error (rotation:
             the axis-angle of the quaternion difference), r = 1 / (1 + E). Deviation (labelled): their simulated linear velocity is
             MuJoCo's cvel (at the root subtree's COM); here both sim and reference use the body origin's world velocity
  terminate  BeyondMimic's G1 terms (mjlab 15ebce88 tracking_env_cfg.py / config/g1/env_cfgs.py): anchor (torso_link) height
             error > 0.25 m, anchor projected-gravity z error > 0.8, any end effector's height error > 0.25 m; plus, in training
             only and when enabled, InstantMimic's early termination (reward < 0.15 for 4 consecutive steps)
  observe    obs_phc below: InstantMimic's feature set (snu_imitation/observation_runtime.py, future_observation_kernels.py
             phc_v6: joint state; the bodies' heading-frame position, 6D rotation, linear and angular velocity; per future body
             the 24 features diff pos / diff rot 6D / diff lin vel / diff ang vel / local ref pos / local ref rot 6D; the previous
             action). Representation differences (labelled): joint angles raw (theirs 6D), body positions root-relative with the root
             height apart (theirs relative to the root's ground point), velocities unscaled (theirs x 0.1; the standardiser absorbs
             a scale), the 14 tracked bodies
  reset      the reference state at a frame, masked (torch.where; no host sync), warm start zeroed (mj_resetData)
"""
from __future__ import annotations

import json
import pathlib

import numpy as np
import torch

from diffneusim._paths import ROOT as ROOT  # the repo root
from diffneusim.engine.g1_law import (LAW, DNMODEL, NQ, NV, NU, _load_json_c, qmul, qconj, qrot, qrot_inv,  # noqa: E402,F401
                                      LawMap, CpuLaw, GpuLaw)   # the G1 law (moved to the engine in the split's S3)
CONTROL_DT = 0.02
TRACKED = ("pelvis", "left_hip_roll_link", "left_knee_link", "left_ankle_roll_link", "right_hip_roll_link", "right_knee_link",
           "right_ankle_roll_link", "torso_link", "left_shoulder_roll_link", "left_elbow_link", "left_wrist_yaw_link",
           "right_shoulder_roll_link", "right_elbow_link", "right_wrist_yaw_link")     # mjlab's G1 motion body_names
ANCHOR = "torso_link"
EE = ("left_ankle_roll_link", "right_ankle_roll_link", "left_wrist_yaw_link", "right_wrist_yaw_link")
TERM_ANCHOR_Z, TERM_ANCHOR_ORI, TERM_EE_Z = 0.25, 0.8, 0.25
REW_W = dict(pos=100.0, rot=5.0, lin=0.1, ang=0.1)           # InstantMimic humanoid/imitation/base.yaml reward.tracking.weights
ET_REWARD, ET_STEPS = 0.15, 4                                  # its termination.early (type reward)


def quat_axis_angle(q, eps=1e-8):
    """The rotation vector of unit quaternions (shortest rotation), differentiable at 0."""
    q = torch.where(q[..., :1] < 0, -q, q)
    s = q[..., 1:].norm(dim=-1, keepdim=True)
    ang = 2.0 * torch.atan2(s, q[..., :1])
    scale = torch.where(s > eps, ang / s.clamp_min(eps), 2.0 + 0.0 * s)
    return q[..., 1:] * scale


def quat_mat6(q):
    """The first two columns of the rotation matrix, [..., 6]."""
    o = torch.ones_like(q[..., :1])                             # the unit axes on the device (no host constant: capturable)
    z = torch.zeros_like(o)
    ex = qrot(q, torch.cat([o, z, z], -1))
    ey = qrot(q, torch.cat([z, o, z], -1))
    return torch.cat([ex, ey], -1)


def yaw_quat(q):
    """The heading of q as a rotation about world z: the yaw of its x axis, atan2(R10, R00) (PHC's calc_heading, mjlab's yaw_quat);
    undefined when the x axis is vertical."""
    w, x, y, z = q.unbind(-1)
    yaw = torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    zero = torch.zeros_like(w)
    return torch.stack([torch.cos(0.5 * yaw), zero, zero, torch.sin(0.5 * yaw)], -1)


# ---------------------------------------------------------------------------------------------- the reference
class Motion:
    """A 50 Hz motion file of tools/g1_lafan1_convert.py's format (mjlab's keys; bodies in MuJoCo order without the world, which is
    the dnmodel's body order) mapped onto the law's body indices."""

    def __init__(self, npz_path, lawmap, device="cpu", dtype=torch.float64, dnmodel_path=DNMODEL):
        d = np.load(npz_path, allow_pickle=False)
        assert int(d["fps"][0]) == 50, d["fps"]
        jm = _load_json_c(dnmodel_path)
        jnames = [b["name"] for b in jm["bodies"]]
        T, nbj = d["body_pos_w"].shape[:2]
        assert nbj == len(jnames), (nbj, len(jnames))
        idx = [lawmap.body[n] for n in jnames]
        self.T = T
        t = lambda a: torch.as_tensor(np.asarray(a, np.float64), dtype=dtype, device=device)  # noqa: E731
        self.joint_pos, self.joint_vel = t(d["joint_pos"]), t(d["joint_vel"])
        assert self.joint_pos.shape == (T, NU)
        full = lambda a, w: torch.zeros(T, lawmap.nb, w, dtype=dtype, device=device).index_copy_(1, torch.tensor(idx, device=device), t(a))  # noqa: E731
        self.bpos, self.bquat = full(d["body_pos_w"], 3), full(d["body_quat_w"], 4)
        self.bvel, self.bang = full(d["body_lin_vel_w"], 3), full(d["body_ang_vel_w"], 3)
        self.bquat[:, : min(idx)] = torch.tensor([1.0, 0, 0, 0], dtype=dtype, device=device)   # world / terrain rows: identity
        self.pelvis = lawmap.body["pelvis"]
        assert self.pelvis == 2

    def state(self, f):
        """The reference's law state at frames f [n] (long): qpos [n, 36], qvel [n, 35] (root angular velocity in the body frame)."""
        p, q = self.bpos[f, self.pelvis], self.bquat[f, self.pelvis]
        v, w = self.bvel[f, self.pelvis], self.bang[f, self.pelvis]
        qpos = torch.cat([p, q, self.joint_pos[f]], -1)
        qvel = torch.cat([v, qrot_inv(q, w), self.joint_vel[f]], -1)
        return qpos, qvel


# ---------------------------------------------------------------------------------------------- the task
def obs_phc(lm, tracked, xpos, xquat, xvel, xang, qpos, qvel, a_prev, ref):
    """PHC-style observation in the sim root's heading frame H (yaw of the pelvis):
      self: root height; tracked bodies' positions relative to the root, 6D rotations, linear and angular velocities (all in H);
            joint positions and velocities
      task: the next reference frame's tracked bodies: positions relative to the sim root, position errors, 6D of the reference
            rotations and of the rotation errors, linear and angular velocity errors (all in H)
      the previous action"""
    root_p, root_q = xpos[:, :1], xquat[:, :1]                 # tracked[0] is the pelvis
    H = yaw_quat(root_q).expand_as(xquat)
    rel = lambda v: qrot_inv(H, v)  # noqa: E731
    n = xpos.shape[0]
    rp, rq, rv, rw = ref
    self_obs = [qpos[:, 2:3], rel(xpos - root_p).reshape(n, -1), quat_mat6(qmul(qconj(H), xquat)).reshape(n, -1),
                rel(xvel).reshape(n, -1), rel(xang).reshape(n, -1), qpos[:, 7:], qvel[:, 6:]]
    task_obs = [rel(rp - root_p).reshape(n, -1), rel(rp - xpos).reshape(n, -1), quat_mat6(qmul(qconj(H), rq)).reshape(n, -1),
                quat_mat6(qmul(qconj(H), qmul(qmul(rq, qconj(xquat)), H))).reshape(n, -1), rel(rv - xvel).reshape(n, -1),
                rel(rw - xang).reshape(n, -1)]
    return torch.cat(self_obs + task_obs + [a_prev], -1)


class G1SoftTrack:
    """One clip, n worlds. State lives here; the arms drive step() (values) or their own differentiable wrapper over the same parts."""

    def __init__(self, backend, motion, lawmap, n, foot_friction=None, early_termination=True, device="cpu", dtype=torch.float64):
        self.be, self.m, self.lm, self.n = backend, motion, lawmap, int(n)
        self.dev, self.dt = device, dtype
        self.tr = lawmap.ids(TRACKED)
        assert list(np.asarray(backend.bodies.cpu() if torch.is_tensor(backend.bodies) else backend.bodies)) == self.tr, \
            "the backend's frame bodies must be TRACKED in order"
        self.i_anchor, self.i_ee = TRACKED.index(ANCHOR), [TRACKED.index(e) for e in EE]
        # index and constant tensors on the device: a Python list index or a host constant inside step() is a host-to-device
        # copy, which CUDA graph capture forbids (a capture test failed on it)
        self.tr_t = torch.tensor(self.tr, dtype=torch.long, device=device)
        self.i_ee_t = torch.tensor(self.i_ee, dtype=torch.long, device=device)
        self.g_down = torch.tensor([0.0, 0.0, -1.0], dtype=dtype, device=device)
        self.early = bool(early_termination)
        # in the engine's dtype: the GPU forward takes its friction in f32 (GpuLaw keeps the adjoint's f64 copy per slot)
        self.foot = torch.full((n,), lawmap.train_foot_friction if foot_friction is None else float(foot_friction), dtype=dtype,
                               device=device)
        z = lambda *s, dt=dtype: torch.zeros(*s, dtype=dt, device=device)  # noqa: E731
        self.qpos, self.qvel, self.warm = z(n, NQ), z(n, NV), z(n, NV)
        self.t = torch.zeros(n, dtype=torch.long, device=device)
        self.a_prev = z(n, NU)
        self.et_timer = torch.zeros(n, dtype=torch.long, device=device)
        self.half = lawmap.half_range.to(device=device, dtype=dtype)
        self.lo, self.hi = lawmap.lo.to(device=device, dtype=dtype), lawmap.hi.to(device=device, dtype=dtype)
        self.frames = None

    # -- reference at frames f
    def ref(self, f):
        tr = self.tr_t
        return (self.m.bpos[f][:, tr], self.m.bquat[f][:, tr], self.m.bvel[f][:, tr], self.m.bang[f][:, tr])

    def reset(self, mask, frames, q_noise=None, qd_noise=None):
        """Worlds under `mask` [n] bool start at the reference state of `frames` [n] (+ joint noise); others are untouched."""
        qp, qv = self.m.state(frames)
        if q_noise is not None:
            qp = torch.cat([qp[:, :7], qp[:, 7:] + q_noise], -1)
        if qd_noise is not None:
            qv = torch.cat([qv[:, :6], qv[:, 6:] + qd_noise], -1)
        mk = mask.view(-1, 1)
        self.qpos = torch.where(mk, qp.to(self.dt), self.qpos)
        self.qvel = torch.where(mk, qv.to(self.dt), self.qvel)
        self.warm = torch.where(mk, torch.zeros_like(self.warm), self.warm)
        self.a_prev = torch.where(mk, torch.zeros_like(self.a_prev), self.a_prev)
        self.t = torch.where(mask, frames, self.t)
        self.et_timer = torch.where(mask, torch.zeros_like(self.et_timer), self.et_timer)
        self.frames = None

    def setpoint(self, a):
        """Residual PD: q_ref(t + 1) + half_range * a, clamped to the joint range."""
        t1 = (self.t + 1).clamp_max(self.m.T - 1)
        return torch.minimum(torch.maximum(self.m.joint_pos[t1].to(self.dt) + self.half * a, self.lo), self.hi)

    def reward(self, fr, f):
        rp, rq, rv, rw = self.ref(f)
        nb3 = 3.0 * len(self.tr)
        e_pos = (fr["xpos"] - rp).square().sum((1, 2)) / nb3
        e_rot = quat_axis_angle(qmul(fr["xquat"], qconj(rq))).square().sum((1, 2)) / nb3
        e_lin = (fr["xvel"] - rv).square().sum((1, 2)) / nb3
        e_ang = (fr["xangvel"] - rw).square().sum((1, 2)) / nb3
        E = REW_W["pos"] * e_pos + REW_W["rot"] * e_rot + REW_W["lin"] * e_lin + REW_W["ang"] * e_ang
        return (1.0 / (1.0 + E)).clamp_min(1e-6), dict(e_pos=e_pos, e_rot=e_rot, e_lin=e_lin, e_ang=e_ang)

    def fails(self, fr, f):
        """BeyondMimic's G1 terminations at frames f: (anchor height, anchor orientation, end-effector height) masks [n]."""
        rp, rq, _, _ = self.ref(f)
        ia = self.i_anchor
        g = self.g_down.to(fr["xpos"].dtype)
        az = (fr["xpos"][:, ia, 2] - rp[:, ia, 2]).abs() > TERM_ANCHOR_Z
        gs, gr = qrot_inv(fr["xquat"][:, ia], g.expand(self.n, 3)), qrot_inv(rq[:, ia], g.expand(self.n, 3))
        ao = (gr[:, 2] - gs[:, 2]).abs() > TERM_ANCHOR_ORI
        ee = (fr["xpos"][:, self.i_ee_t, 2] - rp[:, self.i_ee_t, 2]).abs().gt(TERM_EE_Z).any(1)
        return az, ao, ee

    def step(self, a, slot=0):
        """One control step under action a [n, 29] (joint order, values only). Returns (obs-ready frames, reward, terminated,
        time_out, info); the state advances to t + 1. Worlds stay where they are: the caller resets under a mask."""
        ctrl = self.lm.ctrl(self.setpoint(a))
        o = self.be.step(slot, self.qpos, self.qvel, self.warm, ctrl.to(self.qpos.dtype), self.foot)
        self.t = (self.t + 1).clamp_max(self.m.T - 1)
        fr = {k: o[k] for k in ("xpos", "xquat", "xvel", "xangvel")}
        r, terms = self.reward(fr, self.t)
        az, ao, ee = self.fails(fr, self.t)
        term = az | ao | ee
        if self.early:
            self.et_timer = torch.where(r < ET_REWARD, self.et_timer + 1, torch.zeros_like(self.et_timer))
            term = term | (self.et_timer >= ET_STEPS)
        time_out = self.t >= self.m.T - 1
        nonfinite = ~torch.isfinite(o["qpos"]).all(1) | ~torch.isfinite(o["qvel"]).all(1)
        # copies, not the backend's slot buffers: a state that aliased them would be the next step's input AND output buffer
        self.qpos, self.qvel, self.warm = o["qpos"].clone(), o["qvel"].clone(), o["warm"].clone()
        self.a_prev = a
        self.frames = fr
        return fr, r, term | nonfinite, time_out, dict(anchor_z=az, anchor_ori=ao, ee_z=ee, nonfinite=nonfinite, **terms)

    def observe(self):
        fr = self.frames if self.frames is not None else self.be.frames(self.qpos, self.qvel)
        t1 = (self.t + 1).clamp_max(self.m.T - 1)
        return obs_phc(self.lm, self.tr, fr["xpos"], fr["xquat"], fr["xvel"], fr["xangvel"], self.qpos, self.qvel, self.a_prev,
                       self.ref(t1))
