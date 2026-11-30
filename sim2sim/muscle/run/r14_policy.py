"""R14 policy interface for a MuJoCo replay (sim2sim): the ep1320 EMA actor of imitation_kit/imitation_kit_r14_s2.toml, its 708-entry observation,
its reset, its MimicReward and its evaluation terminations, in plain numpy + torch (CPU). Each formula was read from the training
code (not public); the citations below are file:line in diffneusim_experiments, this repository's package (which carries
the same formulas): rl/imitation.py, rl/nets_shac.py, rl/gpu_fullbody_vec_env.py, train/eval_mimic.py and env/env14.py.

  pol = R14Policy("ck/ep1320_ema.pt")
  tab = load_ref_tables("r14_ref_tables_heldout.npz", "KIT_348_walking_run02_poses")    # G, RP, RV of one clip (training FK)
  q, qd = reset_state(ref_q, ref_qd)                                                   # clip frame 0, limit clamp
  obs = build_obs(q, qd, lce, tab, k=0)                                                # k = control steps since reset
  u = pol.act(obs)                                                                     # excitation [356] in [0, 1]

Charts: q (40) / qd (37) are the ENV ("old") chart of gpu_fullbody_vec_env: qd[0:3] = root angular velocity in the root (body)
frame, qd[3:6] = root linear velocity in the root frame. MuJoCo's free joint qvel is [v_world, w_body] (= the engine's "law"
chart, env/env14.py:29-46); convert with mujoco_to_env / env_to_mujoco. This assumes the MJCF's joint order
equals the jmodel's owned-dof order listed in Q_NAMES / QD_NAMES (check it in the harness).

Run as a script for the self-test:  uv run --with torch,numpy python -I r14_policy.py <ckpt> [<ref_tables.npz>]
"""
from __future__ import annotations

import sys

import numpy as np
import torch
from torch import nn

NQ, NV, NM, NOBS = 40, 37, 356, 708
NSITE, LOOKAHEAD, STRIDE = 17, 5, 20                   # imitation.py:1164 (GoalTrajMimic n_step_lookahead 5, stride 20 frames)
OBS_EPS = 1e-5                                         # nets_shac.py:601  (x - mean) / sqrt(var + 1e-5), no clip

# owned dofs of the 14x jmodel (body qadr / vadr / joint_name in the .jmodel; coupled bodies own no dof)
Q_NAMES = (["root_x", "root_y", "root_z", "root_qw", "root_qx", "root_qy", "root_qz",
            "flex_extension", "lat_bending", "axial_rotation",
            "sternoclavicular_r2_r", "elv_angle_r", "shoulder_rot_r", "elbow_flex_r", "pro_sup_r", "deviation_r", "flexion_r",
            "sternoclavicular_r2_l", "elv_angle_l", "shoulder_rot_l", "elbow_flex_l", "pro_sup_l", "deviation_l", "flexion_l",
            "hip_r_qw", "hip_r_qx", "hip_r_qy", "hip_r_qz", "knee_angle_r", "ankle_angle_r", "subtalar_angle_r", "mtp_angle_r",
            "hip_l_qw", "hip_l_qx", "hip_l_qy", "hip_l_qz", "knee_angle_l", "ankle_angle_l", "subtalar_angle_l", "mtp_angle_l"])
QD_NAMES = (["root_wx_body", "root_wy_body", "root_wz_body", "root_vx_body", "root_vy_body", "root_vz_body"]
            + Q_NAMES[7:24] + ["hip_r_wx", "hip_r_wy", "hip_r_wz"] + Q_NAMES[28:32] + ["hip_l_wx", "hip_l_wy", "hip_l_wz"]
            + Q_NAMES[36:40])
QUAT_BLOCKS = ((3, 4), (24, 4), (32, 4))               # imitation.py:328-338 (free root, ball hips), jmodel body order
Q_SCALAR = np.array([i for i in range(NQ) if not any(s <= i < s + L for s, L in QUAT_BLOCKS)])   # imitation.py:1193 (28 coords)
QD_REST = np.arange(6, NV)                                                                      # imitation.py:1194
HINGE = Q_SCALAR[Q_SCALAR >= 7]                                                                 # eval_mimic.py:94 (25 coords)
# limited joints (qadr, lo, hi) as gpu_fullbody_vec_env._build_joint_limits parses them (:445-469); reset clamps q to them (:514)
LIMITS = ((7, -0.15271631, 0.05672320125), (8, -0.059166661236, 0.059166661236), (9, -0.02382112628379, 0.02382112628379),
          (10, -0.7603639999999999, -0.0), (11, -1.658, 2.269), (12, -1.571, 2.094), (13, 0.0, 2.269), (14, -1.5708, 1.5708),
          (15, -0.174533, 0.436332), (16, -0.785398, 0.785398), (17, -0.7603639999999999, -0.0), (18, -1.658, 2.269),
          (19, -1.571, 2.094), (20, 0.0, 2.269), (21, -1.5708, 1.5708), (22, -0.174533, 0.436332), (23, -0.785398, 0.785398),
          (28, 0.0, 2.0944), (29, -0.698132, 0.523599), (30, -0.349066, 0.349066), (31, -1.050688, 0.523599),
          (36, 0.0, 2.0944), (37, -0.698132, 0.523599), (38, -0.349066, 0.349066), (39, -1.050688, 0.523599))
# the 17 mimic sites (data/reference/musclemimic/myofullbody_mimic_sites.json; pos 0, quat identity: each site IS its body frame).
# body = the jmodel body name; the env takes the LAST body of that name (imitation.py:1180), i.e. the frame after all its joints
# AND any welded frames that follow (index in the jmodel's body list in the third column).
SITES = (("pelvis_mimic", "pelvis", 127), ("upper_body_mimic", "lumbar1", 20), ("head_mimic", "head", 24),
         ("left_shoulder_mimic", "humerus_l", 91), ("left_elbow_mimic", "ulna_l", 92), ("left_hand_mimic", "lunate_l", 95),
         ("right_shoulder_mimic", "humerus_r", 42), ("right_elbow_mimic", "ulna_r", 43), ("right_hand_mimic", "lunate_r", 46),
         ("left_hip_mimic", "femur_l", 144), ("left_knee_mimic", "tibia_l", 149), ("left_ankle_mimic", "talus_l", 150),
         ("left_toes_mimic", "toes_l", 152), ("right_hip_mimic", "femur_r", 130), ("right_knee_mimic", "tibia_r", 135),
         ("right_ankle_mimic", "talus_r", 136), ("right_toes_mimic", "toes_r", 138))
# MimicReward terms (name, weight, exp coefficient): imitation.py:1161-1162; max per-step reward = sum of weights = 1.21 (:1196)
MM_TERMS = (("qpos", 0.1, 10.0), ("qvel", 0.1, 2.0), ("root_pos", 0.1, 10.0), ("root_vel", 0.1, 10.0),
            ("rpos", 0.6, 100.0), ("rquat", 0.01, 10.0), ("rvel_rot", 0.1, 0.1), ("rvel_lin", 0.1, 0.1))
MM_MAX_STEP_REWARD = float(sum(w for _, w, _ in MM_TERMS))
MM_ET = (1.0, 1.0, 1.0)                                # imitation.py:1163 (mean site m, root position m, root angle rad)
TERM_Z, HIGH_Z, UPRIGHT_MIN, QD_MAX = 0.6, 1.4, 0.5, 60.0   # gpu_fullbody_vec_env.py:177-179, :191
A0 = 0.05                                              # gpu_fullbody_vec_env.py:192 (activation at reset, every muscle)


# ----------------------------------------------------------------------------------------------------------------- the actor
class R14Actor(nn.Module):
    """nets_shac.ActorSquashedMLP (:297-349) with units (1024, 1024, 512), SiLU, LayerNorm after EVERY trunk layer
    (_mlp plain_last=False, :123-140): feature_net = [Lin, SiLU, LN] x 3, then the mu head (logstd head kept for loading)."""

    def __init__(self):
        super().__init__()
        dims = [NOBS, 1024, 1024, 512]
        mods = []
        for i in range(3):
            mods += [nn.Linear(dims[i], dims[i + 1]), nn.SiLU(), nn.LayerNorm(dims[i + 1])]
        self.feature_net = nn.Sequential(*mods)
        self.mu = nn.Linear(512, NM)
        self.logstd = nn.Linear(512, NM)

    def forward(self, obs_norm):
        return self.mu(self.feature_net(obs_norm))     # PRE-tanh mean (deterministic: nets_shac.py:346-347)


class R14Policy:
    def __init__(self, ckpt_path, device="cpu"):
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        self.actor = R14Actor()
        self.actor.load_state_dict(ck["actor"])         # eval_mimic.py:78 loads "actor" (== "actor_ema" in an *_ema.pt file)
        self.actor.eval().to(device)
        r = ck["obs_rms"]                               # eval_mimic.py:79-80
        self.mean = r["mean"].float().to(device)
        self.var = r["var"].float().to(device)
        self.device = device
        self.epoch = ck.get("epoch")

    @torch.no_grad()
    def mu(self, obs):
        x = torch.as_tensor(np.asarray(obs, dtype=np.float32), device=self.device)
        squeeze = x.dim() == 1
        x = x.view(-1, NOBS)
        x = (x - self.mean) / torch.sqrt(self.var + OBS_EPS)     # RunningMeanStd.normalize, nets_shac.py:600-604
        m = self.actor(x)
        return (m[0] if squeeze else m).cpu().numpy()

    def act(self, obs):
        """deterministic excitation u in [0, 1]^356: tanh(mu) (eval_mimic.py:100) then gpu_fullbody_vec_env._act_to_excitation
        (:794-797) with A_MAX = 1.0: u = clamp(0.5 (a + 1), 0, 1). Index i drives muscle i of the jmodel's "muscles" list."""
        a = np.tanh(self.mu(obs))
        return np.clip(0.5 * (a + 1.0), 0.0, 1.0).astype(np.float32)


# ------------------------------------------------------------------------------------------------------------- quaternions
def qmul(a, b):
    aw, ax, ay, az = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    bw, bx, by, bz = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    return np.stack([aw * bw - ax * bx - ay * by - az * bz, aw * bx + ax * bw + ay * bz - az * by,
                     aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw], -1)


def qconj(q):
    return np.concatenate([q[..., :1], -q[..., 1:]], -1)


def qrot(q, v):
    """rotate v by unit quaternion q (wxyz), as jmodel_monitor._quat_rotate"""
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    vx, vy, vz = v[..., 0], v[..., 1], v[..., 2]
    return np.stack([(1 - 2 * (y * y + z * z)) * vx + 2 * (x * y - z * w) * vy + 2 * (x * z + y * w) * vz,
                     2 * (x * y + z * w) * vx + (1 - 2 * (x * x + z * z)) * vy + 2 * (y * z - x * w) * vz,
                     2 * (x * z - y * w) * vx + 2 * (y * z + x * w) * vy + (1 - 2 * (x * x + y * y)) * vz], -1)


def qlog(q):
    """rotation vector, shortest arc (imitation._tq_log, :134-138)"""
    q = np.where(q[..., :1] < 0.0, -q, q)
    nv = np.sqrt(np.maximum((q[..., 1:] ** 2).sum(-1, keepdims=True), 1e-24))
    return q[..., 1:] * (2.0 * np.arctan2(nv, q[..., :1]) / nv)


def qangle(a, b):
    """geodesic angle (imitation._tq_angle, :141-147)"""
    w = (a * b).sum(-1)
    c = qmul(qconj(a), b)[..., 1:]
    return 2.0 * np.arctan2(np.sqrt(np.maximum((c ** 2).sum(-1), 1e-24)), np.abs(w))


# ---------------------------------------------------------------------------------------------------------------- the charts
def mujoco_to_env(qpos, qvel):
    """MuJoCo (free joint qvel = [v_world, w_body]) -> env chart (qd[0:3] = w_body, qd[3:6] = R^T v_world); quaternions
    normalised as old_to_law/law_to_old leave them (env14.py:29-46). Assumes the MJCF's dof order equals Q_NAMES / QD_NAMES."""
    q = np.asarray(qpos, dtype=np.float64).copy()
    v = np.asarray(qvel, dtype=np.float64)
    for s, L in QUAT_BLOCKS:
        q[s:s + L] /= np.linalg.norm(q[s:s + L])
    qd = v.copy()
    qd[0:3] = v[3:6]
    qd[3:6] = qrot(qconj(q[3:7]), v[0:3])
    return q, qd


def env_to_mujoco(q, qd):
    q = np.asarray(q, dtype=np.float64).copy()
    qd = np.asarray(qd, dtype=np.float64)
    for s, L in QUAT_BLOCKS:
        q[s:s + L] /= np.linalg.norm(q[s:s + L])
    v = qd.copy()
    v[0:3] = qrot(q[3:7], qd[3:6])
    v[3:6] = qd[0:3]
    return q, v


# ---------------------------------------------------------------------------------------------------------------- the reset
def reset_state(ref_q, ref_qd):
    """eval_mimic.first_frames (:35-50): the clip's frame 0 exactly (ImitationTask._ref_at_frames at wf = 0, :952-964: the
    quaternion blocks renormalised by |q| + 1e-9), no noise (MYOLEG_RSI_NO_NOISE=1, stochastic_init False), then the limit clamp
    (gpu_fullbody_vec_env.py:514). Env chart. The activation starts at A0 = 0.05 for every muscle (:536) and the fibre lengths
    at the reset's equilibrium (8 rounds of the Millard fibre solve at dt 0.002, a = 0.05, seed l_opt)."""
    q = np.asarray(ref_q[0], dtype=np.float64).copy()
    qd = np.asarray(ref_qd[0], dtype=np.float64).copy()
    for s, L in QUAT_BLOCKS:
        q[s:s + L] = q[s:s + L] / (np.linalg.norm(q[s:s + L]) + 1e-9)
    for i, lo, hi in LIMITS:
        q[i] = min(max(q[i], lo), hi)
    return q, qd


# ------------------------------------------------------------------------------------------------------- reference features
def load_ref_tables(path, stem):
    z = np.load(path)
    return {k: z[f"{stem}/{k}"] for k in ("G", "RP", "RV")}


def reference_tables(site_pos, root_pos, root_quat, ref_qd):
    """G, RP, RV from per-frame reference site world positions (T, 17, 3), root body pose and the reference qd (env chart):
    imitation.py:1210-1215. Use it only with an FK that matches the jmodel's (e.g. the MJCF's xpos at ref q); the tables in
    r14_ref_tables_heldout.npz are the training code's own FK of the held-out clips."""
    T = site_pos.shape[0]
    G = (site_pos[:, 1:] - site_pos[:, :1]).reshape(T, 3 * (NSITE - 1))     # world frame, site-major xyz
    RV = np.concatenate([qrot(root_quat, ref_qd[:, 3:6]), ref_qd[:, 0:3]], -1)
    return {"G": G.astype(np.float32), "RP": np.asarray(root_pos, np.float32), "RV": RV.astype(np.float32)}


def goal_obs(tab, k):
    """ImitationTask.mimic_goal_obs (imitation.py:1310-1326) for clip frame k (= round(phase T), the control steps since the
    reset; clamped to [0, T-1]): [G[k] (48), 4 x (RP[g]-RP[k] (3), RV[g]-RV[k] (6), G[g] (48)) with g = min(k + 20 j, T-1),
    j = 1..4, then k / T]  ->  277"""
    G, RP, RV = tab["G"], tab["RP"], tab["RV"]
    T = G.shape[0]
    k = int(min(max(k, 0), T - 1))
    parts = [G[k]]
    for j in range(1, LOOKAHEAD):
        g = min(k + STRIDE * j, T - 1)
        parts += [RP[g] - RP[k], RV[g] - RV[k], G[g]]
    parts.append(np.array([k / T], dtype=np.float32))
    out = np.concatenate(parts).astype(np.float32)
    assert out.shape == (277,), out.shape
    return out


def build_obs(q, qd, lce, tab, k):
    """gpu_fullbody_vec_env._obs (:663-691) in E0's configuration: [q[2:40] (38), qd (37, env chart), lce (356, fibre length in
    metres, jmodel muscle order), goal (277)] -> 708. No yaw removal, no phase clock, no clip conditioning, no mirror."""
    q, qd, lce = (np.asarray(x, dtype=np.float32) for x in (q, qd, lce))
    assert q.shape == (NQ,) and qd.shape == (NV,) and lce.shape == (NM,), (q.shape, qd.shape, lce.shape)
    out = np.concatenate([q[2:], qd, lce, goal_obs(tab, k)])
    assert out.shape == (NOBS,)
    return out


# ------------------------------------------------------------------------------------------------- reward and terminations
def site_quantities(P, Qs, V, W):
    """imitation._mm_sites (:1220-1247) on the 17 site world poses P (17,3), Qs (17,4 wxyz) and world twists V (17,3: linear
    velocity of the site point), W (17,3: angular velocity) -> rpos, rrot, ang, lin, each (16, 3)"""
    q0 = np.repeat(Qs[:1], NSITE - 1, 0)
    qrel = qmul(qconj(q0), Qs[1:])
    rpos = P[1:] - P[:1]
    rrot = qlog(qrel)
    ang = qrot(qconj(qrel), W[1:]) - W[:1]
    lin = qrot(q0, V[:1] - V[1:])                       # MuscleMimic's quirk: R_main, not its transpose (:1222-1223)
    return rpos, rrot, ang, lin


def mimic_reward(q, qd, P, Qs, V, W, ref_q, ref_qd, ref_full, k):
    """MimicReward at the POST-step state against clip frame k (imitation.py:1265-1297) and the three deviation measures
    (:1261). q, qd env chart; P, Qs, V, W the 17 sites (see site_quantities); ref_q / ref_qd the clip arrays (T, 40) / (T, 37);
    ref_full = the per-frame reward tables of the clip (rpos, rrot, ang, lin (T,16,3), root_q (T,4), root_vw (T,3), RP (T,3)).
    Frame k exactly (the env lerps between floor(phase T) and the next frame; control and clip share the 100 Hz clock, so the
    blend weight is 0 or 1 up to float32 round-off)."""
    qr, qdr = ref_q[k], ref_qd[k]
    root_p, root_q = q[0:3], q[3:7] / np.linalg.norm(q[3:7])         # FK of the free body 1: pos = q[0:3], quat = q[3:7]
    e = {}
    e["qpos"] = ((q[Q_SCALAR] - qr[Q_SCALAR]) ** 2).mean() + np.mean([qangle(q[s:s + L], qr[s:s + L]) for s, L in QUAT_BLOCKS])
    qv = np.concatenate([qrot(root_q, qd[3:6]), qd[0:3], qd[QD_REST]])
    qv_ref = np.concatenate([ref_full["root_vw"][k], qdr[0:3], qdr[QD_REST]])
    e["qvel"] = ((qv - qv_ref) ** 2).mean()
    rq = ref_full["root_q"][k] / np.linalg.norm(ref_full["root_q"][k])
    e["root_pos"] = ((root_p - ref_full["RP"][k]) ** 2).mean()
    e["root_vel"] = ((qd[0:6] - qdr[0:6]) ** 2).mean()
    rpos, rrot, ang, lin = site_quantities(P, Qs, V, W)
    d_rpos = rpos - ref_full["rpos"][k]
    e["rpos"] = (d_rpos ** 2).mean()
    e["rquat"] = ((rrot - ref_full["rrot"][k]) ** 2).mean()
    e["rvel_rot"] = ((ang - ref_full["ang"][k]) ** 2).mean()
    e["rvel_lin"] = ((lin - ref_full["lin"][k]) ** 2).mean()
    r = sum(w * np.exp(-c * e[n]) for n, w, c in MM_TERMS)
    dev = (float(np.linalg.norm(d_rpos, axis=1).mean()), float(np.linalg.norm(root_p - ref_full["RP"][k])),
           float(qangle(root_q, rq)))
    return float(r), dev, e


def clip_end_step(T, dt_ctrl=0.01, ref_dt=0.01):
    """the control step after which the env ends a whole clip (imitation.clip_end, :1127-1137): the phase advances
    by float32(dt_ctrl / secs) per step in float32 (advance_phase :1068-1088) and the clip ends once phase T + dt/ref_dt passes
    T - 1 + 1e-3, so float32 round-off ends some clips after T - 2 steps instead of T - 1"""
    f32 = np.float32
    inc, ph, Tf, df, lim = f32(dt_ctrl / float(T * ref_dt)), f32(0.0), f32(T), f32(dt_ctrl / ref_dt), f32(T - 1.0 + 1e-3)
    for j in range(1, T + 2):
        ph = f32(ph + inc)
        if f32(ph * Tf) + df > lim:
            return j
    raise AssertionError(T)


def eval_terminations(q, qd, dev, k, T):
    """per control step, AFTER the reward (eval_mimic.py:102-112, gpu_fullbody_vec_env.py:1057-1082, E0_TERM unset):
    failed = MuscleMimic deviation (this step's reward NOT counted) or a physical end before the clip's end (reward counted);
    clip_end = the step that scored frame T-1 (imitation.clip_end, :1127-1137)."""
    mm_fail = dev[0] > MM_ET[0] or dev[1] > MM_ET[1] or dev[2] > MM_ET[2]
    upright = 1.0 - 2.0 * (q[4] ** 2 + q[5] ** 2)
    phys = (not np.all(np.isfinite(q)) or not np.all(np.isfinite(qd)) or q[2] < TERM_Z or q[2] > HIGH_Z
            or upright < UPRIGHT_MIN or np.abs(qd).max() > QD_MAX)
    clip_end = k >= clip_end_step(T)
    return mm_fail, phys, clip_end


# ------------------------------------------------------------------------------------------------------------- self-test
if __name__ == "__main__":
    if {"-h", "--help"} & set(sys.argv[1:]):   # usage: the docstring
        sys.exit(print(__doc__) or 0)
    ck = sys.argv[1]
    pol = R14Policy(ck)
    print(f"loaded {ck}: epoch {pol.epoch}; obs_rms var min {float(pol.var.min()):.3e} (index {int(pol.var.argmin())})")
    rng = np.random.default_rng(0)
    u0 = pol.act(pol.mean.numpy())                     # the normalised-zero input
    ud = pol.act(pol.mean.numpy() + np.sqrt(pol.var.numpy()) * rng.standard_normal(NOBS).astype(np.float32))
    assert u0.shape == (NM,) and np.all((u0 >= 0) & (u0 <= 1)) and np.all(np.isfinite(ud))
    assert np.array_equal(pol.act(pol.mean.numpy()), u0), "act must be deterministic"
    print(f"act(mean obs): u mean {u0.mean():.4f} min {u0.min():.4f} max {u0.max():.4f}; act(random obs): u mean {ud.mean():.4f}")
    if len(sys.argv) > 2:
        tab = load_ref_tables(sys.argv[2], "KIT_348_walking_run02_poses")
        print("goal_obs(k=0)[:6]", goal_obs(tab, 0)[:6], "phase entries k=0, 428:", goal_obs(tab, 0)[-1], goal_obs(tab, 428)[-1])
