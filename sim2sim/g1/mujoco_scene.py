"""The MuJoCo side of the G1 transfer check: mjlab's own G1 tracking scene, stepped by stock MuJoCo on the CPU.

The scene is mjlab 8bb2bc9e's `unitree_g1_flat_tracking_env_cfg(play=True)` compiled by mjlab's `Scene` with the env's MujocoCfg applied
(5 ms, implicitfast, Newton 10 / 20 iterations, pyramidal cone): the scene the shipped G1 law (diffneusim's
models/derived/unitree_g1_soft_law.json) was exported from. Its PD position servos are asserted equal to the shipped G1 body's
(diffneusim models/unitree_g1.dnmodel) gains, default pose and effort limits, actuator by actuator. MjSim keeps one MjData per world and
takes and returns states in the engine's layout (q [36, N]: root position, quaternion w x y z, 29 joints; qd [35, N]: body angular,
body linear, joints). MjSim is the paper's MuJoCo evaluator's, unchanged."""
import re

import mujoco
import numpy as np
import torch
from mjlab.scene import Scene
from mjlab.tasks.tracking.config.g1.env_cfgs import unitree_g1_flat_tracking_env_cfg

from diffneusim.model import body_path, read_model
from diffneusim_experiments.rl import g1_soft_env as G

G1_MODEL = body_path("UNITREE-G1")
FOOT = re.compile(r"^robot/(left|right)_foot[1-7]_collision$")
EVAL_FOOT_FRICTION = 1.0


def pd_spec(jm):
    """The PD actuators of the G1 body file as numpy arrays (coordinate / dof indices, gains, effort limits, default pose, action scale)."""
    assert jm.get("actuator_model", {}).get("type") == "pd_position", "the G1 body declares pd_position actuators"
    acts = jm["actuators"]
    assert acts, "actuator_model pd_position with an empty actuators block"

    def col(key, dtype=np.float64):
        return np.array([a[key] for a in acts], dtype=dtype)

    spec = dict(qadr=col("qadr", np.int64), dof=col("dof", np.int64), kp=col("kp"), kd=col("kd"),
                effort=col("effort"), q0=col("q0"), action_scale=col("action_scale"))
    assert np.all(spec["kp"] > 0) and np.all(spec["kd"] >= 0) and np.all(spec["effort"] > 0), "bad PD parameters"
    return spec


def quat_mat(w, x, y, z):
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


class MjSim:
    """G1Sim's interface (path, jm, device, keyframe, control_step) on stock MuJoCo with mjlab's tracking scene."""

    def __init__(self, n_env, foot_friction=EVAL_FOOT_FRICTION):
        cfg = unitree_g1_flat_tracking_env_cfg(play=True)
        m = Scene(cfg.scene, device="cpu").compile()
        cfg.sim.mujoco.apply(m)
        self.m, self.decimation, self.dt = m, int(cfg.decimation), float(m.opt.timestep)
        assert abs(self.decimation * self.dt - G.CONTROL_DT) < 1e-12, (self.decimation, self.dt)
        name = lambda kind, i: mujoco.mj_id2name(m, kind, i) or ""  # noqa: E731
        self.feet = [g for g in range(m.ngeom) if FOOT.match(name(mujoco.mjtObj.mjOBJ_GEOM, g))]
        assert len(self.feet) == 14, len(self.feet)
        self.train_foot_friction = sorted({float(m.geom_friction[g, 0]) for g in self.feet})
        m.geom_friction[self.feet, 0] = foot_friction
        self.foot_friction = foot_friction

        self.path, self.jm, self.device = str(G1_MODEL), read_model(G1_MODEL), "cpu"
        s = pd_spec(self.jm)
        names = [a["joint"] for a in self.jm["actuators"]]
        assert list(s["qadr"]) == list(range(7, 7 + len(names))), "engine q[7 + i] must be actuator i's joint"
        jid = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "robot/" + n) for n in names]
        assert min(jid) >= 0, "a G1 body joint is missing from mjlab's scene"
        free = [j for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE]
        assert len(free) == 1 and m.nq == 7 + len(names) and m.nv == 6 + len(names), (free, m.nq, m.nv)
        self.qf, self.vf = int(m.jnt_qposadr[free[0]]), int(m.jnt_dofadr[free[0]])
        self.qadr = np.array([m.jnt_qposadr[j] for j in jid])
        self.dadr = np.array([m.jnt_dofadr[j] for j in jid])
        by_joint = {int(m.actuator_trnid[i, 0]): i for i in range(m.nu)}
        self.act = np.array([by_joint[j] for j in jid])
        self.q0, self.scale = s["q0"], s["action_scale"]
        # mjlab's PD, default pose and gains are the body file's (the exporter asserts them against mjlab's compiled entity;
        # asserted here again against the scene that is stepped)
        key = m.key("init_state").qpos
        assert np.allclose(key[self.qadr], self.q0, atol=1e-12), "mjlab's default pose differs from the body file's q0"
        assert np.allclose(m.actuator_gainprm[self.act, 0], s["kp"], rtol=1e-12)
        assert np.allclose(m.actuator_biasprm[self.act, 1], -s["kp"], rtol=1e-12)
        assert np.allclose(m.actuator_biasprm[self.act, 2], -s["kd"], rtol=1e-12)
        assert np.allclose(m.actuator_forcerange[self.act], np.stack([-s["effort"], s["effort"]], 1), rtol=1e-12)
        self.data = [mujoco.MjData(m) for _ in range(n_env)]
        self._out = None

    def keyframe(self, n_env, name="knees_bent"):
        k = self.jm["keyframes"][name]
        q = np.zeros(self.m.nq)
        q[:3], q[3:7] = k["root_pos"], k["root_quat"]
        for a in self.jm["actuators"]:
            q[a["qadr"]] = k["joint_pos"][a["joint"]]
        return (torch.tensor(q, dtype=torch.float32).view(-1, 1).repeat(1, n_env).contiguous(),
                torch.zeros(self.m.nv, n_env, dtype=torch.float32))

    def write(self, q, qd):
        """Engine-layout (q [36, N], qd [35, N]; qd = [w_body, v_body, joints]) into the MjData, then mj_forward."""
        q, qd = q.detach().double().numpy(), qd.detach().double().numpy()
        assert q.shape[1] == len(self.data)
        for i, d in enumerate(self.data):
            mujoco.mj_resetData(self.m, d)
            d.qpos[self.qf:self.qf + 7] = q[:7, i]
            d.qpos[self.qadr] = q[7:, i]
            R = quat_mat(*q[3:7, i])
            d.qvel[self.vf:self.vf + 3] = R @ qd[3:6, i]          # MuJoCo free joint: world-frame linear velocity
            d.qvel[self.vf + 3:self.vf + 6] = qd[0:3, i]          # and body-frame angular velocity
            d.qvel[self.dadr] = qd[6:, i]
            mujoco.mj_forward(self.m, d)

    def read(self):
        n = len(self.data)
        q, qd = np.zeros((self.m.nq, n)), np.zeros((self.m.nv, n))
        for i, d in enumerate(self.data):
            q[:7, i] = d.qpos[self.qf:self.qf + 7]
            q[7:, i] = d.qpos[self.qadr]
            R = quat_mat(*q[3:7, i])
            qd[0:3, i] = d.qvel[self.vf + 3:self.vf + 6]
            qd[3:6, i] = R.T @ d.qvel[self.vf:self.vf + 3]
            qd[6:, i] = d.qvel[self.dadr]
        return torch.tensor(q, dtype=torch.float32), torch.tensor(qd, dtype=torch.float32)

    def control_step(self, q, qd, a):
        if self._out is None or q is not self._out[0] or qd is not self._out[1]:
            self.write(q, qd)                                     # a start; afterwards MuJoCo's own state carries on
        ctrl = self.q0 + self.scale * a.detach().double().numpy()
        for i, d in enumerate(self.data):
            d.ctrl[self.act] = ctrl[i]
            mujoco.mj_step(self.m, d, nstep=self.decimation)
        self._out = self.read()
        return self._out

