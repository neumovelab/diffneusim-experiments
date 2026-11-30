"""Load and step the R14 MJCF (export/build_mjcf.py -> build/) the way DiffNeuSim's engine stepped the body.

What MJCF cannot hold is done here:
  - body/dof invweight0 of the reduced (exactly coupled) model, overwritten after loading
  - the hip ball range law (exponential spring + gated damper on Z-X'-Y'' angles), written to qfrc_applied before each
    step: the law evaluates passive forces at the start of the explicit Euler step, as MuJoCo's Euler does
  - the knee-driven via-point carriers, re-projected onto their quartic after every step
DiffNeuSim's activation step (MuJoCo's muscle dynamics with smoothing width 0.1, the fibre solved with the next activation)
is mujoco-neumove's own <millard2012 tausmooth="0.1" actearly="true">.
Charts: q40 / v37 below are the LAW chart (= MuJoCo's free-joint convention, qvel root = [v_world, w_body]); the env's
"old" chart differs only in the root velocity block (r14_policy.mujoco_to_env / env_to_mujoco).
"""
import json
import math
import pathlib

import mujoco
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
BUILD = HERE.parent / "build"
TAU_SMOOTH = 0.1
A0 = 0.05
DT = 0.002


def _limexp(x, a, w):
    u = x / w
    return a * math.exp(u) if u <= 12.0 else a * math.exp(12.0) * (1.0 + (u - 12.0))


def _srelu_d(x, b):
    return 0.5 * (1.0 + x / math.sqrt(x * x + b * b))


def ball_rom_tau(r, q, om):
    """the hip ball range law: exponential spring and gated damper on the Z-X'-Y'' angles, as a generalized force"""
    w, x, y, z = q / np.linalg.norm(q)
    R01 = 2 * (x * y - w * z); R11 = 1 - 2 * (x * x + z * z); R20 = 2 * (x * z - w * y)
    R21 = 2 * (y * z + w * x); R22 = 1 - 2 * (x * x + y * y)
    th = (math.atan2(-R01, R11), math.atan2(R21, math.sqrt(R01 * R01 + R11 * R11)), math.atan2(-R20, R22))
    sa, ca, sr, cr = math.sin(th[1]), math.cos(th[1]), math.sin(th[2]), math.cos(th[2])
    E = np.array([[-sr / ca, 0.0, cr / ca], [cr, 0.0, sr], [sa * sr / ca, 1.0, -sa * cr / ca]])
    thd = E @ om
    sk = np.zeros(3)
    for k in range(3):
        lo, hi = r["range"][k]
        dlo, dhi = lo - th[k], th[k] - hi
        spring = _limexp(dlo, r["exp_a"], r["exp_w"]) - _limexp(dhi, r["exp_a"], r["exp_w"])
        sk[k] = spring - r["d_lim"][k] * thd[k] * (_srelu_d(dlo, r["beta"]) + _srelu_d(dhi, r["beta"]))
    return E.T @ sk


class R14:
    def __init__(self, xml=BUILD / "r14_mjcf.xml", meta=BUILD / "r14_meta.json"):
        self.m = mujoco.MjModel.from_xml_path(str(xml))
        self.d = mujoco.MjData(self.m)
        self.meta = json.loads(pathlib.Path(meta).read_text())
        m, mt = self.m, self.meta
        jid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)  # noqa: E731
        bid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n)  # noqa: E731
        # --- invweight0 of the reduced model, by name (the carriers keep MuJoCo's own values)
        lawdof = 0
        for e in mt["law_joints"]:
            b = bid(e["body_name"])
            assert b >= 0, e
            m.body_invweight0[b] = mt["body_invweight0"][e["body"]]
            j = jid(e["joint"])
            n = {"free": 6, "ball": 3}.get(e["type"], 1)
            m.dof_invweight0[m.jnt_dofadr[j]:m.jnt_dofadr[j] + n] = mt["dof_invweight0_law_mj"][lawdof:lawdof + n]
            lawdof += n
        assert lawdof == 74
        # --- q40 <-> qpos maps
        self.q_of = []   # per q40 index block: (qpos adr, n) for independent joints in law q order
        self.dep = []    # (qpos adr, dof adr, coef, master q40 index, master v37 index)
        q40, v37 = 0, 0
        law_v = {}
        for e in mt["law_joints"]:
            j = jid(e["joint"])
            n_q = {"free": 7, "ball": 4}.get(e["type"], 1)
            n_v = {"free": 6, "ball": 3}.get(e["type"], 1)
            cpl = [c for c in mt["couplings"] if c["joint1"] == e["joint"]]
            if cpl:
                continue
            self.q_of.append((q40, int(m.jnt_qposadr[j]), n_q, v37, int(m.jnt_dofadr[j]), n_v, e["joint"]))
            law_v[e["joint"]] = (q40, v37)
            q40 += n_q
            v37 += n_v
        assert (q40, v37) == (40, 37), (q40, v37)
        for c in mt["couplings"]:
            pc = c["polycoef"]
            assert pc[0] == 0.0 and pc[2:] == [0.0, 0.0, 0.0], c
            j1 = jid(c["joint1"])
            mq, mv = law_v[c["joint2"]]
            self.dep.append((int(m.jnt_qposadr[j1]), int(m.jnt_dofadr[j1]), pc[1], mq, mv))
        assert [e[6] for e in self.q_of] == _dedupe(mt["old_chart_q"]), "MJCF joint order differs from the law chart"
        # --- carriers
        self.car = []
        for c in mt["carriers"]:
            k = jid(c["knee"])
            for ax, cf in (("x", c["cx"]), ("y", c["cy"])):
                j = jid(f'{c["name"]}_{ax}')
                self.car.append((int(m.jnt_qposadr[j]), int(m.jnt_dofadr[j]), int(m.jnt_qposadr[k]), int(m.jnt_dofadr[k]),
                                 np.array([0.0] + list(cf))))
        # --- hip range law
        self.rom = []
        for r in mt["ball_rom"]:
            j = jid(r["joint"])
            self.rom.append((int(m.jnt_qposadr[j]), int(m.jnt_dofadr[j]), r))
        # --- muscles
        self.nm = m.nu
        self.lopt = np.array([e["optlength"] for e in mt["muscles"]])
        self.rigid = np.array([e["rigid"] for e in mt["muscles"]], dtype=bool)
        assert np.all(m.actuator_actnum == 2)
        self.fadr = m.actuator_actadr.copy()        # fiber = l_ce / l_opt - 1
        self.aadr = m.actuator_actadr + 1           # activation
        # <millard2012 tausmooth> (gainprm[9]) runs DiffNeuSim's activation; actearly solves the fibre with the next activation
        assert np.all(m.actuator_actearly == 1), "the fibre must use the next activation (actearly)"
        assert np.all(m.actuator_gainprm[:, 9] == TAU_SMOOTH), "needs mujoco-neumove's <millard2012 tausmooth>"
        self.ta = m.actuator_dynprm[:, 0].copy()
        self.td = m.actuator_dynprm[:, 1].copy()
        self.site_ids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, n) for n in mt["mimic_sites"]]
        self.nsub = mt["nsub"]

    # ----------------------------------------------------------------- state maps
    def set_q40(self, q40, v37=None):
        d = self.d
        q40 = np.asarray(q40, dtype=np.float64)
        v37 = np.zeros(37) if v37 is None else np.asarray(v37, dtype=np.float64)
        for qi, qa, nq, vi, va, nv, _ in self.q_of:
            d.qpos[qa:qa + nq] = q40[qi:qi + nq]
            d.qvel[va:va + nv] = v37[vi:vi + nv]
        for qa, va, coef, mq, mv in self.dep:
            d.qpos[qa] = coef * q40[mq]
            d.qvel[va] = coef * v37[mv]
        self.project_carriers()

    def get_q40(self):
        d = self.d
        q40, v37 = np.zeros(40), np.zeros(37)
        for qi, qa, nq, vi, va, nv, _ in self.q_of:
            q40[qi:qi + nq] = d.qpos[qa:qa + nq]
            v37[vi:vi + nv] = d.qvel[va:va + nv]
        return q40, v37

    def project_carriers(self):
        d = self.d
        for qa, va, ka, kv, c in self.car:
            th, thd = d.qpos[ka], d.qvel[kv]
            d.qpos[qa] = c[1] * th + c[2] * th ** 2 + c[3] * th ** 3 + c[4] * th ** 4
            d.qvel[va] = (c[1] + 2 * c[2] * th + 3 * c[3] * th ** 2 + 4 * c[4] * th ** 3) * thd

    def coupling_residual(self):
        d = self.d
        q40, _ = self.get_q40()
        return max(abs(d.qpos[qa] - coef * q40[mq]) for qa, _, coef, mq, _ in self.dep)

    # ----------------------------------------------------------------- muscles
    def lce(self):
        return (self.d.act[self.fadr] + 1.0) * self.lopt

    def activation(self):
        return self.d.act[self.aadr].copy()

    def reset_muscles(self, rounds=8, a0=A0):
        """the run's reset: a = a0, l_ce seeded at l_opt, then `rounds` fibre solves at DT with a held
        and l_ce,prev <- l_ce each round, the pose fixed"""
        d, m = self.d, self.m
        d.act[self.aadr] = a0
        d.act[self.fadr] = 0.0
        d.ctrl[:] = a0                  # activation rate 0, so actearly's next activation is a0
        for _ in range(rounds):
            mujoco.mj_forward(m, d)
            d.act[self.fadr] += DT * d.act_dot[self.fadr]
        mujoco.mj_forward(m, d)

    # ----------------------------------------------------------------- stepping
    def substep(self, u):
        """one 2 ms physics step with excitation u, as Engine14's substep: activation first, fibre with the new activation,
        muscle and passive forces at q_k, then the explicit Euler step"""
        d, m = self.d, self.m
        d.ctrl[:] = u
        d.qfrc_applied[:] = 0.0
        for qa, va, r in self.rom:
            d.qfrc_applied[va:va + 3] = ball_rom_tau(r, d.qpos[qa:qa + 4], d.qvel[va:va + 3])
        mujoco.mj_step(m, d)
        self.project_carriers()

    def control_step(self, u):
        for _ in range(self.nsub):
            self.substep(u)


def _dedupe(seq):
    out = []
    for x in seq:
        if not out or out[-1] != x:
            out.append(x)
    return out
