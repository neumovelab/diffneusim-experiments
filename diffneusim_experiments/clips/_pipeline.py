"""The retarget pipeline's numerics that the MuscleMimic converter runs, copied from the development tree at the commit
that converted the paper's clips (4234b3bc): the body FK and model loader (tools/viz/jplay_io.py), the DOF layout and the
by-body adaptation (python/.../imitation.py), and the smoothing, grounding, MTP floor clearance and velocity steps
(tools/reference/retarget_lafan1_fullbody.py, retarget_myoleg26.py, retarget_fullbody.py, retarget_common.py).

Function bodies are unchanged, so the converter writes the same arrays as the development run (README: Reference clips,
the equality check). What differs from the development tree: the solve body is derived from the shipped body
(convert_musclemimic.solve_body) instead of read from a development model file, and the lift into the 115-DOF storage
layout followed by adapt_reference is done in one step (to_target), with the same arithmetic on every column the
target reads.
"""
import json
import math

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import brentq
from scipy.spatial.transform import Rotation as Rot

# retarget_lafan1_fullbody.py
SMOOTH_SIGMA_S = 1.5 / 120.0
TEMPORAL_W = 0.15
ARM_ELEV_WARM = 0.5
CONTACT_BAND = 0.02
SPINE_JOINTS = ("flex_extension", "lat_bending", "axial_rotation")
LEG_JOINTS = {s: (f"hip_flexion_{s}", f"hip_adduction_{s}", f"hip_rotation_{s}", f"knee_angle_{s}",
                  f"ankle_angle_{s}") for s in ("r", "l")}
ARM_JOINTS = {s: (f"sternoclavicular_r2_{s}", f"elv_angle_{s}", f"shoulder_rot_{s}", f"elbow_flex_{s}")
              for s in ("r", "l")}
HELD_JOINTS = [f"{j}_{s}" for s in ("r", "l") for j in ("pro_sup", "deviation", "flexion", "mtp_angle")]
BOUND_MARGIN = 1e-3
# retarget_fullbody.py: FULLBODY_GROUND_SOFTMIN_BETA's default (the development runs left it unset)
GROUND_SOFTMIN_BETA = 400.0
# imitation.py
_JOINT_WIDTH = {"free": (7, 6), "freejoint": (7, 6), "ball": (4, 3), "revolute": (1, 1),
                "hinge": (1, 1), "slide": (1, 1), "fixed": (0, 0)}


# ------------------------------------------------------------------------------------------- jplay_io.py
def load_jmodel(path):
    """Parse a body file (JSON with // and /* */ comments) into a dict."""
    text = open(path, "r").read()
    out = []
    i = 0
    in_string = False
    escaped = False
    while i < len(text):
        c = text[i]
        n = text[i + 1] if i + 1 < len(text) else ""
        if in_string:
            out.append(c)
            if escaped:
                escaped = False
            elif c == "\\":
                escaped = True
            elif c == '"':
                in_string = False
            i += 1
        elif c == '"':
            in_string = True
            out.append(c)
            i += 1
        elif c == "/" and n == "/":
            i += 2
            while i < len(text) and text[i] not in "\r\n":
                i += 1
        elif c == "/" and n == "*":
            end = text.find("*/", i + 2)
            assert end >= 0
            i = end + 2
        else:
            out.append(c)
            i += 1
    assert not in_string
    return json.loads("".join(out))


def quat_mul(a, b):
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.array([
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ], dtype=np.float64)


def quat_axis_angle(axis, angle):
    axis = np.asarray(axis, dtype=np.float64)
    n = np.linalg.norm(axis)
    assert n > 0
    axis = axis / n
    s = math.sin(0.5 * float(angle))
    return np.array([math.cos(0.5 * float(angle)), axis[0] * s, axis[1] * s, axis[2] * s], dtype=np.float64)


def quat_rotate(q, v):
    w, x, y, z = q
    u = np.array([x, y, z], dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    return v + 2.0 * w * np.cross(u, v) + 2.0 * np.cross(u, np.cross(u, v))


def normalize_quat(q):
    q = np.asarray(q, dtype=np.float64)
    return q / np.linalg.norm(q)


def fk_closure(jm, want):
    """Ancestor closure of `want`, ascending (body order is topological)."""
    bodies = jm["bodies"]
    need = set()
    for b in want:
        i = int(b)
        while i >= 0:
            need.add(i)
            i = int(bodies[i]["parent"])
    return sorted(need)


def fk_poses(jm, q, subset=None):
    """World poses (n_body, 7) = [pos(3), quat(4)] per body; with `subset` (an fk_closure list) only those bodies,
    the rest NaN."""
    bodies = jm["bodies"]
    poses = (np.zeros((len(bodies), 7), dtype=np.float64) if subset is None
             else np.full((len(bodies), 7), np.nan, dtype=np.float64))
    rc = jm.get("render_couplings", {})
    v2q = {int(b["vadr"]): int(b["qadr"]) for b in bodies if b.get("vadr") is not None and b.get("qadr") is not None}
    for i in (range(len(bodies)) if subset is None else subset):
        body = bodies[i]
        parent = int(body["parent"])
        if parent >= 0:
            pp = poses[parent, :3]
            pq = poses[parent, 3:7]
        else:
            pp = np.zeros(3, dtype=np.float64)
            pq = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        rcpl = rc.get(str(i))
        if rcpl is not None:
            base_p = pp + quat_rotate(pq, np.asarray(rcpl["pos"], dtype=np.float64))
            base_q = normalize_quat(quat_mul(pq, normalize_quat(rcpl["quat"])))
            coef = np.asarray(rcpl["coef"], dtype=np.float64)
            theta = float(q[v2q.get(int(rcpl["cdof"]), int(rcpl["cdof"]))])
            qc = float((coef * theta ** np.arange(coef.shape[0])).sum())
            axis = np.asarray(rcpl["axis"], dtype=np.float64)
            if rcpl["joint"] in ("revolute", "hinge"):
                poses[i, :3] = base_p
                poses[i, 3:7] = normalize_quat(quat_mul(base_q, quat_axis_angle(axis, qc)))
            elif rcpl["joint"] in ("slide", "prismatic"):
                poses[i, :3] = base_p + quat_rotate(base_q, axis * qc)
                poses[i, 3:7] = base_q
            else:
                raise AssertionError(f"render_coupling joint {rcpl['joint']}")
            continue
        cp = body.get("coupled")
        if cp is not None:
            local_p = np.asarray(body["pos"], dtype=np.float64)
            local_q = normalize_quat(body["quat"])
            base_p = pp + quat_rotate(pq, local_p)
            base_q = normalize_quat(quat_mul(pq, local_q))
            coef = np.asarray(cp["coef"], dtype=np.float64)
            theta = float(q[int(cp["master_qadr"])])
            qc = float((coef * theta ** np.arange(coef.shape[0])).sum())
            axis = np.asarray(body["axis"], dtype=np.float64)
            if body["joint"] in ("revolute", "hinge"):
                poses[i, :3] = base_p
                poses[i, 3:7] = normalize_quat(quat_mul(base_q, quat_axis_angle(axis, qc)))
            elif body["joint"] in ("slide", "prismatic"):
                poses[i, :3] = base_p + quat_rotate(base_q, axis * qc)
                poses[i, 3:7] = base_q
            else:
                raise AssertionError(f"coupled joint {body['joint']}")
            continue
        local_p = np.asarray(body["pos"], dtype=np.float64)
        local_q = normalize_quat(body["quat"])
        base_p = pp + quat_rotate(pq, local_p)
        base_q = normalize_quat(quat_mul(pq, local_q))
        qa = int(body["qadr"])
        assert "joints" not in body, "compound joints do not occur in the full-body models"
        joint = body["joint"]
        if joint == "fixed":
            out_p, out_q = base_p, base_q
        elif joint == "free":
            out_p = base_p + quat_rotate(base_q, q[qa:qa + 3].astype(np.float64))
            out_q = normalize_quat(quat_mul(base_q, q[qa + 3:qa + 7]))
        elif joint == "ball":
            out_p = base_p
            out_q = normalize_quat(quat_mul(base_q, q[qa:qa + 4]))
        elif joint in ("revolute", "hinge"):
            out_p = base_p
            out_q = normalize_quat(quat_mul(base_q, quat_axis_angle(body["axis"], q[qa])))
        elif joint in ("slide", "prismatic"):
            out_p = base_p + quat_rotate(base_q, np.asarray(body["axis"], dtype=np.float64) * q[qa])
            out_q = base_q
        else:
            raise AssertionError(f"unknown joint {joint}")
        poses[i, :3] = out_p
        poses[i, 3:7] = out_q
    return poses


# ------------------------------------------------------------------------------------------- imitation.py
def _owned_dof_layout(jm):
    """[(body_idx, qadr, vadr, wq, wv)] for owned (non-fixed, non-coupled) bodies + running (nq, nv)."""
    q = v = 0
    out = []
    for i, b in enumerate(jm["bodies"]):
        if "coupled" in b:
            continue
        assert not b.get("joints"), "compound joints do not occur in the full-body models"
        if b.get("joint", "fixed") != "fixed":
            wq, wv = _JOINT_WIDTH[b["joint"]]
        else:
            continue
        out.append((i, q, v, wq, wv))
        q += wq
        v += wv
    return out, q, v


def _qmul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def _axis_angle_quat(axis, ang):
    axis = np.asarray(axis, float)
    n = np.linalg.norm(axis)
    if n < 1e-12:
        return np.array([1.0, 0.0, 0.0, 0.0])
    axis = axis / n
    return np.concatenate([[np.cos(ang / 2.0)], np.sin(ang / 2.0) * axis])


def _coincident_revolute_stack(jm, head):
    """[head, followers...]: the coincident (pos ~ 0) revolute chain a Ball joint replaced."""
    B = jm["bodies"]
    ch = {}
    for i, b in enumerate(B):
        ch.setdefault(b.get("parent", -1), []).append(i)
    chain = [head]
    while True:
        kids = [c for c in ch.get(chain[-1], []) if B[c].get("joint") == "revolute" and "coupled" not in B[c]
                and max(abs(float(x)) for x in B[c].get("pos", [0, 0, 0])) < 1e-9]
        if len(kids) == 1:
            chain.append(kids[0])
        else:
            break
    return chain


def to_target(q, solve_jm, tjm):
    """The solve-body pose q (T, 38) on the target body (T, 40), BY BODY, as the development pipeline's
    lift_to_base followed by adapt_reference(Q, QD, tjm, dt) computes it: a body both own is copied; a Ball hip is
    composed from the three hinge angles of the split stack; a shoulder-girdle master is re-read from the coupled
    shoulder elevation (theta = (sum_k c_k master^k) / c_1, the round trip through the storage layout's own
    shoulder_elv coordinate). Only q is kept downstream (qd is re-derived from it), so no rate is formed here."""
    S, TB = solve_jm["bodies"], tjm["bodies"]
    assert len(S) == len(TB)
    slay, snq, _ = _owned_dof_layout(solve_jm)
    tlay, tnq, _ = _owned_dof_layout(tjm)
    assert q.shape[1] == snq, (q.shape, snq)
    sown = {i: (qa, wq) for (i, qa, va, wq, wv) in slay}
    T = q.shape[0]
    out_q = np.zeros((T, tnq), dtype=np.float64)
    for (i, qa, va, wq, wv) in tlay:
        if TB[i].get("joint") == "ball" and S[i].get("joint") == "revolute":
            stack = _coincident_revolute_stack(solve_jm, i)
            assert len(stack) == 3 and wq == 4 and wv == 3, (i, len(stack), wq, wv)
            axes = [S[b]["axis"] for b in stack]
            eq = [sown[b][0] for b in stack]
            quat = np.empty((T, 4))
            for t in range(T):
                qq = _axis_angle_quat(axes[0], q[t, eq[0]])
                qq = _qmul(qq, _axis_angle_quat(axes[1], q[t, eq[1]]))
                qq = _qmul(qq, _axis_angle_quat(axes[2], q[t, eq[2]]))
                quat[t] = qq
            out_q[:, qa:qa + 4] = quat
            continue
        deps = [j for j, b in enumerate(TB) if "coupled" in b and int(b["coupled"]["master_qadr"]) == int(TB[i]["qadr"])
                and b.get("joint_name", "").startswith("shoulder_elv")]
        if TB[i].get("joint") == "revolute" and deps:
            assert len(deps) == 1 and (wq, wv) == (1, 1), (i, deps, wq, wv)
            j = deps[0]
            assert S[j].get("coupled") == TB[j]["coupled"] and S[j].get("joint") == "revolute", j
            cp = S[j]["coupled"]
            c = np.asarray(cp["coef"], float)
            th = q[:, int(cp["master_qadr"])]
            elv = sum(c[k] * th ** k for k in range(len(c)))      # lift_to_base: the coupled value
            c1 = [float(v) for v in TB[j]["coupled"]["coef"]]
            assert c1[0] == 0.0 and all(v == 0.0 for v in c1[2:]) and c1[1] != 0.0, (j, c1)
            out_q[:, qa] = elv / c1[1]                             # adapt_reference: _reread_girdle_source
            continue
        sqa, swq = sown[i]
        assert wq == swq, (i, wq, swq)
        out_q[:, qa:qa + wq] = q[:, sqa:sqa + swq]
    return out_q


# ------------------------------------------------------------------------------------------- retarget_myoleg26.py
def _quat_mul_wxyz(a, b):
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.array([
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ], dtype=float)


def _quat_conj_wxyz(q):
    return np.array([q[0], -q[1], -q[2], -q[3]], dtype=float)


def _quat_log_wxyz(q):
    q = np.asarray(q, float)
    q = q / (np.linalg.norm(q) + 1e-12)
    if q[0] < 0.0:
        q = -q
    v = q[1:4]
    s = np.linalg.norm(v)
    if s < 1e-10:
        return 2.0 * v
    return (2.0 * np.arctan2(s, q[0]) / s) * v


# ------------------------------------------------------------------------------------------- retarget_common.py
def unit(v):
    """Unit vector, or v unchanged if it is degenerate."""
    n = np.linalg.norm(v)
    return v / n if n > 1e-9 else v


# ------------------------------------------------------------------------------------------- retarget_lafan1_fullbody.py
class Model:
    """Indices of everything the retarget reads or writes on the solve body, looked up by name and asserted."""

    def __init__(self, jm, qk):
        self.jm = jm
        B = jm["bodies"]
        lay, self.nq, self.nv = _owned_dof_layout(jm)
        assert (self.nq, self.nv) == (38, 37), (self.nq, self.nv)
        self.qadr = {}
        self.body_of = {}
        for i, b in enumerate(B):
            if b.get("joint_name"):
                self.body_of.setdefault(b["joint_name"], i)
        for (i, qa, va, wq, wv) in lay:
            if wq == 1:
                assert qa == va + 1, "every scalar sits one past its vadr (single free base)"
                self.qadr[B[i]["joint_name"]] = qa
        for nm in [*SPINE_JOINTS, *sum(LEG_JOINTS.values(), ()), *sum(ARM_JOINTS.values(), ()), *HELD_JOINTS,
                   "subtalar_angle_r", "subtalar_angle_l"]:
            assert nm in self.qadr, f"{nm} is not an owned scalar joint of the model"
        self.bname = lambda n: next(i for i, b in enumerate(B) if b["name"] == n)
        self.leg = {s: dict(hip=self.body_of[f"hip_flexion_{s}"], knee=self.body_of[f"knee_angle_{s}"],
                            ankle=self.body_of[f"ankle_angle_{s}"], calcn=self.body_of[f"subtalar_angle_{s}"],
                            toe=self.body_of[f"mtp_angle_{s}"]) for s in ("r", "l")}
        self.arm = {s: dict(shoulder=self.body_of[f"shoulder_rot_{s}"], elbow=self.body_of[f"elbow_flex_{s}"],
                            wrist=self.body_of[f"deviation_{s}"]) for s in ("r", "l")}
        self.pelvis = 2
        assert B[1]["joint"] == "free" and B[2]["joint"] == "fixed" and B[2]["parent"] == 1, "free-base layout moved"
        self.thorax = self.bname("thorax")
        for s in ("r", "l"):
            assert B[self.leg[s]["hip"]]["name"] == f"femur_{s}" and B[self.leg[s]["toe"]]["name"] == f"toes_{s}"
            assert B[self.arm[s]["shoulder"]]["name"] == f"humerus_{s}"
            assert B[self.arm[s]["wrist"]]["name"] == f"lunate_{s}"
        self.rng = {n: tuple(float(v) for v in B[self.body_of[n]]["range"]) for n in self.qadr}
        self.elv_coef = {}
        for s in ("r", "l"):
            cp = B[self.body_of[f"shoulder_elv_{s}"]]["coupled"]
            assert int(cp["master_qadr"]) == self.qadr[f"sternoclavicular_r2_{s}"], cp
            c = [float(v) for v in cp["coef"]]
            assert c[0] == 0.0 and all(v == 0.0 for v in c[2:]), c
            self.elv_coef[s] = c[1]
        self.arm_sub = {s: fk_closure(jm, tuple(self.arm[s].values())) for s in ("r", "l")}
        self.spine_sub = fk_closure(jm, (self.thorax,))
        qk = np.array([float(v) for v in qk.split()])
        assert qk.shape == (self.nq,), qk.shape
        self.qk = qk
        q0 = np.zeros(self.nq)
        q0[3] = 1.0
        self.q0 = q0
        P0 = fk_poses(jm, q0)
        bot = foot_sphere_bottoms(jm, P0)
        assert np.ptp(bot) < 2e-3, f"the q=0 foot is not flat: sphere bottoms span {np.ptp(bot)*1000:.2f} mm"


def foot_sphere_bottoms(jm, P, bodies=(137, 138, 151, 152)):
    """World-z of the bottom of every foot contact sphere at poses P."""
    return np.array([P[int(g["body"]), 2] + quat_rotate(P[int(g["body"]), 3:7], np.asarray(g["center"], float))[2]
                     - float(g["radius"]) for g in jm["contact"]["geoms"] if int(g["body"]) in bodies])


def _rot_of(P, b):
    return Rot.from_quat(np.roll(P[b, 3:7], -1)).as_matrix()


def _inside(x, b):
    lo, hi = np.asarray(b[0], float), np.asarray(b[1], float)
    return np.clip(x, lo + BOUND_MARGIN, hi - BOUND_MARGIN)


def mtp_clear_floor(model, q, tol=0.003):
    """After grounding: wherever a foot's toes still reach below the floor (z < -tol), dorsiflex that MTP just
    enough to put the lowest toes sphere on z = 0 (or to the range limit)."""
    jm = model.jm
    q = np.array(q, float)
    out = {}
    for s in ("r", "l"):
        L = model.leg[s]
        col = model.qadr[f"mtp_angle_{s}"]
        lo, hi = model.rng[f"mtp_angle_{s}"]
        toe_g = [g for g in jm["contact"]["geoms"] if int(g["body"]) == L["toe"]]
        sub = fk_closure(jm, (L["toe"],))

        def toe_low(qt, m):
            qq = qt.copy()
            qq[col] = m
            P = fk_poses(jm, qq, subset=sub)
            return min(P[L["toe"], 2] + quat_rotate(P[L["toe"], 3:7], np.asarray(g["center"], float))[2]
                       - float(g["radius"]) for g in toe_g)

        dors = lo if toe_low(model.q0, lo) > toe_low(model.q0, hi) else hi
        n_fix = n_lim = 0
        for t in range(len(q)):
            m0 = q[t, col]
            if toe_low(q[t], m0) >= -tol:
                continue
            n_fix += 1
            if toe_low(q[t], dors) < 0.0:
                q[t, col] = dors
                n_lim += 1
            else:
                a_, b_ = (m0, dors) if dors > m0 else (dors, m0)
                q[t, col] = brentq(lambda x: toe_low(q[t], x), a_, b_, xtol=1e-6)
        out[s] = dict(frames_lifted=n_fix, frames_at_limit=n_lim)
    return q, out


def smooth(q, fps):
    """Gaussian low-pass of every channel at SMOOTH_SIGMA_S (quat block component-wise, then renormalised)."""
    sig = SMOOTH_SIGMA_S * fps
    q = np.array(q, float)
    for c in range(q.shape[1]):
        if not (3 <= c < 7):
            q[:, c] = gaussian_filter1d(q[:, c], sig, mode="nearest")
    blk = gaussian_filter1d(q[:, 3:7], sig, axis=0, mode="nearest")
    q[:, 3:7] = blk / np.linalg.norm(blk, axis=1, keepdims=True)
    return q


def ground_contact(jm, q, contact, beta=GROUND_SOFTMIN_BETA):
    """Plant per frame (a centred soft-min of the foot sphere bottoms) on frames with a foot down, and interpolate the
    offset linearly across each flight gap."""
    Z = np.array([foot_sphere_bottoms(jm, fk_poses(jm, q[t])) for t in range(len(q))])
    hard = Z.min(axis=1)
    soft = -np.log(np.exp(-beta * Z).sum(axis=1)) / beta
    down = contact
    assert down.sum() > 0, "no contact frame at all"
    off_down = soft + float(np.mean((hard - soft)[down]))
    t_all = np.arange(len(q))
    off = np.interp(t_all, t_all[down], off_down[down])
    q = np.array(q, float)
    q[:, 2] -= off
    return q, hard - off


def _body_rate(Q, dt):
    """Body-frame angular velocity of a unit-quaternion trajectory (T, 4), central, one-sided at the ends."""
    T = len(Q)
    w = np.array([_quat_log_wxyz(_quat_mul_wxyz(_quat_conj_wxyz(Q[t]), Q[t + 1])) for t in range(T - 1)]) / dt
    out = np.empty((T, 3))
    out[0], out[-1] = w[0], w[-1]
    out[1:-1] = 0.5 * (w[:-1] + w[1:])
    return out


def q_to_qd(q, dt, jm):
    """qd (T, nv) for model `jm` by central differences over its owned DOF layout, one-sided at the ends."""
    lay, nq, nv = _owned_dof_layout(jm)
    T = len(q)
    assert q.shape[1] == nq, (q.shape, nq)
    qd = np.zeros((T, nv))
    tt = np.arange(T)
    a, b = np.maximum(tt - 1, 0), np.minimum(tt + 1, T - 1)
    for (i, qa, va, wq, wv) in lay:
        if (wq, wv) == (7, 6):
            qd[:, va:va + 3] = _body_rate(q[:, qa + 3:qa + 7], dt)
            R = Rot.from_quat(np.roll(q[:, qa + 3:qa + 7], -1, axis=1)).as_matrix()
            qd[:, va + 3:va + 6] = np.einsum("tji,tj->ti", R, q[b, qa:qa + 3] - q[a, qa:qa + 3]) / ((b - a) * dt)[:, None]
        elif (wq, wv) == (4, 3):
            qd[:, va:va + 3] = _body_rate(q[:, qa:qa + 4], dt)
        else:
            assert (wq, wv) == (1, 1), (i, wq, wv)
            qd[:, va] = np.gradient(q[:, qa], dt)
    assert np.isfinite(qd).all()
    return qd


def check_target(solve_jm, tjm):
    """Assert the target is the solve body with Ball hips, and return its own MTP ranges."""
    B, TB = solve_jm["bodies"], tjm["bodies"]
    assert len(B) == len(TB), (len(B), len(TB))
    _, tnq, tnv = _owned_dof_layout(tjm)
    assert (tnq, tnv) == (40, 37), (tnq, tnv)
    heads = {i for i, b in enumerate(TB) if b.get("joint_name", "").startswith("hip_flexion_")}
    followers = {i for i, b in enumerate(B) if b.get("joint_name", "").startswith(("hip_adduction_", "hip_rotation_"))}
    assert len(heads) == 2 and len(followers) == 4, (heads, followers)
    for i, (x, y) in enumerate(zip(B, TB)):
        assert x["name"] == y["name"] and x["parent"] == y["parent"], (i, x["name"], y["name"])
        for k in ("pos", "quat"):
            assert np.abs(np.asarray(x[k], float) - np.asarray(y[k], float)).max() < 1e-12, (i, x["name"], k)
        if i in heads:
            assert x["joint"] == "revolute" and y["joint"] == "ball", (i, x["joint"], y["joint"])
            continue
        if i in followers:
            assert y["joint"] == "fixed", (i, y["joint"])
            continue
        assert x.get("joint") == y.get("joint") and x.get("coupled") == y.get("coupled"), (i, x["name"])
        if x.get("joint") not in (None, "fixed"):
            assert np.abs(np.asarray(x["axis"], float) - np.asarray(y["axis"], float)).max() < 1e-12, (i, x["name"])
            if not x.get("joint_name", "").startswith("mtp_angle_"):
                assert x.get("range") == y.get("range"), (i, x["name"], x.get("range"), y.get("range"))
    for h in heads:
        rom = TB[h].get("ball_rom")
        stack = [h, h + 1, h + 2]
        assert rom is not None and rom["order"] == "".join("xyz"[int(np.argmax(np.abs(B[k]["axis"])))] for k in stack), rom
        for k, r in zip(stack, rom["range"]):
            ax = np.asarray(B[k]["axis"], float)
            sgn = float(np.sign(ax[int(np.argmax(np.abs(ax)))]))
            lo, hi = (float(v) for v in B[k]["range"])
            want = [lo, hi] if sgn > 0 else [-hi, -lo]
            assert np.allclose(want, [float(v) for v in r], atol=1e-9), (k, B[k]["range"], r)
    strip = lambda gs: [{k: v for k, v in g.items() if k != "render_rgba"} for g in gs]  # noqa: E731
    assert strip(solve_jm["contact"]["geoms"]) == strip(tjm["contact"]["geoms"]), "contact spheres differ"
    return {s: tuple(float(v) for v in TB[next(i for i, b in enumerate(TB) if b.get("joint_name") == f"mtp_angle_{s}")]["range"])
            for s in ("r", "l")}


def check_target_fk(solve_jm, tjm, q38, q40, frames):
    """Max world position / orientation difference, target FK(q40) vs solve FK(q38) (hip heads and their middle
    followers excluded from the orientations: in the split stack they carry partial rotations)."""
    skip = {i for i, b in enumerate(solve_jm["bodies"])
            if b.get("joint_name", "").startswith(("hip_flexion_", "hip_adduction_"))}
    keep = [i for i in range(len(tjm["bodies"])) if i not in skip]
    dp = dq = 0.0
    for t in frames:
        Ps = fk_poses(solve_jm, q38[t])
        Pt = fk_poses(tjm, q40[t])
        dp = max(dp, float(np.abs(Ps[:, :3] - Pt[:, :3]).max()))
        a, b = Ps[keep, 3:], Pt[keep, 3:]
        dq = max(dq, float(np.minimum(np.abs(a - b).max(1), np.abs(a + b).max(1)).max()))
    return dp, dq
