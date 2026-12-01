"""MuscleMimic's two tracking errors (joint angle error, relative site position error) in numpy, as THEIR code computes them.

Source: MuscleMimic's code at its commit 47b653d (loco_mujoco is vendored there). Copied unchanged into the paper's eval/ from the
training repository's scorer (sha256 757b96f3...), except three docstring lines: two named a local folder and a notes file, one carried an internal credit.

* Table 2 path (fullbody/eval.py --evaluate_all, the only path that reports frame coverage, which Table 2 does): the per-step
  numbers come from the reward's diagnostics (musclemimic/core/reward/trajectory_based.py:627-629 and 646-647):
    err_joint_pos_t = sqrt(mean_k (q_sim[k] - q_ref[k])^2) over every qpos index of every joint except the root free joint
                      (mask :249-251; qpos ids from mj_jntid2qposid, loco_mujoco/core/utils/mujoco.py:54-73),
    err_rpos_t      = sqrt(mean_{s,c} (rpos_sim[s,c] - rpos_ref[s,c])^2), rpos[s] = site_xpos[s] - site_xpos[main] in WORLD axes
                      (loco_mujoco/core/utils/math.py:97, 407-426; main = the first of the 17 sites, pelvis_mimic),
  then averaged over every valid step of every clip: musclemimic/algorithms/ppo/runner.py:1306-1313 (per clip, masked mean over
  valid steps) and :1379-1383, 1408-1410 (weighted by episode length = a plain mean over all valid steps); the CPU path,
  musclemimic/runner/eval_utils.py:458-464 and 578-581, is the same plain mean. => pool_mean().
  A valid step is every step up to AND INCLUDING the one whose state ended the episode (runner.py:1249-1257: valid = ~was_completed).
* Training-validation path (MetricsHandler, musclemimic/utils/metrics.py:504 and 510): one RMS over all samples x elements pooled.
  With an equal element count per step that is sqrt(mean_t e_t^2). => pool_rms(). It is NOT what Table 2 printed.

Joint layout (JointLayout): which q entries enter. Their code knows three joint kinds:
  hinge / slide: one scalar each (mj_jntid2qposid returns [qposadr]);
  free: 7 entries; the Table 2 path EXCLUDES the root free joint; MetricsHandler converts a free joint's quaternion to a rotation
        vector and compares componentwise (metrics.py:198-202, 579-591);
  ball: NOT handled specially anywhere. mj_jntid2qposid returns only [qposadr] for a ball joint, i.e. its quaternion's w, so their
        code would compare w alone. MuscleMimic's MyoFullBody has no ball joint (1 free, 112 hinge, 10 slide, checked with their
        mujoco 3.4.0), so the case never arises for them. For our two Ball hips, ball= picks: "rotvec" (MetricsHandler's quaternion
        treatment applied to the ball: 3 rotation-vector components each), "w_only" (their code
        literally), "exclude" (hinges only).
Quaternions are wxyz (MuJoCo's and ours). Rotation vectors follow jax.scipy.spatial.transform.Rotation.from_quat().as_rotvec()
(normalize, flip to w >= 0, angle = 2 atan2(|v|, w), small-angle series below 1e-3 rad).
"""
from dataclasses import dataclass

import numpy as np

BALL_MODES = ("rotvec", "w_only", "exclude")


@dataclass(frozen=True)
class JointLayout:
    """q indices entering the joint error. scalar: hinge / slide coordinates; balls: start of each ball quaternion (wxyz, 4 entries);
    frees: start of each free joint compared as MetricsHandler does (xyz + rotation vector). The Table 2 path uses frees=()."""
    nq: int
    scalar: tuple
    balls: tuple = ()
    frees: tuple = ()

    def __post_init__(self):
        used = list(self.scalar) + [i for b in self.balls for i in range(b, b + 4)] + [i for f in self.frees for i in range(f, f + 7)]
        assert len(used) == len(set(used)), "a q index is listed twice"
        assert all(0 <= i < self.nq for i in used), (used, self.nq)

    def n_elements(self, ball):
        assert ball in BALL_MODES, ball
        nb = {"rotvec": 3, "w_only": 1, "exclude": 0}[ball]
        return len(self.scalar) + nb * len(self.balls) + 6 * len(self.frees)


def layout_root_excluded(nq, root_start, quat_blocks):
    """Table 2's joint set on a model given as (nq, the free root's qpos start, every quaternion block (start, 4)): every q index
    outside the root's 7 and outside the ball quaternions is a scalar; the ball quaternions are the quat blocks other than the root's."""
    blocks = [tuple(b) for b in quat_blocks]
    assert all(L == 4 for _, L in blocks), blocks
    assert (root_start + 3, 4) in blocks, (root_start, blocks)
    balls = tuple(s for s, _ in blocks if s != root_start + 3)
    skip = set(range(root_start, root_start + 7)) | {i for s in balls for i in range(s, s + 4)}
    return JointLayout(nq=nq, scalar=tuple(i for i in range(nq) if i not in skip), balls=balls)


def quat_wxyz_to_rotvec(q):
    """(..., 4) wxyz -> (..., 3), jax.scipy Rotation.from_quat(xyzw).as_rotvec() (jax/_src/scipy/spatial/transform.py:102-104,
    314-322, 442-443)."""
    q = np.asarray(q, dtype=np.float64)
    assert q.shape[-1] == 4, q.shape
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    q = np.where(q[..., :1] < 0.0, -q, q)
    v, w = q[..., 1:], q[..., 0]
    angle = 2.0 * np.arctan2(np.linalg.norm(v, axis=-1), w)
    a2 = angle * angle
    small = 2.0 + a2 / 12.0 + 7.0 * a2 * a2 / 2880.0
    with np.errstate(divide="ignore", invalid="ignore"):
        large = angle / np.sin(angle / 2.0)
    scale = np.where(angle <= 1e-3, small, large)
    return scale[..., None] * v


def joint_diff(q_sim, q_ref, layout, ball="rotvec"):
    """(..., nq) x2 -> (..., K): the per-element differences the joint error squares (K = layout.n_elements(ball))."""
    assert ball in BALL_MODES, ball
    a = np.asarray(q_sim, dtype=np.float64)
    b = np.asarray(q_ref, dtype=np.float64)
    assert a.shape == b.shape and a.shape[-1] == layout.nq, (a.shape, b.shape, layout.nq)
    parts = [a[..., list(layout.scalar)] - b[..., list(layout.scalar)]]
    for s in layout.balls:
        if ball == "rotvec":
            parts.append(quat_wxyz_to_rotvec(a[..., s:s + 4]) - quat_wxyz_to_rotvec(b[..., s:s + 4]))
        elif ball == "w_only":
            parts.append(a[..., s:s + 1] - b[..., s:s + 1])
    for f in layout.frees:
        parts.append(a[..., f:f + 3] - b[..., f:f + 3])
        parts.append(quat_wxyz_to_rotvec(a[..., f + 3:f + 7]) - quat_wxyz_to_rotvec(b[..., f + 3:f + 7]))
    d = np.concatenate(parts, axis=-1)
    assert d.shape[-1] == layout.n_elements(ball), (d.shape, layout.n_elements(ball))
    return d


def err_joint_pos(q_sim, q_ref, layout, ball="rotvec"):
    """per-step joint angle error (..., nq) -> (...): sqrt(mean over the layout's elements of the squared difference)
    (trajectory_based.py:628-629). Units: rad for hinges and rotation vectors, m for slides (their MyoFullBody has 10 slides)."""
    d = joint_diff(q_sim, q_ref, layout, ball)
    return np.sqrt(np.mean(d * d, axis=-1))


def rel_site_pos(site_xpos):
    """(..., S, 3) world site positions, the main site first -> (..., S - 1, 3) = site[1:] - site[0], WORLD axes, no rotation
    (calculate_relative_site_quantities, loco_mujoco/core/utils/math.py:407-426 with calc_rel_positions :97)."""
    p = np.asarray(site_xpos, dtype=np.float64)
    assert p.shape[-1] == 3 and p.shape[-2] >= 2, p.shape
    return p[..., 1:, :] - p[..., :1, :]


def err_rpos(rel_sim, rel_ref):
    """per-step relative site position error (..., S - 1, 3) x2 -> (...): sqrt(mean over sites and xyz of the squared difference)
    (trajectory_based.py:647)."""
    a = np.asarray(rel_sim, dtype=np.float64)
    b = np.asarray(rel_ref, dtype=np.float64)
    assert a.shape == b.shape and a.shape[-1] == 3, (a.shape, b.shape)
    d = a - b
    return np.sqrt(np.mean(d * d, axis=(-2, -1)))


def clip_mean(e):
    """one clip's value, Table 2 form: the mean of its per-step errors over its valid steps (runner.py:1311-1313)"""
    e = np.asarray(e, dtype=np.float64)
    assert e.ndim == 1 and e.size > 0, e.shape
    return float(e.mean())


def clip_rms(e):
    """one clip's value, MetricsHandler form: sqrt(mean of the squared per-step errors)"""
    e = np.asarray(e, dtype=np.float64)
    assert e.ndim == 1 and e.size > 0, e.shape
    return float(np.sqrt(np.mean(e * e)))


def pool_mean(per_clip):
    """Table 2's pooled number: the mean of the per-step errors over every valid step of every clip (runner.py:1379-1410: per-clip
    means weighted by episode length; eval_utils.py:578-581: sum over steps / count)"""
    e = np.concatenate([np.asarray(x, dtype=np.float64).ravel() for x in per_clip])
    assert e.size > 0
    return float(e.mean())


def pool_rms(per_clip):
    """MetricsHandler's pooled number (metrics.py:504 / 510) when every step has the same element count: sqrt(mean_t e_t^2)"""
    e = np.concatenate([np.asarray(x, dtype=np.float64).ravel() for x in per_clip])
    assert e.size > 0
    return float(np.sqrt(np.mean(e * e)))
