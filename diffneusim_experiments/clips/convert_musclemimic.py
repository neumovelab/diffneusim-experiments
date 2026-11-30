"""MuscleMimic's retargeted motions -> the reference clips the imitation configs read (--refs).

    python -m diffneusim_experiments.clips.convert_musclemimic --source MUSCLEMIMIC_DIR --out CLIP_DIR [--set paper] [--workers N]

INPUT. MuscleMimic's GMR-Fit retargets of AMASS onto MyoFullBody (Hugging Face amathislab/musclemimic-retargeted, gated:
non-commercial research, no redistribution of the data or of files derived from it). --source is the folder holding its
MyoFullBody/gmr/ tree; give --source again for a folder of retargets made locally with MuscleMimic's own pipeline in the
same layout (four of the paper's single clips are not in the release: README, Reference clips). MyoFullBody's model is
read from musclemimic-models 1.0.5 (pip install musclemimic-models==1.0.5), the version that wrote the release.

OUTPUT. One clip per motion key, <out>/<key with / as _>.npz: q (frames x 40) and qd (frames x 37) on the 356-muscle
body's joints, dt 0.01, loop False, and the conversion's provenance. kit_train.txt and kit_test.txt in <out> list the
KIT clips in the order the generalists trained on them, ready for --refs; a single clip is passed as its own path.
The files are AMASS-derived: keep them out of version control and do not share them.

WHAT IT DOES (the development tree's retarget_mmgmr_fullbody.py at the commit that converted the paper's clips,
4234b3bc). The 356-muscle body has every MyoFullBody body under the same name and frame, so most of a pose carries over:
  * the free root, through the pelvis frame (the two root frames differ by a constant rotation);
  * COPIED by joint name, clipped to our ranges: the split hip angles, knee, ankle, subtalar, MTP, pro_sup, wrist;
  * FITTED per frame (scipy least squares), because the two bodies parameterize them differently: the three lumbar
    masters to MyoFullBody's thorax orientation, and per arm the girdle master, elv_angle, shoulder_rot and elbow_flex
    to its humerus orientation and forearm direction;
  * then smoothing, grounding at MyoFullBody's foot contacts, MTP floor clearance, the Ball-hip target and central
    velocities (_pipeline.py).
The fit runs on the body with its hips split into three hinges (solve_body), the parameterization MyoFullBody shares.

EQUALITY. On Linux x86_64 with numpy 2.2.6, scipy 1.15.3 and mujoco 3.10.0 the files are byte-identical to the paper's
(all 1,094 clips its runs read); on other platforms a few float32 values can differ in their last bit (README).
"""
import argparse
import copy
import hashlib
import importlib.resources
import importlib.util
import json
import multiprocessing
import pathlib
import time

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as Rot

from diffneusim_experiments.clips import _pipeline as L

# The body the clips are written for: the 356-muscle body (M356C-SRC / M356R-SRC). Its joints are the same in every
# muscle variant; this file is the one the conversion's checks were run against (README, Reference clips).
BODY_FILE = ("fullbody_contact_spinecoupled_fusedhand_ball_lspine_girdle_osimeq_stickspin_wrapvia_mtp60k25_trunkfix_"
             "calf2_pe_toepair_flsrc_n1.dnmodel")
# kinematics_sha256 of that body (diffneusim 1.0.0 and later), equal to that of the development body the paper's clips
# were converted for: a body whose joints, frames or contact spheres differ is refused.
BODY_KINEMATICS_SHA256 = "12ac3ab8d183f9a4e83028a2907cab71ade1ddc5e9ab21daa21b229472d35a47"
# Provenance written into every clip, as the development run wrote it: the development copy of that body (same joints)
# and its sha256, the pipeline's version and commit. Kept so a converted clip equals the paper's (README: Development
# names in shipped files).
DEV_BODY_NAME = "fullbody_contact_spinecoupled_fusedhand_ball_lspine_girdle_osimeq_stickspin_wrapvia_mtp60k25_trunkfix_calf2_pe_toepair_flsrc"
DEV_BODY_SHA256 = "2d04084e7bb7e44d69903caaad6083ef88cd8ddd06416863c840e11ce0ae5b19"
STAMP = {"retarget_version": 11, "retarget_method": "global_orientation", "retarget_commit": "4234b3bc"}
RETARGET_METHOD = "musclemimic_gmr_copy_fit"
MMGMR_RETARGET_VERSION = 1
LICENSE = ("AMASS + SMPL+H (MPI-IS) via MuscleMimic's GMR retarget (gated, non-commercial research only): "
           "never commit this file or anything derived")
# MyoFullBody of musclemimic-models 1.0.5 (later versions changed the left knee's coupler sign, which this conversion
# deliberately does not reproduce, and are not the model that wrote the release).
MFB_XML_MD5 = "786bc8d81910b70a85c6d555fbac6609"
# The release file whose stored sites define MyoFullBody's 17 mimic sites (bodies and local frames).
SITE_DEF_KEY = "KIT/359/turn_left05_poses"

COPIED = [f"{j}_{s}" for s in ("r", "l") for j in ("hip_flexion", "hip_adduction", "hip_rotation", "knee_angle",
                                                     "ankle_angle", "subtalar_angle", "mtp_angle", "pro_sup", "deviation",
                                                     "flexion")]
FIT_SPINE = L.SPINE_JOINTS
FIT_ARM = {s: (f"sternoclavicular_r2_{s}", f"elv_angle_{s}", f"shoulder_rot_{s}", f"elbow_flex_{s}") for s in ("r", "l")}
SPINE_NEUTRAL_W = 0.02

# The split hip of the solve body: per side the Ball's three hinges in order (flexion z, adduction x, rotation y), their
# axes (the left side's mirrored, signed zeros included) and ranges. The shipped body keeps only the Ball and its range
# of motion; check_target asserts these against it (order, and each range about the unsigned axis).
HIP_STACK = {
    "hip_flexion_r": ([0.0, 0.0, 1.0], [-0.523599, 2.0944]),
    "hip_adduction_r": ([1.0, 0.0, 0.0], [-0.872665, 0.523599]),
    "hip_rotation_r": ([0.0, 1.0, 0.0], [-0.698132, 0.698132]),
    "hip_flexion_l": ([-0.0, -0.0, 1.0], [-0.523599, 2.0944]),
    "hip_adduction_l": ([-1.0, -0.0, -0.0], [-0.872665, 0.523599]),
    "hip_rotation_l": ([-0.0, -1.0, -0.0], [-0.698132, 0.698132]),
}
# The solve body's keyframe: the pose every joint the conversion neither copies nor fits keeps (standing root height).
SOLVE_QK = "0 0 0.92643414 1 0 0 0 0 0 0 -0 0 0 0 0 0 0 -0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0\n"

SETS = ("kit_train", "kit_test", "single")


def _R(q_wxyz):
    return Rot.from_quat(np.roll(np.asarray(q_wxyz, float), -1, axis=-1)).as_matrix()


def _package_file(package, *parts):
    spec = importlib.util.find_spec(package)
    assert spec is not None and spec.submodule_search_locations, f"{package} is not installed"
    p = pathlib.Path(list(spec.submodule_search_locations)[0]).joinpath(*parts)
    assert p.is_file(), p
    return p


def default_body():
    return _package_file("diffneusim", "models", BODY_FILE)


def default_mfb_xml():
    return _package_file("musclemimic_models", "model", "body", "myofullbody.xml")


def kinematics_sha256(jm):
    """sha256 of what the conversion reads from a body: each body's frame, joint and coupling, the contact spheres and
    the render couplings (signed zeros included). Muscles and the rest may change between releases without it."""
    keys = ("name", "parent", "pos", "quat", "joint", "axis", "range", "coupled", "joint_name", "qadr", "vadr", "ball_rom")
    doc = {"bodies": [{k: b.get(k) for k in keys} for b in jm["bodies"]],
           "geoms": [{k: g.get(k) for k in ("body", "center", "radius")} for g in jm["contact"]["geoms"]],
           "render_couplings": jm.get("render_couplings", {})}
    return hashlib.sha256(json.dumps(doc, sort_keys=True).encode()).hexdigest()


def solve_body(tjm):
    """The target body with each Ball hip split back into its three hinges (HIP_STACK): the solve body of the fit."""
    S = copy.deepcopy(tjm)
    B = S["bodies"]
    seen = set()
    for b in B:
        n = b.get("joint_name", "")
        if n in HIP_STACK:
            axis, rng = HIP_STACK[n]
            if n.startswith("hip_flexion_"):
                assert b["joint"] == "ball", (n, b["joint"])
                assert np.abs(np.asarray(b["axis"], float) - np.asarray(axis, float)).max() == 0.0, (n, b["axis"])
                b.pop("ball_rom")
            else:
                assert b["joint"] == "fixed", (n, b["joint"])
            b["joint"] = "revolute"
            b["axis"] = list(axis)
            b["range"] = list(rng)
            seen.add(n)
    assert seen == set(HIP_STACK), seen
    q = v = 0                                    # every body carries the running DOF counter; owned bodies advance it
    for b in B:
        b["qadr"], b["vadr"] = q, v
        if "coupled" not in b and b.get("joint", "fixed") != "fixed":
            wq, wv = L._JOINT_WIDTH[b["joint"]]
            q += wq
            v += wv
    assert (q, v) == (38, 37), (q, v)
    return S


class Mfb:
    """MyoFullBody FK of a GMR qpos sequence (qpos written by joint name, fingers at qpos0), and the 17 mimic sites."""

    def __init__(self, xml, site_def):
        import mujoco
        self.mj = mujoco
        self.m = mujoco.MjModel.from_xml_path(str(xml))
        self.d = mujoco.MjData(self.m)
        self.names = [self.m.body(i).name for i in range(self.m.nbody)]
        self.bid = {n: i for i, n in enumerate(self.names)}
        z = np.load(site_def, allow_pickle=True)
        bn = [str(b) for b in z["body_names"]]
        self.site_names = [str(s) for s in z["site_names"]]
        self.site_body = [bn[i] for i in z["site_bodyid"]]
        self.site_pos = z["site_pos"].astype(float)
        self.site_R = _R(z["site_quat"].astype(float))

    def fk(self, qpos, joint_names, jnt_type):
        mj, m, d = self.mj, self.m, self.d
        widths = {0: 7, 1: 4, 2: 1, 3: 1}
        src, dst, c = [], [], 0
        for n, t in zip(joint_names, jnt_type):
            w = widths[int(t)]
            j = mj.mj_name2id(m, mj.mjtObj.mjOBJ_JOINT, str(n))
            assert j >= 0 and int(m.jnt_type[j]) == int(t), (n, t)
            a = int(m.jnt_qposadr[j])
            src += range(c, c + w)
            dst += range(a, a + w)
            c += w
        assert qpos.shape[1] == c, (qpos.shape, c)
        T = qpos.shape[0]
        P, Rm = np.zeros((T, m.nbody, 3)), np.zeros((T, m.nbody, 3, 3))
        for t in range(T):
            d.qpos[:] = m.qpos0
            d.qpos[dst] = qpos[t, src]
            mj.mj_kinematics(m, d)
            P[t], Rm[t] = d.xpos, d.xmat.reshape(-1, 3, 3)
        return P, Rm

    def sites(self, P, Rm, body_index):
        """(T, 17, 3) world site positions given body poses P/Rm indexed by body_index[name]."""
        out = np.zeros((P.shape[0], len(self.site_names), 3))
        for s, b in enumerate(self.site_body):
            i = body_index[b]
            out[:, s] = P[:, i] + np.einsum("tij,j->ti", Rm[:, i], self.site_pos[s])
        return out


def our_body_index(jm):
    """name -> LAST body with that name: the frame after all of a split stack's joints (= MyoFullBody's single body)."""
    last = {}
    for i, b in enumerate(jm["bodies"]):
        last[b["name"]] = i
    return last


def mmgmr_pose(model, mfb, P, Rm, src_q, src_names, last):
    """Per-frame copy + fit -> q (T, 38) on the solve body."""
    jm, qa = model.jm, model.qadr
    T = P.shape[0]
    col = {}
    c = 0
    for n, t in zip(src_names[0], src_names[1]):
        w = {0: 7, 1: 4, 2: 1, 3: 1}[int(t)]
        col[str(n)] = c
        c += w
    q = np.tile(model.qk, (T, 1)).astype(float)
    for n in COPIED:
        lo, hi = model.rng[n]
        v = src_q[:, col[n]].astype(float)
        q[:, qa[n]] = np.clip(v, lo, hi)
    # root: our pelvis frame = MyoFullBody's pelvis frame (our pelvis is rigid on the free base)
    qi = model.q0.copy()
    pi = L.fk_poses(jm, qi)
    R_loc, p_loc = _R(pi[last["pelvis"], 3:7]), pi[last["pelvis"], :3]
    ip = mfb.bid["pelvis"]
    prev = None
    for t in range(T):
        R_root = Rm[t, ip] @ R_loc.T
        qf = np.roll(Rot.from_matrix(R_root).as_quat(), 1)
        if prev is not None and qf @ prev < 0.0:
            qf = -qf
        prev = qf
        q[t, 3:7] = qf
        q[t, 0:3] = P[t, ip] - R_root @ p_loc
    sp_cols = [qa[n] for n in FIT_SPINE]
    sp_b = ([model.rng[n][0] for n in FIT_SPINE], [model.rng[n][1] for n in FIT_SPINE])
    arm_cols = {s: [qa[n] for n in FIT_ARM[s]] for s in ("r", "l")}
    arm_b = {s: ([model.rng[n][0] for n in FIT_ARM[s]], [model.rng[n][1] for n in FIT_ARM[s]]) for s in ("r", "l")}
    x_sp = np.zeros(3)
    x_arm = {s: np.array([L.ARM_ELEV_WARM / model.elv_coef[s], 0.0, 0.0, 0.3]) for s in ("r", "l")}
    ith, ih = mfb.bid["thorax"], {s: mfb.bid[f"humerus_{s}"] for s in "rl"}
    iu, il = {s: mfb.bid[f"ulna_{s}"] for s in "rl"}, {s: mfb.bid[f"lunate_{s}"] for s in "rl"}
    for t in range(T):
        qt = q[t]
        Rth = Rm[t, ith]
        xp = x_sp.copy()

        def r_sp(x):
            qq = qt.copy()
            qq[sp_cols] = x
            Pq = L.fk_poses(jm, qq, subset=model.spine_sub)
            e = Rot.from_matrix(L._rot_of(Pq, model.thorax).T @ Rth).as_rotvec()
            return np.concatenate([e, SPINE_NEUTRAL_W * x, L.TEMPORAL_W * (x - xp)])
        sol = least_squares(r_sp, L._inside(xp, sp_b), bounds=sp_b, method="trf", max_nfev=80)
        x_sp = sol.x
        qt[sp_cols] = sol.x
        for s in ("r", "l"):
            Am = model.arm[s]
            cols = arm_cols[s]
            Rh = Rm[t, ih[s]]
            fore = L.unit(P[t, il[s]] - P[t, iu[s]])
            xp = x_arm[s].copy()

            def r_arm(x):
                qq = qt.copy()
                qq[cols] = x
                Pq = L.fk_poses(jm, qq, subset=model.arm_sub[s])
                e = Rot.from_matrix(L._rot_of(Pq, last[f"humerus_{s}"]).T @ Rh).as_rotvec()
                return np.concatenate([e, L.unit(Pq[Am["wrist"], :3] - Pq[Am["elbow"], :3]) - fore,
                                       L.TEMPORAL_W * (x - xp)])
            sol = least_squares(r_arm, L._inside(xp, arm_b[s]), bounds=arm_b[s], method="trf", max_nfev=80)
            x_arm[s] = sol.x
            qt[cols] = sol.x
    return q


def mfb_contact(P, mfb):
    """Per side: the lower of the talus and toes origins within CONTACT_BAND of that clip's 5th-percentile low point."""
    out = []
    for s in ("r", "l"):
        lo = np.minimum(P[:, mfb.bid[f"talus_{s}"], 2], P[:, mfb.bid[f"toes_{s}"], 2])
        out.append(lo <= np.percentile(lo, 5) + L.CONTACT_BAND)
    return np.stack(out, axis=1)


class Converter:
    def __init__(self, body, mfb_xml, site_def):
        assert hashlib.md5(pathlib.Path(mfb_xml).read_bytes()).hexdigest() == MFB_XML_MD5, (
            f"{mfb_xml} is not musclemimic-models 1.0.5's MyoFullBody")
        self.tjm = L.load_jmodel(str(body))
        assert kinematics_sha256(self.tjm) == BODY_KINEMATICS_SHA256, f"{body}: not the 356-muscle body's joints"
        self.jm = solve_body(self.tjm)
        self.model = L.Model(self.jm, SOLVE_QK)
        t_mtp = L.check_target(self.jm, self.tjm)
        for sd in ("r", "l"):
            self.model.rng[f"mtp_angle_{sd}"] = t_mtp[sd]
        self.mfb = Mfb(mfb_xml, site_def)
        self.last = our_body_index(self.jm)
        for n in set(self.mfb.site_body) | {"pelvis", "thorax"}:
            assert n in self.last, f"MyoFullBody body {n} has no same-named body in the solve model"

    def convert(self, key, src, dst):
        """One release (or locally retargeted) MyoFullBody clip `src` -> our clip `dst`."""
        jm, tjm, model, mfb = self.jm, self.tjm, self.model, self.mfb
        z = np.load(src, allow_pickle=True)
        src_q = z["qpos"].astype(np.float64)
        fps = float(z["frequency"])
        dt = 1.0 / fps
        P, Rm = mfb.fk(src_q, z["joint_names"], z["jnt_type"])
        mfb_sites = mfb.sites(P, Rm, mfb.bid)
        q = mmgmr_pose(model, mfb, P, Rm, src_q, (z["joint_names"], z["jnt_type"]), self.last)
        q = L.smooth(q, fps)
        contact2 = mfb_contact(P, mfb)
        q, _ = L.ground_contact(jm, q, contact2[:, 0] | contact2[:, 1])
        q, _ = L.mtp_clear_floor(model, q)
        q40 = L.to_target(q, jm, tjm)
        qd40 = L.q_to_qd(q40, dt, tjm)
        T = len(q)
        tp, tq = L.check_target_fk(jm, tjm, q, q40, range(0, T, max(1, T // 200)))
        assert tp < 1e-9 and tq < 1e-9, (tp, tq)
        prov = dict(STAMP, retarget_method=RETARGET_METHOD, mmgmr_retarget_version=MMGMR_RETARGET_VERSION,
                    source=f"musclemimic-retargeted/MyoFullBody/gmr/{key}.npz", src_path=f"{key}.npz", license=LICENSE,
                    loop=False, grounding="contact", fps=fps, dt=dt, contact=contact2,
                    mfb_site_xpos=mfb_sites.astype(np.float32), mfb_site_names=np.array(mfb.site_names))
        tmp = pathlib.Path(str(dst) + ".part.npz")
        np.savez(tmp, q=q40.astype(np.float32), qd=qd40.astype(np.float32), model=DEV_BODY_NAME,
                 model_sha256=DEV_BODY_SHA256, **prov)
        tmp.replace(dst)
        return T


def read_list(name):
    """The motion keys of a shipped list (lists/<name>.txt), in order."""
    text = importlib.resources.files("diffneusim_experiments.clips").joinpath("lists", f"{name}.txt").read_text()
    keys = [ln.split("#", 1)[0].strip() for ln in text.splitlines()]
    return [k for k in keys if k]


def clip_name(key):
    return key.replace("/", "_") + ".npz"


def find_source(key, sources):
    hits = [s / "MyoFullBody" / "gmr" / f"{key}.npz" for s in sources]
    hits = [h for h in hits if h.is_file()]
    assert hits, f"{key}: no MyoFullBody/gmr/{key}.npz under {[str(s) for s in sources]}"
    return hits[0]


_WORKER = None


def _init_worker(body, mfb_xml, site_def):
    global _WORKER
    _WORKER = Converter(body, mfb_xml, site_def)


def _run_one(job):
    key, src, dst = job
    t0 = time.time()
    T = _WORKER.convert(key, src, dst)
    return key, T, time.time() - t0


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--source", action="append", required=True,
                    help="a folder holding MyoFullBody/gmr/<key>.npz (the release download; repeat for local retargets)")
    ap.add_argument("--out", required=True, help="the clip folder (keep it out of version control)")
    ap.add_argument("--set", action="append", choices=SETS + ("paper",),
                    help="clip sets to convert (default: paper = kit_train, kit_test and single)")
    ap.add_argument("--clips", nargs="+", help="motion keys to convert instead of sets, e.g. KIT/359/turn_left05_poses")
    ap.add_argument("--body", help=f"the target body (default: diffneusim's models/{BODY_FILE})")
    ap.add_argument("--mfb-xml", help="MyoFullBody's xml (default: musclemimic-models 1.0.5's)")
    ap.add_argument("--workers", type=int, default=1, help="parallel processes (about 1-2 min of CPU per clip)")
    ap.add_argument("--skip-existing", action="store_true", help="keep clips already in --out (resume)")
    a = ap.parse_args()
    sources = [pathlib.Path(s) for s in a.source]
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    body = pathlib.Path(a.body) if a.body else default_body()
    mfb_xml = pathlib.Path(a.mfb_xml) if a.mfb_xml else default_mfb_xml()
    site_def = find_source(SITE_DEF_KEY, sources)
    if a.clips:
        assert not a.set, "--clips or --set, not both"
        keys, lists = list(a.clips), {}
    else:
        sets = a.set or ["paper"]
        names = [s for s in SETS if "paper" in sets or s in sets]
        lists = {n: read_list(n) for n in names}
        keys = list(dict.fromkeys(k for n in names for k in lists[n]))
    jobs = [(k, find_source(k, sources), out / clip_name(k)) for k in keys]
    todo = [j for j in jobs if not (a.skip_existing and j[2].is_file())]
    print(f"{len(jobs)} clips, {len(todo)} to convert, {a.workers} workers; body {body.name}; MyoFullBody {mfb_xml}", flush=True)
    t0 = time.time()
    if a.workers > 1:
        with multiprocessing.get_context("spawn").Pool(a.workers, _init_worker, (body, mfb_xml, site_def)) as pool:
            for n, (key, T, s) in enumerate(pool.imap_unordered(_run_one, todo), 1):
                print(f"[{n}/{len(todo)}] {key}: {T} frames, {s:.0f} s", flush=True)
    else:
        _init_worker(body, mfb_xml, site_def)
        for n, job in enumerate(todo, 1):
            key, T, s = _run_one(job)
            print(f"[{n}/{len(todo)}] {key}: {T} frames, {s:.0f} s", flush=True)
    for n in ("kit_train", "kit_test"):
        if n in lists:
            (out / f"{n}.txt").write_text("".join(f"{(out / clip_name(k)).resolve()}\n" for k in lists[n]))
    print(f"done: {len(todo)} clips in {time.time() - t0:.0f} s -> {out}", flush=True)


if __name__ == "__main__":
    main()
