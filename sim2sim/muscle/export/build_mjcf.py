"""Build the MJCF of DiffNeuSim's R14 full body (M356C-SRC, Millard muscles) for mujoco-neumove (MuJoCo 3.16.0+neumove1.0).

Inputs:
  build/body_dump.json  the rigid body, joints, couplings, contact pairs and options of the law the run loaded
                        (export/extract_body.py)
  build/muscles.json    the 356 muscles of the run's case, in case order = action order: <millard2012> parameters and
                        via-point paths in the engine's (fused) body frames (export/extract_muscles.py)
  the body file         the unfused body file the case was exported from (INPUTS.toml body.body_file), only to place the
                        17 mimic sites (the reward's frames)

Outputs:
  build/r14_mjcf.xml    the model
  build/r14_meta.json   what run/ needs that MJCF cannot hold: invweight0 of the reduced model, the hip ball range law,
                        the knee-driven via-point carriers, the q40 <-> qpos map, muscle names and l_opt

Constructs that MJCF cannot state exactly (each is carried by run/r14model.py):
  - the 37 exact linear couplings: soft joint equalities (solref 0.004 1, solimp 0.9999 0.9999 0.001 0.5 2)
  - body/dof invweight0 of the reduced model: overwritten after loading
  - the hip ball range forces (exponential spring + gated damper on Z-X'-Y'' angles): qfrc_applied before each step
  - the 18 knee-driven quadriceps via points (a quartic in the knee angle per site): carrier bodies on two slide joints,
    coupled to the knee by joint equalities and re-projected onto the quartic after every step
DiffNeuSim's activation (tausmooth 0.1, the fibre solved with the new activation) is <millard2012 tausmooth actearly>.

  python export/build_mjcf.py
"""
import json
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import inputs  # noqa: E402

BUILD = HERE.parent / "build"
D = json.loads((BUILD / "body_dump.json").read_text())
M = json.loads((BUILD / "muscles.json").read_text())["muscles"]
JMODEL = inputs.path("body", "body_file")
OUT = BUILD / "r14_mjcf.xml"
META = BUILD / "r14_meta.json"

EQ_SOLREF = [0.004, 1.0]                       # 2 x timestep, the stiffest MuJoCo's refsafe allows
EQ_SOLIMP = [0.9999, 0.9999, 0.001, 0.5, 2.0]  # MuscleMimic's equality impedance
CARRIER_MASS = 1e-4                            # kg; its inertia on the knee is m |do/dtheta|^2 ~ 2e-7 kg m^2
NM = 356
TAUSMOOTH = json.loads((BUILD / "muscles.json").read_text())["activation"]["tausmooth"]   # 0.1, the case's
f = lambda v: " ".join(repr(float(x)) for x in v)  # noqa: E731

B = D["bodies"]
assert len(B) == 66 and len(M) == NM
kids = {i: [] for i in range(len(B))}
for b in B[1:]:
    kids[b["parent"]].append(b["id"])
geoms_of = {}
for g in D["geoms"]:
    geoms_of.setdefault(g["body"], []).append(g)

# ---------------------------------------------------------------- muscle sites (fixed) and knee-driven carriers (moving)
sites_of = {}        # law body id -> [(site name, pos)]
carriers = {}        # key -> dict(body, knee, c0, coef rows 1..4 (x, y), sites [(name, z)])
tendon_sites = []    # per muscle, its site names in path order
for mi, mu in enumerate(M):
    names = []
    for k, e in enumerate(mu["path"]):
        sname = f"{mu['name']}-P{k + 1}"
        names.append(sname)
        if e["kind"] == "fixed":
            sites_of.setdefault(e["moving_body"], []).append((sname, e["pos_in_moving_body"]))
            continue
        c = np.array(e["coef_in_moving_body"], dtype=np.float64)          # (5, 3): offset = sum_k c_k theta^k
        assert np.abs(c[1:, 2]).max() < 1e-12, (mu["name"], c)            # sagittal: z is constant
        key = (e["moving_body"], e["driver_joint_name"], tuple(np.round(c[:, :2].ravel(), 15)))
        if key not in carriers:
            carriers[key] = dict(body=e["moving_body"], knee=e["driver_joint_name"], c0=c[0, :2].tolist(),
                                 cx=c[1:, 0].tolist(), cy=c[1:, 1].tolist(), sites=[])
        carriers[key]["sites"].append((sname, float(c[0, 2])))
    tendon_sites.append(names)
CAR = list(carriers.values())
for i, c in enumerate(CAR):
    side = "r" if c["knee"].endswith("_r") else "l"
    c["name"] = f"knee_via_{side}{i}"
assert sum(len(c["sites"]) for c in CAR) == 18, sum(len(c["sites"]) for c in CAR)


# ---------------------------------------------------------------- the 17 mimic sites, placed on the law bodies
def jm_fk(J, qv):
    """FK of the unfused .jmodel (pose_i = pose_parent * T(pos_i, quat_i) * T_joint(q)); poses (p, R)"""
    def R_of(q):
        w, x, y, z = q / np.linalg.norm(q)
        return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                         [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                         [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
    poses = []
    for b in J["bodies"]:
        jt = b["joint"]
        Rj, pj = np.eye(3), np.zeros(3)
        if "coupled" in b:
            cc = b["coupled"]["coef"]
            qm = qv[b["coupled"]["master_qadr"]]
            th = sum(cc[k] * qm ** k for k in range(5))
        else:
            th = qv[b["qadr"]] if jt in ("revolute", "slide") else None
        ax = np.array(b["axis"], dtype=np.float64)
        if jt == "revolute":
            ax = ax / np.linalg.norm(ax)
            Rj = R_of(np.concatenate([[np.cos(th / 2)], np.sin(th / 2) * ax]))
        elif jt == "slide":
            pj = ax * th
        elif jt == "ball":
            Rj = R_of(np.asarray(qv[b["qadr"]:b["qadr"] + 4], dtype=np.float64))
        elif jt == "free":
            pj = np.asarray(qv[b["qadr"]:b["qadr"] + 3], dtype=np.float64)
            Rj = R_of(np.asarray(qv[b["qadr"] + 3:b["qadr"] + 7], dtype=np.float64))
        Pp, PR = (np.zeros(3), np.eye(3)) if b["parent"] < 0 else poses[b["parent"]]
        p1 = Pp + PR @ np.array(b["pos"], dtype=np.float64)
        R1 = PR @ R_of(np.array(b["quat"], dtype=np.float64))
        poses.append((p1 + R1 @ pj, R1 @ Rj))
    return poses


# each site is the frame of the LAST body-file body of its name (index given), as the env takes it
MIMIC = (("pelvis_mimic", 127), ("upper_body_mimic", 20), ("head_mimic", 24), ("left_shoulder_mimic", 91),
         ("left_elbow_mimic", 92), ("left_hand_mimic", 95), ("right_shoulder_mimic", 42), ("right_elbow_mimic", 43),
         ("right_hand_mimic", 46), ("left_hip_mimic", 144), ("left_knee_mimic", 149), ("left_ankle_mimic", 150),
         ("left_toes_mimic", 152), ("right_hip_mimic", 130), ("right_knee_mimic", 135), ("right_ankle_mimic", 136),
         ("right_toes_mimic", 138))


def law_body_of_jmodel(J, j):
    """the law body a jmodel body is fused into: up through fixed joints to the first moving joint, matched by joint name"""
    bj = J["bodies"]
    while bj[j]["joint"] == "fixed":
        j = bj[j]["parent"]
    jn = bj[j]["joint_name"]
    hits = [b["id"] for b in B[1:] if b["joint"]["name"] == jn]
    assert len(hits) == 1, (j, jn, hits)
    return hits[0], j


def law_fk(q40):
    """FK of the law bodies (MJCF order) at a law-chart q40, from body_dump's poses and joints"""
    def R_of(q):
        return jm_fk({"bodies": [{"joint": "fixed", "axis": [1, 0, 0], "pos": [0, 0, 0], "quat": q, "parent": -1}]}, None)[0][1]
    qfull = np.zeros(D["nq_mj"])
    for e in D["qmap"]:
        n = 7 if e["jtype"] == "free" else 4 if e["jtype"] == "ball" else 1
        if e["master_qadr"] < 0:
            qfull[e["qadr_full"]:e["qadr_full"] + n] = q40[e["qadr"]:e["qadr"] + n]
        else:
            qfull[e["qadr_full"]] = e["coef"] * q40[e["master_qadr"]]
    poses = [(np.zeros(3), np.eye(3))]
    adr = {e["qadr_full"]: e for e in D["qmap"]}
    qa = 0
    for b in B[1:]:
        j = b["joint"]
        Pp, PR = poses[b["parent"]]
        p1 = Pp + PR @ np.array(b["pos"])
        R1 = PR @ R_of(np.array(b["quat"]))
        if j["type"] == "free":
            p1 = p1 + R1 @ qfull[qa:qa + 3]
            R1 = R1 @ R_of(qfull[qa + 3:qa + 7]); qa += 7
        elif j["type"] == "ball":
            R1 = R1 @ R_of(qfull[qa:qa + 4]); qa += 4
        else:
            ax = np.array(j["axis"]) / np.linalg.norm(j["axis"])
            th = qfull[qa]; qa += 1
            R1 = R1 @ R_of(np.concatenate([[np.cos(th / 2)], np.sin(th / 2) * ax]))
        poses.append((p1, R1))
    assert qa == D["nq_mj"] and adr
    return poses


def mat2quat(R):
    import mujoco
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.ascontiguousarray(R).ravel())
    return q


J = json.loads(JMODEL.read_text())
rng = np.random.default_rng(0)
q40 = np.array(D["keyframe_qk_law"], dtype=np.float64)
q40[7:] += 0.0
pj = jm_fk(J, q40)
pl = law_fk(q40)
mimic_of = {}
for name, j in MIMIC:
    lb, _ = law_body_of_jmodel(J, j)
    Pp, PR = pl[lb]
    p, R = pj[j]
    mimic_of.setdefault(lb, []).append((name, PR.T @ (p - Pp), mat2quat(PR.T @ R)))
# the fused offsets must be constant: check them at a random pose
qr = q40.copy()
for i in list(range(7, 24)) + list(range(28, 32)) + list(range(36, 40)):
    qr[i] += rng.uniform(-0.3, 0.3)
for s in (3, 24, 32):
    qq = rng.standard_normal(4)
    qr[s:s + 4] = qq / np.linalg.norm(qq)
pj2, pl2 = jm_fk(J, qr), law_fk(qr)
for name, j in MIMIC:
    lb, _ = law_body_of_jmodel(J, j)
    (_, off, qo), = [x for x in mimic_of[lb] if x[0] == name]
    Pp, PR = pl2[lb]
    assert np.abs(Pp + PR @ off - pj2[j][0]).max() < 1e-9, name
# and the muscle sites: fused offsets on law bodies equal the jmodel sites at the random pose
for mu in M[:: 7]:
    for e in mu["path"]:
        if e["kind"] == "fixed":
            Pp, PR = pl2[e["moving_body"]]
            Pj, RJ = pj2[e["jmodel_body"]]
            d = np.abs(Pp + PR @ np.array(e["pos_in_moving_body"]) - (Pj + RJ @ np.array(e["pos_in_jmodel_body"]))).max()
            assert d < 1e-9, (mu["name"], d)

# ---------------------------------------------------------------- emit
lines = []
car_of = {}
for c in CAR:
    car_of.setdefault(c["body"], []).append(c)


def body(i, ind):
    b = B[i]
    p = " " * ind
    lines.append(f'{p}<body name="{b["name"]}" pos="{f(b["pos"])}" quat="{f(b["quat"])}">')
    lines.append(f'{p}  <inertial pos="{f(b["ipos"])}" quat="{f(b["iquat"])}" mass="{b["mass"]!r}" diaginertia="{f(b["inertia_principal"])}"/>')
    j = b["joint"]
    if j["type"] == "free":
        assert all(a == j["armature_mj"][0] for a in j["armature_mj"])
        lines.append(f'{p}  <joint name="{j["name"]}" type="free" armature="{j["armature_mj"][0]!r}" damping="0" limited="false"/>')
    else:
        a = [f'name="{j["name"]}"', f'type="{"ball" if j["type"] == "ball" else "hinge"}"', 'pos="0 0 0"']
        if j["type"] == "hinge":
            a.append(f'axis="{f(j["axis"])}"')
        a += [f'damping="{j["damping_mj"]!r}"', f'armature="{j["armature_mj"]!r}"']
        if "stiffness" in j:
            a += [f'stiffness="{j["stiffness"]!r}"', f'springref="{j["springref"]!r}"']
        if j["limited"]:
            a += ['limited="true"', f'range="{f(j["range"])}"', f'solreflimit="{f(j["solreflimit"])}"',
                  f'solimplimit="{f(j["solimplimit"])}"', f'margin="{j["margin"]!r}"']
        else:
            a.append('limited="false"')
        lines.append(f'{p}  <joint {" ".join(a)}/>')
    for g in geoms_of.get(i, []):
        sz = g["size"][:2] if g["type"] == "capsule" else g["size"]
        lines.append(f'{p}  <geom name="{g["name"]}" type="{g["type"]}" pos="{f(g["pos"])}" quat="{f(g["quat"])}" size="{f(sz)}" '
                     f'contype="0" conaffinity="0" mass="0" group="3" rgba="0.8 0.6 0.5 1"/>')
    for name, off, qo in mimic_of.get(i, []):
        lines.append(f'{p}  <site name="{name}" pos="{f(off)}" quat="{f(qo)}" size="0.02" group="4" rgba="0 0.7 0.7 1"/>')
    for sname, pos in sites_of.get(i, []):
        lines.append(f'{p}  <site name="{sname}" pos="{f(pos)}" size="0.004" group="5"/>')
    for c in car_of.get(i, []):
        lines.append(f'{p}  <body name="{c["name"]}" pos="{c["c0"][0]!r} {c["c0"][1]!r} 0">')
        lines.append(f'{p}    <inertial pos="0 0 0" mass="{CARRIER_MASS!r}" diaginertia="1e-10 1e-10 1e-10"/>')
        lines.append(f'{p}    <joint name="{c["name"]}_x" type="slide" axis="1 0 0" limited="false" damping="0" armature="0"/>')
        lines.append(f'{p}    <joint name="{c["name"]}_y" type="slide" axis="0 1 0" limited="false" damping="0" armature="0"/>')
        for sname, z in c["sites"]:
            lines.append(f'{p}    <site name="{sname}" pos="0 0 {z!r}" size="0.004" group="5"/>')
        lines.append(f"{p}  </body>")
    for k in kids[i]:
        body(k, ind + 2)
    lines.append(f"{p}</body>")


for k in kids[0]:
    body(k, 4)

o = D["opt"]
pairs = [f'    <pair name="p{p["id"]}" geom1="{p["geom1"]}" geom2="{p["geom2"]}" condim="{p["condim"]}" friction="{f(p["friction"])}" '
         f'solref="{f(p["solref"])}" solimp="{f(p["solimp"])}" margin="{p["margin"]!r}" gap="{p["gap"]!r}"/>' for p in D["pairs"]]
eqs = [f'    <joint name="c_{c["joint1"]}" joint1="{c["joint1"]}" joint2="{c["joint2"]}" polycoef="{f(c["polycoef"])}" '
       f'solref="{f(EQ_SOLREF)}" solimp="{f(EQ_SOLIMP)}"/>' for c in D["couplings"]]
for c in CAR:
    for ax, cf in (("x", c["cx"]), ("y", c["cy"])):
        eqs.append(f'    <joint name="c_{c["name"]}_{ax}" joint1="{c["name"]}_{ax}" joint2="{c["knee"]}" polycoef="0 {f(cf)}" '
                   f'solref="{f(EQ_SOLREF)}" solimp="{f(EQ_SOLIMP)}"/>')
tendons, acts = [], []
for mu, names in zip(M, tendon_sites):
    tendons.append(f'    <spatial name="{mu["name"]}" width="0.003" group="5">' + "".join(f'<site site="{s}"/>' for s in names) + "</spatial>")
    pr = mu["son6_millard2012"]
    assert pr["minactivation"] == 0.0 and pr["vmax"] == 10.0
    # DiffNeuSim's activation on the element (smooth switch, no floor, fibre on a_{k+1})
    acts.append(f'    <millard2012 name="{mu["name"]}" tendon="{mu["name"]}" timeconst="{f(pr["timeconst"])}" tausmooth="{TAUSMOOTH!r}" '
                f'minactivation="0" actearly="true" ctrllimited="true" ctrlrange="0 1" force="{pr["force"]!r}" optlength="{pr["optlength"]!r}" '
                f'slacklength="{pr["slacklength"]!r}" vmax="{pr["vmax"]!r}" pennation="{pr["pennation"]!r}" '
                f'fiberdamping="{pr["fiberdamping"]!r}" rigidtendon="{"true" if pr["rigidtendon"] else "false"}" '
                f'activecurve="{f(pr["activecurve"])}" passivecurve="{f(pr["passivecurve"])}" '
                f'tendoncurve="{f(pr["tendoncurve"])}" velocitycurve="{f(pr["velocitycurve"])}"/>')

xml = "\n".join([
    '<mujoco model="diffneusim_r14_m356c_src">',
    "  <!-- GENERATED by sim2sim/muscle/export/build_mjcf.py; do not edit. DiffNeuSim's R14 body (law "
    "e0_14x_soft_law_a944653edd642082_mmfloor_rampsb3l_n6t12, muscle case millard_m0/src356 md5 4eb1bbae). "
    "Load it through sim2sim/muscle/run/r14model.py, which overwrites invweight0, applies the hip range law and re-projects "
    "the knee-driven via points. -->",
    '  <compiler angle="radian" inertiafromgeom="false" autolimits="false" balanceinertia="false" boundmass="0" boundinertia="0"/>',
    f'  <option timestep="{o["timestep"]!r}" iterations="{o["iterations"]}" ls_iterations="{o["ls_iterations"]}" '
    f'tolerance="{o["tolerance"]!r}" ls_tolerance="{o["ls_tolerance"]!r}" impratio="{o["impratio"]!r}" cone="{o["cone"]}" '
    f'solver="Newton" integrator="Euler" jacobian="dense" gravity="{f(o["gravity"])}">',
    '    <flag eulerdamp="disable"/>',
    "  </option>",
    '  <visual><global offwidth="1280" offheight="960"/></visual>',
    "  <worldbody>",
    '    <light pos="0 0 4" dir="0 0 -1" directional="true"/>',
    '    <geom name="floor" type="plane" size="0 0 0.125" contype="0" conaffinity="0" rgba="0.9 0.9 0.9 1"/>',
    *lines,
    "  </worldbody>",
    "  <contact>", *pairs, "  </contact>",
    "  <equality>", *eqs, "  </equality>",
    "  <tendon>", *tendons, "  </tendon>",
    "  <actuator>", *acts, "  </actuator>",
    "</mujoco>"])
OUT.write_text(xml + "\n")

meta = dict(
    muscles=[dict(name=mu["name"], optlength=mu["son6_millard2012"]["optlength"], rigid=int(mu["son6_millard2012"]["rigidtendon"]))
             for mu in M],
    law_joints=[dict(body=b["id"], body_name=b["name"], joint=b["joint"]["name"], type=b["joint"]["type"]) for b in B[1:]],
    body_invweight0=D["invweight0_override"]["body_invweight0"],
    dof_invweight0_law_mj=D["invweight0_override"]["dof_invweight0_mj"],
    ball_rom=[dict(joint=b["joint"]["name"], **b["joint"]["ball_rom"]) for b in B[1:] if "ball_rom" in b["joint"]],
    carriers=[dict(name=c["name"], knee=c["knee"], cx=c["cx"], cy=c["cy"], sites=[s for s, _ in c["sites"]]) for c in CAR],
    qmap=D["qmap"], couplings=D["couplings"], old_chart_q=[e["joint"] for e in D["old_chart"]["q"]],
    mimic_sites=[n for n, _ in MIMIC], nsub=o["nsub"])
META.write_text(json.dumps(meta, indent=1))
print(f"wrote {OUT} ({len(M)} muscles, {len(CAR)} carriers, {sum(len(v) for v in mimic_of.values())} mimic sites) and {META}")
