"""Write build/body_dump.json: everything needed to emit R14's rigid body as an MJCF, read from the law the run loaded
(e0_14x_soft_law_a944653edd642082_mmfloor_rampsb3l_n6t12.json), the body file it was exported from (MyoFullBody member names),
the keyframe and the floor geoms' MuscleMimic names. No value is invented: every number is copied, or derived by the formula
named next to it.

  python export/extract_body.py
"""
import hashlib
import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import inputs  # noqa: E402
from engine import fuse_fixed_bodies, read_law, read_model  # noqa: E402

BUILD = HERE.parent / "build"
LAWP, JMP, QKP, MFP = (inputs.path("body", k) for k in ("law", "body_file", "keyframe", "floor_geoms"))
L = read_law(LAWP)
jm = read_model(JMP)
F, bmap = fuse_fixed_bodies(jm)
B = L["bodies"]
nb, nv, nq = len(B), L["nv"], L["nq"]
assert [b["name"] for b in F["bodies"]] == [b["name"] for b in B]

# unique MJCF body names: the law name when unique, else name + "__" + joint name
cnt = {}
for b in B:
    cnt[b["name"]] = cnt.get(b["name"], 0) + 1
bname = [b["name"] if cnt[b["name"]] == 1 else f"{b['name']}__{b['joint_name']}" for b in B]
bname[0] = "world"
members = {}
for i, (k, p, q) in enumerate(bmap):
    jb = jm["bodies"][i]
    members.setdefault(k, []).append(dict(myofullbody_body=jb["name"], source_joint=jb.get("joint_name", ""), joint_in_jmodel=jb["joint"],
                                          mass=float(jb["mass"])))
# expanded (MuJoCo) addresses: one joint per body, bodies in law order
qa_e, da_e = [-1] * nb, [-1] * nb
qe = de = 0
for i in range(1, nb):
    qa_e[i], da_e[i] = qe, de
    n = {"free": (7, 6), "ball": (4, 3), "hinge": (1, 1)}[B[i]["jtype"]]
    qe += n[0]; de += n[1]
assert de == L["ne"] == 74 and qe == 77
for i, qm in enumerate(L["qmap"]):
    assert qm["qadr_full"] == qa_e[i + 1]
damp, arm, diw = L["passive"]["damping"], L["armature"], L["dof_invweight0"]
owner = {}   # reduced dof -> law body owning it
for i in range(1, nb):
    b = B[i]
    if b["dadr"] >= 0:
        for k in range({"free": 6, "ball": 3, "hinge": 1}[b["jtype"]]):
            owner[b["dadr"] + k] = i
lim_by_body = {l["body"]: l for l in L["limits"]}
spring_by_dof = {s["dof"]: s for s in L["passive"]["coord_springs"]}
rom_by_body = {r["body"]: r for r in L["passive"]["ball_rom"]}
dof_iw_e = [0.0] * 74
bodies = []
for i, b in enumerate(B):
    e = dict(id=i, name=bname[i], law_name=b["name"], parent=b["parent"], parent_name=bname[b["parent"]] if b["parent"] >= 0 else None,
             pos=b["pos"], quat=b["quat"], mass=b["mass"], com=b["com"], fullinertia_Ixx_Iyy_Izz_Ixy_Ixz_Iyz=b["inertia"],
             body_invweight0_override=L["body_invweight0"][i], myofullbody_members=members.get(i, []))
    if i:
        e.update(ipos=b["ipos"], iquat=b["iquat"], inertia_principal=b["inertia_principal"])
        jt = b["jtype"]
        j = dict(name=b["joint_name"], type=jt, axis=b["axis"] if jt == "hinge" else None, pos=[0.0, 0.0, 0.0],
                 law_qadr=b["qadr"], law_dadr=b["dadr"], mj_qposadr=qa_e[i], mj_dofadr=da_e[i])
        if "master_dadr" in b:
            mb = owner[b["master_dadr"]]
            j.update(coupled=True, master_joint=B[mb]["joint_name"], master_law_dof=b["master_dadr"], master_law_qadr=b["master_qadr"],
                     coef=b["coef"], damping_mj=0.0, armature_mj=0.0,
                     jmodel_damping_dropped=b["damping"])
            dof_iw_e[da_e[i]] = b["coef"] ** 2 * diw[b["master_dadr"]]
        else:
            j["coupled"] = False
            n = {"free": 6, "ball": 3, "hinge": 1}[jt]
            ds = list(range(b["dadr"], b["dadr"] + n))
            if jt == "free":
                j.update(damping_mj=0.0, armature_mj=[arm[d] for d in ds])
            elif jt == "ball":
                assert len(set(damp[d] for d in ds)) == 1 and len(set(arm[d] for d in ds)) == 1
                j.update(damping_mj=damp[ds[0]], armature_mj=arm[ds[0]])
            else:
                j.update(damping_mj=damp[ds[0]], armature_mj=arm[ds[0]])
            for k, d in enumerate(ds):
                dof_iw_e[da_e[i] + k] = diw[d]
            if jt == "hinge" and ds[0] in spring_by_dof:
                s = spring_by_dof[ds[0]]
                j.update(stiffness=s["k"], springref=s["rest"])
        if i in lim_by_body:
            l = lim_by_body[i]
            assert l["range"] == b["range"]
            j.update(limited=True, range=l["range"], solreflimit=l["solref"], solimplimit=l["solimp"], margin=l["margin"],
                     limit_diagA=l["diagA"])
        else:
            j.update(limited=False)
        if i in rom_by_body:
            j["ball_rom"] = rom_by_body[i]
        e["joint"] = j
    bodies.append(e)
# check the dof_invweight0 rule against the law's limit diagA (coef^2 M_r^-1[m, m])
for l in L["limits"]:
    assert abs(dof_iw_e[da_e[l["body"]]] - l["diagA"]) <= 1e-12 * max(1.0, l["diagA"]), l
# geoms with MuscleMimic names
MF = json.loads(MFP.read_text())
mmn, k = {}, 0
for g in MF["geoms"]:
    if "e0_shape" in g:
        mmn[f"sh{g['e0_shape']}"] = g["name"]
    else:
        mmn[f"mm{k}"] = g["name"]; k += 1
GT = {0: "plane", 3: "capsule", 4: "ellipsoid"}
geoms = []
for gi, g in enumerate(L["geoms"]):
    geoms.append(dict(id=gi, name=g["name"], musclemimic_name=mmn.get(g["name"], "floor" if gi == 0 else None), body=g["body"],
                      body_name=bname[g["body"]], type=GT[g["type"]], size=g["size"], pos=g["pos"], quat=g["quat"],
                      contype=0, conaffinity=0, mass=0.0))
pairs = []
for pi, p in enumerate(L["pairs"]):
    pairs.append(dict(id=pi, geom1=L["geoms"][p["g1"]]["name"], geom2=L["geoms"][p["g2"]]["name"],
                      geom1_mm=geoms[p["g1"]]["musclemimic_name"], geom2_mm=geoms[p["g2"]]["musclemimic_name"],
                      condim=p["condim"], friction=p["friction"], solref=p["solref"], solimp=p["solimp"], margin=p["margin"], gap=p["gap"],
                      kind="floor" if p["g1"] == 0 else "self"))
couplings = [dict(joint1=b["joint"]["name"], joint2=b["joint"]["master_joint"], polycoef=[0.0, b["joint"]["coef"], 0.0, 0.0, 0.0])
             for b in bodies[1:] if b["joint"].get("coupled")]
# the env's old chart = the law's q; qd differs only in the root block
q_tab, qd_tab = [], []
for i in range(1, nb):
    b = B[i]
    if b["qadr"] < 0:
        continue
    if b["jtype"] == "free":
        for k, c in enumerate(["root_x (world)", "root_y (world)", "root_z (world)", "root_qw", "root_qx", "root_qy", "root_qz"]):
            q_tab.append(dict(q=b["qadr"] + k, joint=b["joint_name"], what=c, body=bname[i]))
        for k, c in enumerate(["root angular vel x (body frame)", "root angular vel y (body frame)", "root angular vel z (body frame)",
                               "root linear vel x (body frame)", "root linear vel y (body frame)", "root linear vel z (body frame)"]):
            qd_tab.append(dict(qd=b["dadr"] + k, joint=b["joint_name"], what_old_chart=c,
                               what_law_chart=["root linear vel x (world)", "root linear vel y (world)", "root linear vel z (world)",
                                               "root angular vel x (body)", "root angular vel y (body)", "root angular vel z (body)"][k], body=bname[i]))
    elif b["jtype"] == "ball":
        for k, c in enumerate("wxyz"):
            q_tab.append(dict(q=b["qadr"] + k, joint=b["joint_name"], what=f"ball quat {c} (child rel. parent rest frame)", body=bname[i]))
        for k, c in enumerate("xyz"):
            qd_tab.append(dict(qd=b["dadr"] + k, joint=b["joint_name"], what_old_chart=f"ball angular vel {c} (child frame)",
                               what_law_chart=f"ball angular vel {c} (child frame)", body=bname[i]))
    else:
        drv = [dict(joint=B[x]["joint_name"], coef=c) for x, c in L["dofs"][b["dadr"]] if x != i]
        q_tab.append(dict(q=b["qadr"], joint=b["joint_name"], what="hinge angle (rad)", body=bname[i], axis=b["axis"], drives=drv))
        qd_tab.append(dict(qd=b["dadr"], joint=b["joint_name"], what_old_chart="hinge rate", what_law_chart="hinge rate", body=bname[i]))
assert [x["q"] for x in q_tab] == list(range(nq)) and [x["qd"] for x in qd_tab] == list(range(nv))
qk = [float(x) for x in QKP.read_text().split()]
assert len(qk) == nq
qk_e = [0.0] * 77
for i in range(1, nb):
    b = B[i]
    if b["jtype"] == "free":
        qk_e[qa_e[i]:qa_e[i] + 7] = qk[0:7]
    elif b["jtype"] == "ball":
        qk_e[qa_e[i]:qa_e[i] + 4] = qk[b["qadr"]:b["qadr"] + 4]
    elif "master_qadr" in b:
        qk_e[qa_e[i]] = b["coef"] * qk[b["master_qadr"]]
    else:
        qk_e[qa_e[i]] = qk[b["qadr"]]
G = []   # sparse rows of G (74 x 37): qvel_mj = G qvel_law
for i in range(1, nb):
    b = B[i]
    if b["jtype"] in ("free", "ball"):
        for k in range(6 if b["jtype"] == "free" else 3):
            G.append([da_e[i] + k, b["dadr"] + k, 1.0])
    elif "master_dadr" in b:
        G.append([da_e[i], b["master_dadr"], b["coef"]])
    else:
        G.append([da_e[i], b["dadr"], 1.0])
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()  # noqa: E731
out = dict(
    meta=dict(
        what="R14's rigid body + contact model as DiffNeuSim's engine ran it, for an MJCF on MuJoCo 3.16",
        law_file=LAWP.name, law_sha256=sha(LAWP), law_source=L["source"], contact_variant=L["contact_variant"], solver_variant=L["solver_variant"],
        env_jmodel=JMP.name, env_jmodel_sha256=sha(JMP), policy_config="training_configs/imitation_kit/imitation_kit_r14_s2.toml", policy_checkpoint_sha256="143fa9f81d11e4e63fb29947457b99c59b587be4e154949437e9bd5382ee2565",
        conventions="quaternions wxyz; body pos/quat in the parent frame; joint at the body origin, axis in the body frame; inertia about the COM in body axes; law chart = MuJoCo's (qvel root = world linear, body angular)",
        mj_chart="one MuJoCo joint per body in body order: qpos 77, qvel 74; qpos_mj / qvel_mj from the law chart by qmap / G"),
    opt=L["opt"], nq_law=nq, nv_law=nv, nq_mj=77, nv_mj=74,
    old_chart=dict(q=q_tab, qd=qd_tab, note="old chart q == law q (quaternions normalized at the boundary); old qd[0:3] = root angular (body), qd[3:6] = R(q)^T root linear (world); qd[6:] identical"),
    bodies=bodies, couplings=couplings, geoms=geoms, pairs=pairs,
    passive=dict(damping_law_dof=damp, armature_law_dof=arm, coord_springs=L["passive"]["coord_springs"], ball_rom=L["passive"]["ball_rom"],
                 raw_passive=L["passive"]["raw_passive"]),
    invweight0_override=dict(body_invweight0=L["body_invweight0"], dof_invweight0_mj=dof_iw_e,
                             note="mj_setConst's rule on the REDUCED model at qpos0; coupled joint's own dof: coef^2 * dof_invweight0[master] (= its limit diagA)"),
    qmap=L["qmap"], G_sparse_rows_mjdof_lawdof_coef=G, keyframe_qk_law=qk, keyframe_qk_mj=qk_e,
)
BUILD.mkdir(exist_ok=True)
(BUILD / "body_dump.json").write_text(json.dumps(out, indent=1))
print("wrote", BUILD / "body_dump.json", len(bodies), "bodies", len(geoms), "geoms", len(pairs), "pairs", len(couplings), "couplings")
