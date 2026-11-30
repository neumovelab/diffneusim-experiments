"""Write build/muscles.json: the <millard2012> attributes and paths of the 356 muscles of R14's case, in case order (= the
policy's action order).

Sources: the case (what the engine ran) for every value it holds; the body file for names, the curve-set shape parameters
(the case holds only their baked tables) and the unfused body frames. Every body-file value is asserted against the case
where the case holds it.

  python export/extract_muscles.py
"""
import json
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import inputs  # noqa: E402
from engine import fuse_fixed_bodies, read_case, read_model  # noqa: E402

BUILD = HERE.parent / "build"
OUT = BUILD / "muscles.json"


def set_order(J):
    """the engine's set order: the "millard" block first (if read), then millard_sets in byte order"""
    names = []
    if any("millard_set" not in m for m in J["muscles"]):
        names.append("")
    names += sorted(J["millard_sets"].keys())
    return names


def block(J, name):
    return J["millard"] if name == "" else J["millard_sets"][name]


def build():
    C = read_case(inputs.path("body", "case_json").parent)
    inputs.path("body", "case_bin")
    J = read_model(inputs.path("body", "body_file"))
    F, body_map = fuse_fixed_bodies(J)
    B, FB = J["bodies"], F["bodies"]
    sets = set_order(J)
    nm = len(J["muscles"])
    assert nm == 356 == C["fmax"].shape[0]
    so = C["site_off"]
    out = []
    for m, mu in enumerate(J["muscles"]):
        sname = mu.get("millard_set", "")
        k = sets.index(sname)
        assert int(C["mset"][m]) == k, (m, mu["name"], k, C["mset"][m])
        blk = block(J, sname)
        afl, pf, tf, fv = blk["active_force_length"], blk["fiber_force_length"], blk["tendon_force_length"], blk["force_velocity"]
        # <millard2012> hard-codes these: assert the set agrees
        assert afl["plateau_norm_fiber_length"] == 1.0 and afl["curviness"] == 1.0 and afl["minimum_value"] == 0.0
        assert fv["concentric_slope_at_vmax"] == 0.0 and fv["eccentric_slope_at_vmax"] == 0.0
        assert abs(np.sin(blk["maximum_pennation_angle"]) - C["mc_sinmax"][k]) < 1e-15 and abs(C["mc_sinmax"][k] - 0.99498743710662) < 1e-14
        # passive curve: the loader's map and the exporter's own curve
        span_ref = pf["strain_at_one_norm_force"] - pf["strain_at_zero_force"]
        own = False
        passive = [pf["strain_at_zero_force"], pf["strain_at_one_norm_force"], pf["stiffness_at_low_force"],
                   pf["stiffness_at_one_norm_force"], pf["curviness"]]
        if "fiber_force_length" in mu:
            e0, e1 = mu["fiber_force_length"]["strain_at_zero_force"], mu["fiber_force_length"]["strain_at_one_norm_force"]
            span = e1 - e0
            pa = span_ref / span
            pb = 1.0 + pf["strain_at_zero_force"] - pa * (1.0 + e0)
            if not (pa == 1.0 and pb == 0.0):
                own = True
                passive = [e0, e1, pf["stiffness_at_low_force"], pf["stiffness_at_one_norm_force"] * span_ref / span, pf["curviness"]]
        assert own == (int(C["pfl_curve"][m]) >= 4 * len(sets)), (m, mu["name"])
        assert own or int(C["pfl_curve"][m]) == 4 * k + 1
        assert C["pfl_a"][m] == 1.0 and C["pfl_b"][m] == 0.0
        phi = mu["pennation_angle_at_optimal"]
        rigid = int(C["rigid"][m])
        assert rigid == int(bool(mu.get("rigid_tendon", False)))
        prm = dict(
            force=float(C["fmax"][m]), optlength=float(C["lopt"][m]), slacklength=float(C["lslack"][m]), vmax=float(C["vmax"][m]),
            pennation=float(phi), fiberdamping=float(C["beta"][m]), rigidtendon=rigid, minactivation=0.0,
            timeconst=[float(C["tau_act"][m]), float(C["tau_deact"][m])],
            activecurve=[afl["min_norm_active_fiber_length"], afl["transition_norm_fiber_length"], afl["max_norm_active_fiber_length"],
                         afl["shallow_ascending_slope"]],
            passivecurve=passive,
            tendoncurve=[tf["strain_at_one_norm_force"], tf["stiffness_at_one_norm_force"], tf["norm_force_at_toe_end"], tf["curviness"]],
            velocitycurve=[fv["max_eccentric_velocity_force_multiplier"], fv["concentric_slope_near_vmax"], fv["isometric_slope"],
                           fv["eccentric_slope_near_vmax"], fv["concentric_curviness"], fv["eccentric_curviness"]],
        )
        assert abs(prm["optlength"] * np.sin(phi) - C["pen_h"][m]) < 1e-15
        lmin = max(prm["activecurve"][0] * prm["optlength"], prm["optlength"] * np.sin(phi) / 0.99498743710662)
        assert abs(lmin - C["lce_min"][m]) < 1e-12 * max(1.0, lmin), (m, lmin, C["lce_min"][m])
        # path
        path = []
        for j, (v, fvv) in enumerate(zip(mu["path"], F["muscles"][m]["path"])):
            s = so[m] + j
            b = v["body"]
            fb = fvv["body"]
            e = dict(jmodel_body=b, jmodel_body_name=B[b]["name"], jmodel_body_joint=B[b]["joint"], jmodel_body_joint_name=B[b].get("joint_name", ""),
                     moving_body=fb, moving_body_name=FB[fb]["name"], moving_body_joint_name=FB[fb].get("joint_name", ""))
            if "off" in v:
                assert C["site_moving"][s] == 0
                assert np.abs(np.array(fvv["off"]) - C["site_off3"][s]).max() < 1e-15
                e.update(kind="fixed", pos_in_jmodel_body=v["off"], pos_in_moving_body=fvv["off"])
            else:
                assert C["site_moving"][s] == 1
                cdq = int(C["site_cdof_q"][s])
                assert np.array_equal(np.array(fvv["coef"]).reshape(-1), C["site_coef"][s])
                drv = [bb for bb in B if bb["joint"] != "fixed" and "coupled" not in bb and bb["qadr"] == cdq]
                assert len(drv) == 1
                e.update(kind="moving", driver_qpos_index=cdq, driver_dof_index=v["cdof"], driver_joint_name=drv[0]["joint_name"],
                         coef_in_jmodel_body=v["coef"], coef_in_moving_body=fvv["coef"],
                         law="pos_in_body(theta) = sum_{k=0..4} coef[k] * theta**k, theta = qpos[driver_qpos_index] (rad, raw, no offset)")
            path.append(e)
        out.append(dict(index=m, name=mu["name"], source_curve_set=sname or "millard (default block)", own_passive_curve=own,
                        son6_millard2012=prm, path=path))
    names = [o["name"] for o in out]
    assert len(set(names)) == nm
    doc = dict(
        description="The 356 muscles of DiffNeuSim's R14 run (case millard_m0/src356), in case order = env model order = policy "
                    "action order. son6_millard2012 holds the <millard2012> attribute values.",
        case_bin_sha256=inputs.entry("body", "case_bin")["sha256"],
        body_file_sha256=inputs.entry("body", "body_file")["sha256"],
        units="SI; angles rad; vmax in l_opt/s; positions in metres in the named body's frame",
        frames="pos_in_jmodel_body: the unfused .jmodel body (its 156-body tree); pos_in_moving_body: the body after fuse_fixed_bodies "
               "(fuse_fixed_bodies), which is the frame the case (the engine) used; the two are the same point.",
        activation=dict(tau_act=0.01, tau_deact=0.04, tausmooth=0.1, note="MuJoCo muscle dynamics with smoothing width 0.1 (<millard2012 tausmooth>)"),
        timestep=0.002,
        muscles=out,
    )
    BUILD.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(doc, indent=1))
    print(f"wrote {OUT}: {nm} muscles, {sum(o['own_passive_curve'] for o in out)} own passive curves, "
          f"{sum(len(o['path']) for o in out)} sites, {sum(e['kind'] == 'moving' for o in out for e in o['path'])} moving")
    return doc


if __name__ == "__main__":
    build()
