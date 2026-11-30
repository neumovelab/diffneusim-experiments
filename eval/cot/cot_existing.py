"""The protocol's COT and walk / run read of one start (2026-11-22; the paper's per-start COT read, cot_cell.py's one_start). This is the test of the analysis
code before any PCOT cell returns. Every number here is labelled "existing, not protocol" (PROTOCOL.md Section 7).

Per cell (a capture rec/ dir: *_start{w}_read.npz from energy_read.py, *_start{w}_energy.npz from the capture):
  COT_F    Falisse-code Bhargava (falisse_energy.bhargava_falisse2019: activations as excitations, decay 1, maintenance x lM~, no negative
           work, the clamps, basal 1.2 W/kg) with A2's masses (legs: Rajagopal 2016 F_max l_opt rho / 0.6 MPa; trunk at the 0.6 MPa bound)
           and Falisse's pctST map. Also: the trunk at the 0.25 MPa bound; the paper-text variant (maintenance factor 1); the reward
           table's masses (sensitivity).
  inputs   lM~ = l_ce / l_opt; vM = v_ce; Fce = F_ce_act; Fpass = F_fib - F_ce_act - F_max beta v_ce / (v_max l_opt) (the energy budget's
           split; beta = each muscle's fiber_damping in the SRC model); Fiso = f_L; F_max as recorded
  window   energy_read's 5-s window (control steps 500-1000, 2,500 substeps); COT = mean(energy_model) / (body mass x COM speed), the
           speed = energy_read's COM distance over its 4.99 s
           (whole-stride integration comes with the strike read; here the full window, labelled)
  class    gait_class.classify on the capture's COM, the same window
  uv run --no-project --with numpy python -I cot_existing.py SRC_JMODEL RAJAGOPAL2016_OSIM OUT.csv"""
# eval/: copied unchanged from the paper's analysis (cot_existing.py), except this note, the docstring's first line, the list of
# local capture folders (CELLS) and main(), which read those folders; load_model_tables and one_start are the code that ran.

import csv
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import falisse_energy as FE  # noqa: E402
import gait_class as GC  # noqa: E402

def load_model_tables(src_jmodel, osim):
    jm = json.load(open(src_jmodel))
    model = {m["name"]: m for m in jm["muscles"]}
    return model, FE.rajagopal2016_table(osim)


def one_start(read_path, energy_path, model, r16, table, body_mass, strikes=None):
    """strikes: the SAME rollout's right-foot strike control frames (pcot_grf_read.py on the capture records): when given, the COT is ALSO
    integrated over whole right strides (first to last strike inside frames 500-998), PROTOCOL.md Section 3's COT formula (cot_*_strides)."""
    d = np.load(read_path)
    names = [str(n) for n in d["names"]]
    assert all(n in model for n in names), "a muscle missing from the SRC model"
    F_max, l_opt, v_max = (d[k].astype(np.float64) for k in ("F_max", "l_opt", "v_max"))
    assert np.allclose(F_max, [float(model[n]["max_isometric_force"]) for n in names], rtol=1e-6), "F_max differs from the SRC model"
    beta = np.array([float(model[n]["fiber_damping"]) for n in names])
    a, l_ce, v_ce = (d[k].astype(np.float64) for k in ("a", "l_ce", "v_ce"))
    F_fib, F_ce, f_L = (d[k].astype(np.float64) for k in ("F_fib", "F_ce_act", "f_L"))
    F_d = F_max * beta * v_ce / (v_max * l_opt)
    F_p = F_fib - F_ce - F_d
    pst, _ = FE.pctst_for(names)
    out, comp = {}, {}
    for tag, sig, ld in (("F", 0.6, "code"), ("F_trunk025", 0.25, "code"), ("F_text", 0.6, "text")):
        m, _ = FE.real_masses(names, F_max, l_opt, r16, sig)
        _, A_, M_, S_, W_, em = FE.bhargava_falisse2019(a, a, l_ce / l_opt, v_ce, F_ce, F_p, m, pst, f_L, F_max, body_mass, length_dep=ld)
        out[tag] = em
        if tag == "F":   # the primary's energy components (A / M / S / W kept per run), W summed over muscles, window means
            comp = dict(F_A_W=float(A_.sum(-1).mean()), F_M_W=float(M_.sum(-1).mean()), F_S_W=float(S_.sum(-1).mean()), F_W_W=float(W_.sum(-1).mean()),
                        F_basal_W=1.2 * body_mass, F_total_W=float(em.mean()))
    # our earlier Bhargava 2004 / Umberger 2003 (energy_models.py via cot_runs.py, unchanged): net, at the reward table's masses
    # (0.25 MPa) and at the model's 0.6 MPa (masses x 0.25 / 0.6, cot_runs_mass.py's rule)
    import cot_runs as CR
    tab06 = {n: dict(r, mass_kg=str(float(r["mass_kg"]) * 0.25 / 0.6)) for n, r in table.items()}
    for mtag, tab in (("025", table), ("06", tab06)):
        o = CR.one_start(read_path, energy_path, tab)
        sp = o["speed"]
        comp.update({f"old{mtag}_P_{k}": v for k, v in o.items() if k != "speed"})
        comp.update({f"old{mtag}_cot_{k}": o[k] / (body_mass * sp) for k in ("bhar", "bhar_pos", "umbe", "umbe_pos")})
    m_tab = np.array([float(table[n]["mass_kg"]) for n in names])
    *_, out["F_rewardmass"] = FE.bhargava_falisse2019(a, a, l_ce / l_opt, v_ce, F_ce, F_p, m_tab, pst, f_L, F_max, body_mass)
    speed = float(d["com_dist_m"]) / float(d["com_dt_s"])      # energy_read's COM distance over its 4.99 s (frames 500-999)
    cot = {k: float(v.mean()) / (body_mass * speed) for k, v in out.items()}   # mean metabolic power / (m v)
    cot["basal_share"] = 1.2 / speed / cot["F"]
    m_leg, _ = FE.real_masses(names, F_max, l_opt, r16, 0.6)
    leg = np.array([FE.stem(n) in FE.LEG_MAP for n in names])
    e = np.load(energy_path)
    w0, w1 = (int(x) for x in d["window"])
    dt_ctrl = float(d["com_dt_s"]) / (w1 - w0 - 1)
    assert abs(dt_ctrl - 0.01) < 1e-9 and e["com"].shape[0] >= w1, (dt_ctrl, e["com"].shape)
    # the capture never writes its LAST row (frame 999 is all zeros in every record): classify frames 500-998, and fail on
    # any other unwritten row
    c = e["com"][w0:w1 - 1]
    assert (np.abs(e["com"][w1 - 1]).sum() == 0) and (np.abs(c).sum(axis=1) > 0).all() and (c[:, 2] > 0.3).all(), read_path
    cls = GC.classify(c, dt_ctrl, body_mass)
    extra = {}
    if strikes is not None:
        s = np.asarray([int(f) for f in strikes if w0 <= int(f) <= w1 - 2])
        if len(s) < 2:   # PROTOCOL_AMENDMENTS.md A5: a STALL (no whole right stride in the window) has no whole-stride COT; listed, never hidden
            return dict(speed=speed, **{f"cot_{k}": v for k, v in cot.items()}, **comp, mass_leg=float(m_leg[leg].sum()), mass_trunk06=float(m_leg[~leg].sum()),
                        **cls, **{f"cot_{k}_strides": None for k in out}, speed_strides=None, n_right_strides_used=0, stall=True)
        nsub = len(a) // (w1 - w0)
        assert nsub * (w1 - w0) == len(a), (len(a), w0, w1)
        s0, s1 = int(s[0]), int(s[-1])
        u = (e["com"][w1 - 2, :2] - e["com"][w0, :2]); u = u / np.linalg.norm(u)
        dist = float((e["com"][s1, :2] - e["com"][s0, :2]) @ u)
        dt_sub = float(d["dt_sub"])
        for k, v in out.items():
            extra[f"cot_{k}_strides"] = float(v[(s0 - w0) * nsub:(s1 - w0) * nsub].sum()) * dt_sub / (body_mass * dist)
        extra.update(speed_strides=dist / ((s1 - s0) * dt_ctrl), n_right_strides_used=int(len(s) - 1), stride_window_frames=[s0, s1], stall=False)
    return dict(speed=speed, **{f"cot_{k}": v for k, v in cot.items()}, **comp, mass_leg=float(m_leg[leg].sum()), mass_trunk06=float(m_leg[~leg].sum()), **cls, **extra)
