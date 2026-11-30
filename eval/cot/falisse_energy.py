"""Falisse et al. 2019's metabolic energy rate, transcribed line by line from their released code, plus the inputs mapped onto our 290-muscle
model.

SOURCE: github.com/antoinefalisse/3dpredictsim at 84eb62fbf0 (the 2019 release; identical to HEAD 5fa3929fa9 for this function apart from
one comment line):
  - MetabolicEnergy/getMetabolicEnergySmooth2004all.m: the smooth Bhargava 2004 model, every line below cites its block
  - OCP/PredSim_all.m: the call passes the ACTIVATIONS as the excitations, b = 10, and the COT = trapz(energy_model) / body mass / pelvis distance
  - MuscleModel/ForceEquilibrium_FtildeState_all_tendon.m:19: massM = F_max l_opt 1059.7 / (tension 1e6)
  - MetabolicEnergy/getSlowTwitchRatios.m: pctST per muscle (Uchida et al. 2016; 0.5 where no data)
  - MetabolicEnergy/getSpecificTensions.m: their sigma (only the registered "transplant" sensitivity uses it; A2)
PAPER vs CODE: the paper says the maintenance heat has no length dependence; the code multiplies it by lM~ (length_dep="code", the primary);
length_dep="text" sets the factor to 1 (a sensitivity).

Units: forces N, velocities m/s with vM > 0 LENGTHENING (theirs and ours), masses kg, rates W. Arrays [..., M] (muscles last).
  uv run --no-project --with numpy python -I falisse_energy.py      (the self-test)"""
import math
import pathlib
import re

import numpy as np

RHO = 1059.7            # kg/m^3, ForceEquilibrium_FtildeState_all_tendon.m:19 (the .m header comment's 1058.7 is not what the code uses)
BASAL_COEF, BASAL_EXP = 1.2, 1.0     # getMetabolicEnergySmooth2004all.m "Energy model": OpenSim defaults
B_SMOOTH = 10.0                       # PredSim_all.m passes b = 10 in every call

# getSlowTwitchRatios.m (Uchida 2016), right side, their names
PCTST_FALISSE = {
    "glut_med1": 0.55, "glut_med2": 0.55, "glut_med3": 0.55, "glut_min1": 0.55, "glut_min2": 0.55, "glut_min3": 0.55, "semimem": 0.4925,
    "semiten": 0.425, "bifemlh": 0.5425, "bifemsh": 0.529, "sar": 0.50, "add_mag1": 0.552, "add_mag2": 0.552, "add_mag3": 0.552, "tfl": 0.50,
    "pect": 0.50, "grac": 0.50, "glut_max1": 0.55, "glut_max2": 0.55, "glut_max3": 0.55, "iliacus": 0.50, "psoas": 0.50, "quad_fem": 0.50,
    "gem": 0.50, "peri": 0.50, "rect_fem": 0.3865, "vas_med": 0.503, "vas_int": 0.543, "vas_lat": 0.455, "med_gas": 0.566, "lat_gas": 0.507,
    "soleus": 0.803, "tib_post": 0.60, "flex_dig": 0.60, "flex_hal": 0.60, "tib_ant": 0.70, "per_brev": 0.60, "per_long": 0.60,
    "per_tert": 0.75, "ext_dig": 0.75, "ext_hal": 0.75, "ercspn": 0.60, "intobl": 0.56, "extobl": 0.58, "add_long": 0.50, "add_brev": 0.50}

# our stem (Rajagopal naming + the lumbar model) -> their muscle; every one of our 145 stems is named here or in TRUNK_RULES
LEG_MAP = {
    "addbrev": "add_brev", "addlong": "add_long", "addmagProx": "add_mag1", "addmagMid": "add_mag2", "addmagDist": "add_mag3",
    "addmagIsch": "add_mag3", "bflh": "bifemlh", "bfsh": "bifemsh", "edl": "ext_dig", "ehl": "ext_hal", "fdl": "flex_dig", "fhl": "flex_hal",
    "gaslat": "lat_gas", "gasmed": "med_gas", "glmax1": "glut_max1", "glmax2": "glut_max2", "glmax3": "glut_max3", "glmed1": "glut_med1",
    "glmed2": "glut_med2", "glmed3": "glut_med3", "glmin1": "glut_min1", "glmin2": "glut_min2", "glmin3": "glut_min3", "grac": "grac",
    "iliacus": "iliacus", "perbrev": "per_brev", "perlong": "per_long", "piri": "peri", "psoas": "psoas", "recfem": "rect_fem",
    "sart": "sar", "semimem": "semimem", "semiten": "semiten", "soleus": "soleus", "tfl": "tfl", "tibant": "tib_ant", "tibpost": "tib_post",
    "vasint": "vas_int", "vaslat": "vas_lat", "vasmed": "vas_med"}
# trunk: their three trunk actuators; QL and rectus abdominis have no counterpart -> their own "0.5 where no data" rule
TRUNK_RULES = [(r"^EO\d$", "extobl"), (r"^IO\d$", "intobl"), (r"^(IL_|LTpL_|LTpT_|MF_)", "ercspn"), (r"^Ps_", "psoas"),
               (r"^QL_", None), (r"^rect_abd$", None)]


def stem(name):
    b, _, s = name.rpartition("_")
    assert s in ("r", "l"), name
    return b


def falisse_counterpart(name):
    """(their muscle name or None, how): the map used for pctST (and for the sigma transplant sensitivity)"""
    s = stem(name)
    if s in LEG_MAP:
        return LEG_MAP[s], "leg map"
    hits = [(pat, f) for pat, f in TRUNK_RULES if re.search(pat, s)]
    assert len(hits) == 1, (name, hits)
    return hits[0][1], f"trunk rule {hits[0][0]}"


def pctst_for(names):
    out, how = [], []
    for n in names:
        f, h = falisse_counterpart(n)
        out.append(PCTST_FALISSE[f] if f is not None else 0.5)
        how.append(h if f is not None else "no counterpart: 0.5 (their rule)")
    return np.array(out), how


def rajagopal2016_table(osim_path):
    """{muscle: (F_max, l_opt)} from Rajagopal2016.osim (the source values, not projected)"""
    t = pathlib.Path(osim_path).read_text()
    out = {}
    for m in re.finditer(r'<Millard2012EquilibriumMuscle name="([^"]+_[rl])">(.*?)</Millard2012EquilibriumMuscle>', t, re.S):
        s = m.group(2)
        g = lambda k: float(re.search(r"<%s>([^<]+)<" % k, s).group(1))   # noqa: E731
        out[m.group(1)] = (g("max_isometric_force"), g("optimal_fiber_length"))
    return out


def real_masses(names, F_max, l_opt, r16, trunk_sigma_mpa):
    """A2: leg muscles = Rajagopal 2016's F_max l_opt rho / 0.6 MPa (= the Handsfield volume x rho); the others = our F_max l_opt rho / sigma
    with sigma one of the two bounds (0.25 or 0.6 MPa), never invented"""
    assert trunk_sigma_mpa in (0.25, 0.6), trunk_sigma_mpa
    m, src = [], []
    for n, F, lo in zip(names, F_max, l_opt):
        if stem(n) in LEG_MAP:
            F16, l16 = r16[n]
            m.append(F16 * l16 * RHO / 0.6e6); src.append("Rajagopal 2016 / 0.6 MPa")
        else:
            m.append(F * lo * RHO / (trunk_sigma_mpa * 1e6)); src.append(f"ours / {trunk_sigma_mpa} MPa (bound)")
    return np.array(m), src


def bhargava_falisse2019(exc, act, lMtilde, vM, Fce, Fpass, musclemass, pctst, Fiso, Fmax, modelmass, b=B_SMOOTH, length_dep="code"):
    """getMetabolicEnergySmooth2004all.m, line by line. Returns (energy_total [..., M], Adot, Mdot, Sdot, Wdot, energy_model [...])."""
    assert length_dep in ("code", "text"), length_dep
    # %% Parameters
    pctft = 1.0 - pctst
    # %% Twitch excitations
    st_e = pctst * np.sin(math.pi / 2 * exc)
    ft_e = pctft * (1.0 - np.cos(math.pi / 2 * exc))
    # %% Activation heat rate
    decay_function_value = 1.0
    Adot = musclemass * decay_function_value * ((40.0 * st_e) + (133.0 * ft_e))
    # %% Maintenance heat rate
    fiber_length_dep = lMtilde if length_dep == "code" else 1.0
    Mdot = musclemass * fiber_length_dep * ((74.0 * st_e) + (111.0 * ft_e))
    # %% Shortening heat rate
    F_iso = act * Fiso * Fmax
    fiber_force_total = Fce + Fpass
    alpha = (0.16 * F_iso) + (0.18 * fiber_force_total)
    vM_pos = 0.5 + 0.5 * np.tanh(b * vM)
    vM_neg = 1.0 - vM_pos
    alpha = alpha + (-alpha + 0.157 * fiber_force_total) * vM_pos
    Sdot = -alpha * vM
    # %% Mechanical work rate: no negative mechanical work allowed
    Wdot = -Fce * vM * vM_neg
    # %% Total power is non-negative: if necessary, increase the shortening heat rate
    Edot_W_beforeClamp = Adot + Mdot + Sdot + Wdot
    Edot_Wkg_beforeClamp_neg = 0.5 + (0.5 * np.tanh(b * (-Edot_W_beforeClamp)))
    Sdot = Sdot - Edot_W_beforeClamp * Edot_Wkg_beforeClamp_neg
    # %% The total heat rate is not allowed to drop below 1 (W/kg)
    totalHeatRate = (Adot + Mdot + Sdot) / musclemass
    totalHeatRate = totalHeatRate + (-totalHeatRate + 1.0) * (0.5 + 0.5 * np.tanh(b * (1.0 - totalHeatRate)))
    totalHeatRate = totalHeatRate * musclemass
    # %% Total metabolic energy rate
    energy_total = totalHeatRate + Wdot
    # %% Energy model
    energy_model = BASAL_COEF * modelmass ** BASAL_EXP + energy_total.sum(axis=-1)
    return energy_total, Adot, Mdot, Sdot, Wdot, energy_model


def _reference_nonsmooth(exc, act, lMtilde, vM, Fce, Fpass, musclemass, pctst, Fiso, Fmax, modelmass):
    """An independent, non-smooth reading of the same model (the b -> infinity limit), written from the .m's comments, for the self-test."""
    st_e, ft_e = pctst * np.sin(math.pi / 2 * exc), (1 - pctst) * (1 - np.cos(math.pi / 2 * exc))
    A = musclemass * (40 * st_e + 133 * ft_e)
    M = musclemass * lMtilde * (74 * st_e + 111 * ft_e)
    F = Fce + Fpass
    alpha = np.where(vM > 0, 0.157 * F, 0.16 * act * Fiso * Fmax + 0.18 * F)
    S = -alpha * vM
    W = np.where(vM < 0, -Fce * vM, 0.0)
    tot = A + M + S + W
    S = np.where(tot < 0, S - tot, S)
    heat = np.maximum((A + M + S) / musclemass, 1.0) * musclemass
    e = heat + W
    return e, BASAL_COEF * modelmass + e.sum(axis=-1)


def self_test():
    # hand case: 1 kg, pctST 0.5, exc = act = 1, isometric at l_opt: A = 40 x 0.5 + 133 x 0.5 = 86.5; M = 74 x 0.5 + 111 x 0.5 = 92.5;
    # S = W = 0; total 179 W (the clamps inactive); energy_model = 1.2 x 70 + 179 = 263
    e, A, M, S, W, em = bhargava_falisse2019(np.array([1.0]), np.array([1.0]), np.array([1.0]), np.array([0.0]), np.array([1000.0]),
                                             np.array([0.0]), np.array([1.0]), np.array([0.5]), np.array([1.0]), np.array([1000.0]), 70.0)
    assert np.allclose([A[0], M[0], S[0], W[0], e[0], em], [86.5, 92.5, 0.0, 0.0, 179.0, 263.0], atol=1e-9), (A, M, S, W, e, em)
    # the smooth model against the independent non-smooth reading, away from the switches (|vM| >= 0.5 m/s: tanh(5) = 0.99991)
    rng = np.random.default_rng(20261122)
    n, m = 400, 7
    exc = rng.uniform(0, 1, (n, m)); act = rng.uniform(0.01, 1, (n, m)); lM = rng.uniform(0.6, 1.4, (n, m))
    vM = rng.choice([-1, 1], (n, m)) * rng.uniform(0.5, 1.5, (n, m)); Fmax = rng.uniform(200, 3000, m); Fiso = rng.uniform(0.2, 1, (n, m))
    Fce = act * Fiso * Fmax * rng.uniform(0.3, 1.4, (n, m)); Fpass = rng.uniform(0, 200, (n, m)); mass = rng.uniform(0.05, 1.5, m)
    pst = rng.uniform(0.3, 0.8, m)
    e1, *_, em1 = bhargava_falisse2019(exc, act, lM, vM, Fce, Fpass, mass, pst, Fiso, Fmax, 80.0, b=1e4)
    e2, em2 = _reference_nonsmooth(exc, act, lM, vM, Fce, Fpass, mass, pst, Fiso, Fmax, 80.0)
    assert np.allclose(e1, e2, rtol=1e-9, atol=1e-6) and np.allclose(em1, em2, rtol=1e-9), np.abs(e1 - e2).max()
    e3, *_, em3 = bhargava_falisse2019(exc, act, lM, vM, Fce, Fpass, mass, pst, Fiso, Fmax, 80.0)       # b = 10, their smoothing
    rel = np.abs(em3 - em2) / em2
    # the maps
    for s in list(LEG_MAP):
        assert LEG_MAP[s] in PCTST_FALISSE, s
    assert len(LEG_MAP) == 40
    print(f"SELF-TEST PASS: hand case 86.5 / 92.5 / 0 / 0 -> 179 W, energy_model 263 W; smooth (b = 1e4) = the non-smooth reading on "
          f"{n} x {m} samples to 1e-9; their b = 10 differs from the non-smooth limit by median {np.median(rel):.2e}, max {rel.max():.2e} "
          f"(relative, |vM| >= 0.5 m/s)")


if __name__ == "__main__":
    self_test()
