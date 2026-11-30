"""Muscle metabolic energy of a recorded rollout: Bhargava et al. 2004 and Umberger et al. 2003.

Equations and constants are taken from the original papers (read 2026-11-21), cross-checked with Koelewijn et al. 2019,
S1 Appendix:
- Bhargava, Pandy and Anderson 2004, J Biomech 37:81-88: Eqs. (2)-(12), Table 1 (human muscle constants), Fig. 2 (length
  dependence of maintenance heat), tau_phi = 45 ms, t_stim = time the muscle has been excited above 10 %.
- Umberger, Gerritsen and Martin 2003, CMBBE 6:99-111: Eqs. (8)-(18); V_CE(MAX) = 12 l_opt/s with FT 2.5 times ST;
  the ST shortening term capped at alpha_S(ST) V_CE(MAX-ST) = 100 W/kg; total heat rate not below 1.0 W/kg; S = 1.5.
  The 2010 lengthening update (Umberger 2010, electronic supplement) is NOT applied: that supplement was not read.

Conventions: v_ce > 0 when the fibre lengthens (as in the engine's records); every rate is in W per muscle unless named
per kilogram. The CE force is the active contractile force F_ce = F_max a f_L f_V; F_iso = F_max a f_L; f_L is the
normalized active force-length value. Basal metabolic rate is not included (net cost of the muscles).

Two variants of each model: with negative work subtracted (the papers' form) and with the work rate floored at zero.
"""
import numpy as np

# Bhargava et al. 2004, Table 1, human muscle (W/kg)
B_A_FAST, B_A_SLOW = 133.0, 40.0
B_M_FAST, B_M_SLOW = 111.0, 74.0
B_TAU_PHI = 0.045          # s
B_STIM_ON = 0.10           # excitation above which t_stim counts

# Umberger et al. 2003
U_VMAX_FT = 12.0           # l_opt/s
U_VMAX_ST = U_VMAX_FT / 2.5
U_ALPHA_ST = 4 * 25 / U_VMAX_ST      # Eq. (9), J/kg per (l_opt/s)
U_ALPHA_FT = 1 * 153 / U_VMAX_FT     # Eq. (10)
U_ALPHA_L = 4 * U_ALPHA_ST           # Eq. (12)
U_S = 1.5                            # aerobic scaling
U_HEAT_FLOOR = 1.0                   # W/kg


def bhargava_length_factor(l_norm):
    """Fig. 2: 0.5 below 0.5 l_opt, rising to 1 at l_opt, falling to 0 at 1.5 l_opt."""
    return np.select([l_norm <= 0.5, l_norm <= 1.0, l_norm <= 1.5], [0.5, l_norm, -2.0 * l_norm + 3.0], 0.0)


def stim_time(u, dt):
    """Time each muscle has been excited above 10 %, reset when it drops below; counted from the first sample."""
    t = np.zeros_like(u)
    run = np.zeros(u.shape[1])
    for k in range(u.shape[0]):
        run = np.where(u[k] > B_STIM_ON, run + dt, 0.0)
        t[k] = run
    return t


def bhargava(u, a, l_ce, v_ce, F_ce, F_iso, m, f_ft, l_opt, dt, t_stim=None):
    """Per-substep rates [N, M] in W: activation, maintenance, shortening/lengthening, work.

    t_stim: the stimulation time per sample, when the excitation history starts before the samples given."""
    u_f = 1.0 - np.cos(0.5 * np.pi * u)
    u_s = np.sin(0.5 * np.pi * u)
    if t_stim is None:
        t_stim = stim_time(u, dt)
    phi = 0.06 + np.exp(-t_stim * u / B_TAU_PHI)
    f_sl = 1.0 - f_ft
    A = phi * m * (B_A_FAST * f_ft * u_f + B_A_SLOW * f_sl * u_s)
    M = bhargava_length_factor(l_ce / l_opt) * m * (B_M_FAST * f_ft * u_f + B_M_SLOW * f_sl * u_s)
    alpha = np.where(v_ce <= 0.0, 0.16 * F_iso + 0.18 * F_ce, 0.157 * F_ce)
    S = -alpha * v_ce
    W = -F_ce * v_ce
    return A, M, S, W


def umberger(u, a, l_ce, v_ce, F_ce, f_L, m, f_ft, l_opt):
    """Per-substep heat rate (W/kg, floored at 1.0) and work rate (W/kg), [N, M]."""
    pct_ft = 100.0 * f_ft
    h_am = 1.28 * pct_ft + 25.0
    A = np.where(u > a, u, 0.5 * (u + a))
    A_am = A ** 0.6
    v_n = v_ce / l_opt
    short = v_n <= 0.0
    st_term = np.minimum(-U_ALPHA_ST * v_n * (1.0 - f_ft), U_ALPHA_ST * U_VMAX_ST)
    sl_short = (st_term - U_ALPHA_FT * v_n * f_ft) * (A ** 2) * U_S
    sl_long = U_ALPHA_L * v_n * A * U_S
    sl = np.where(short, sl_short, sl_long)
    long_fibre = l_ce > l_opt
    am = np.where(long_fibre, (0.4 * h_am + 0.6 * h_am * f_L), h_am) * A_am * U_S
    sl = np.where(long_fibre, sl * f_L, sl)
    heat = np.maximum(am + sl, U_HEAT_FLOOR)
    work = -F_ce * v_ce / m
    return heat, work


def totals(rates_w, keep_negative_work=True):
    """Sum over muscles and average over time; rates_w is a dict of [N, M] arrays in W, with 'work' separate."""
    work = rates_w["work"] if keep_negative_work else np.maximum(rates_w["work"], 0.0)
    heat = sum(v for k, v in rates_w.items() if k != "work")
    return float((heat + work).sum(axis=1).mean())


def self_test():
    """Isometric checks against the papers' stated values."""
    one = np.ones((1, 1))
    # Umberger: 50 % FT at full activation, optimal length, isometric: h_AM S = (1.28 * 50 + 25) * 1.5 = 133.5 W/kg
    h, w = umberger(one, one, one, 0 * one, one, one, one, 0.5 * one, one)
    assert abs(h[0, 0] - 133.5) < 1e-9 and w[0, 0] == 0.0, (h, w)
    # Bhargava: 1 kg, all fast, u = 1 for one 2 ms sample (t_stim = 2 ms), optimal length, isometric
    A, M, S, W = bhargava(one, one, one, 0 * one, one, one, one, one, one, 0.002)
    phi = 0.06 + np.exp(-0.002 / B_TAU_PHI)
    assert abs(A[0, 0] - phi * 133.0) < 1e-9 and abs(M[0, 0] - 111.0) < 1e-9 and S[0, 0] == 0.0, (A, M, S)
    # phi decays to 6 % of its start after long excitation (t_stim = 1 s)
    u = np.ones((500, 1))
    A2, *_ = bhargava(u, u, np.ones_like(u), 0 * u, u, u, np.ones((1, 1)), np.ones((1, 1)), np.ones((1, 1)), 0.002)
    assert abs(A2[-1, 0] - (0.06 + np.exp(-1.0 / B_TAU_PHI)) * 133.0) < 1e-9, A2[-1, 0]
    # Bhargava length factor, Fig. 2
    assert np.allclose(bhargava_length_factor(np.array([0.3, 0.75, 1.0, 1.25, 1.6])), [0.5, 0.75, 1.0, 0.5, 0.0])
    print("self-test passed")


if __name__ == "__main__":
    self_test()
