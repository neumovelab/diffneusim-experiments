"""Walk / run class from the COM's gravitational potential and forward kinetic energy.

Falisse et al. 2019 Sec. 2.5 and supplement Fig. S1 (ref. Bramble and Lieberman 2004): E_p and E_fk out of phase = walk, in phase ("maxima
occurring close in time") = run. PROTOCOL_AMENDMENTS.md A1 fixes the read:
- the dominant frequency f_step of the de-trended E_p in 1.0-6.0 Hz (the STEP frequency: two E_p maxima per gait cycle);
- the cross-spectrum phase of E_p and E_fk at that bin (Hann window);
- RUN if |dphi| < 90 deg, WALK otherwise.
Secondary: the Pearson r of the de-trended signals.

E_p = m g z_com; E_fk = 1/2 m v_f^2, where v_f is the COM velocity (central difference) along the window's mean horizontal travel
direction."""
import numpy as np

G = 9.81


def ep_efk(com, dt, mass):
    com = np.asarray(com, dtype=np.float64)
    v = np.gradient(com, dt, axis=0)
    d = com[-1, :2] - com[0, :2]
    u = d / np.linalg.norm(d)
    vf = v[:, :2] @ u
    return mass * G * com[:, 2], 0.5 * mass * vf ** 2, vf


def classify(com, dt, mass, band=(1.0, 6.0)):
    ep, efk, vf = ep_efk(com, dt, mass)
    t = np.arange(len(ep))
    a = ep - np.polyval(np.polyfit(t, ep, 1), t)
    b = efk - np.polyval(np.polyfit(t, efk, 1), t)
    w = np.hanning(len(a))
    A, B = np.fft.rfft(a * w), np.fft.rfft(b * w)
    f = np.fft.rfftfreq(len(a), dt)
    sel = (f >= band[0]) & (f <= band[1])
    assert sel.any(), "window too short for the band"
    k = np.flatnonzero(sel)[np.argmax(np.abs(A[sel]))]
    dphi = float(np.degrees(np.angle(A[k] * np.conj(B[k]))))
    r = float(np.corrcoef(a, b)[0, 1])
    return dict(cls="run" if abs(dphi) < 90.0 else "walk", dphi_deg=dphi, f_step_hz=float(f[k]), pearson_r=r,
                ep_amp_j=float(a.std() * np.sqrt(2)), efk_amp_j=float(b.std() * np.sqrt(2)), v_mean=float(vf.mean()))


def self_test():
    dt, m = 0.01, 80.0
    t = np.arange(0, 5, dt)
    fs = 3.0
    # walk: the COM height peaks at mid-stance while the forward speed dips there (out of phase)
    z_w = 0.95 + 0.02 * np.cos(2 * np.pi * fs * t)
    x_w = 1.3 * t - (0.05 / (2 * np.pi * fs)) * np.sin(2 * np.pi * fs * t)      # v = 1.3 - 0.05 cos: minimum when z is maximum
    c = classify(np.stack([x_w, 0 * t, z_w], 1), dt, m)
    assert c["cls"] == "walk" and abs(abs(c["dphi_deg"]) - 180) < 5 and abs(c["f_step_hz"] - fs) < 0.25, c
    # run: height and forward speed both dip at mid-stance (in phase)
    z_r = 0.95 + 0.03 * np.cos(2 * np.pi * fs * t)
    x_r = 3.0 * t + (0.1 / (2 * np.pi * fs)) * np.sin(2 * np.pi * fs * t)       # v = 3 + 0.1 cos: maximum when z is maximum
    c2 = classify(np.stack([x_r, 0 * t, z_r], 1), dt, m)
    assert c2["cls"] == "run" and abs(c2["dphi_deg"]) < 5 and c2["pearson_r"] > 0.9, c2
    print(f"SELF-TEST PASS: synthetic walk dphi {c['dphi_deg']:.1f} deg (r {c['pearson_r']:.2f}), synthetic run dphi {c2['dphi_deg']:.1f} deg "
          f"(r {c2['pearson_r']:.2f}), f_step {c['f_step_hz']:.2f} / {c2['f_step_hz']:.2f} Hz")


if __name__ == "__main__":
    self_test()
