"""Foot loading from the vertical ground reaction: the force-plate event rule of the paper's gait readers. FORCE_THR, HOLD_S, FILL_S,
STANCE_PEAK_BW, _runs(), loaded() and body_weight() of the paper's fb_contact.py (development code, not shipped), copied unchanged; its
sphere-height contact model (foot_force, strikes) is left out, since the readers feed loaded() the engine's own contact forces.
"""
import numpy as np

FORCE_THR = 20.0          # N, the force-plate event threshold
HOLD_S = 0.10             # s, a loaded blip shorter than this inside swing is removed (a scuff, a skim)
FILL_S = 0.05             # s, an unloaded gap shorter than this inside stance is filled (a heel bounce)
STANCE_PEAK_BW = 0.25     # a contact run is a STANCE only if its force peaks above this share of body weight


def _runs(x):
    """[(value, start, end)] of the runs of a boolean array, end exclusive."""
    edges = np.flatnonzero(x[1:] != x[:-1]) + 1
    starts = np.r_[0, edges]
    ends = np.r_[edges, len(x)]
    return [(bool(x[a]), int(a), int(b)) for a, b in zip(starts, ends)]


def loaded(F, dt, bw, thr=FORCE_THR, hold_s=HOLD_S, fill_s=FILL_S, peak_bw=STANCE_PEAK_BW):
    """Boolean loaded state: the force above `thr`, cleaned of short runs. First an unloaded gap shorter than fill_s BETWEEN
    two loaded runs is filled (a heel bounce: ~30 ms), then a loaded blip shorter than hold_s between two unloaded runs is
    removed (a scuff, a skim), and a loaded run whose force never reaches peak_bw x body weight is dropped (an early-swing toe
    drag: measured 2026-10-06, stance runs peak at 1.1-1.8 BW on seven gaits, skims at 0.02-0.04, the MyoAssist imitation's toe
    drags at <= 0.10, and those drags double-counted its steps 100 -> 151 per min). The two widths differ on purpose: a late-swing SKIM (2026-10-01, `_e2000_fk_lat20_l2_s1`: the
    foot dips to 4.2 mm, rises to 9.7 mm and lands ~110 ms later; the later touch is the real landing) leaves an
    unloaded gap of 50-100 ms, which must NOT be filled, or the skim becomes the strike. A short run at either end of the
    record is left as it is (it may be the start of a longer one)."""
    F = np.asarray(F)
    on = F > thr
    for val, w in ((False, fill_s), (True, hold_s)):    # fill bounces, then remove blips
        n = max(1, int(round(w / dt)))
        out = on.copy()
        r = _runs(on)
        for i, (v, a, b) in enumerate(r):
            if v == val and 0 < i < len(r) - 1 and b - a < n:
                out[a:b] = not val
        on = out
    for v, a, b in _runs(on):                            # a toe drag / scuff carries 2-10% BW, a stance 110-180%
        if v and F[a:b].max() < peak_bw * bw:
            on[a:b] = False
    return on


def body_weight(jm):
    return 9.81 * sum(float(b.get("mass", 0.0)) for b in jm["bodies"])
