"""Jump height and flight time from the bodies' world poses: FEET, foot_index() and metrics() of the paper's jump scorer
(jump_metrics.py of the training code, not public), copied unchanged; its command-line reader of render
files is left out.

Height: the pelvis's peak height above its standing height (the median over the record's first 0.5 s). Flight: the time
every foot body (calcn_l / calcn_r / toes_l / toes_r) is more than CLEAR above its own standing height, in contiguous
segments longer than 50 ms. Contact is read from the bodies' heights, not from contact forces (a geometric proxy). The
feet are found by their meshes (calcn = {l,r}_foot.stl, toes = {l,r}_bofoot.stl).
"""
import numpy as np

FEET = ("l_foot.stl", "r_foot.stl", "l_bofoot.stl", "r_bofoot.stl")      # calcn_l, calcn_r, toes_l, toes_r


def foot_index(bodies, mesh):
    hits = [i for i, b in enumerate(bodies) if any(g.get("file", "").endswith("/" + mesh) for g in b["geoms"])]
    assert len(hits) == 1, (mesh, hits)
    return hits[0]


def metrics(z_pelvis, z_feet, dt, clear):
    n0 = max(1, int(0.5 / dt))
    stand = float(np.median(z_pelvis[:n0]))
    feet0 = np.median(z_feet[:n0], axis=0)
    air = (z_feet > feet0[None, :] + clear).all(axis=1)
    segs, i = [], 0
    while i < len(air):
        if air[i]:
            j = i
            while j < len(air) and air[j]:
                j += 1
            if (j - i) * dt > 0.05:
                segs.append((round(i * dt, 3), round((j - i) * dt, 3)))
            i = j
        else:
            i += 1
    k = int(np.argmax(z_pelvis))
    return dict(rise_m=round(float(z_pelvis[k] - stand), 3), at_s=round(k * dt, 2), flights=segs,
                flight_total_s=round(sum(s[1] for s in segs), 3))
