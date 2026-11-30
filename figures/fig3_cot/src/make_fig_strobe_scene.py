"""Fig. 4 alternative (2): the walking and the running policy as
strobes in one perspective scene each, the camera 24 degrees off the side view and slightly above so the body comes
toward the viewer, six ghosts at equal 10 % steps over 0 to 50 % of the gait cycle (from the contact events), older
ghosts at alpha 0.45 rising to 1, and the ghosts spaced further apart than their true advance by the smallest extra
offset that keeps body overlap below 0.5 % (logged per ghost in the CSV; data/renders/strobe_scene_v2_1124, README
there). The renders carry no text; each is cropped to its content.

Run: uv run --no-project --with numpy,pillow python -I make_fig_strobe_scene.py
Output: paper/figures/fig_strobe_walk_sprint.png (the walking policy in the near lane and the elastic sprint with
Bolt's reward reconstructed in the far lane, 4.5 m apart, one start line, one render; the separate walk and run renders
of the same folder are no longer used)
"""
import csv
import hashlib
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
D = HERE / "data" / "renders" / "strobe_scene_v2_1124"
SUMS = dict(reversed(l.replace("*", "").split(maxsplit=1)) for l in (D / "SHA256SUMS").read_text().splitlines())
JOBS = (("fig4_alt_walk_sprint", "fig_strobe_walk_sprint.png"),   # walk and sprint in one scene
        ("walk6_extra0p55_notext", "fig_strobe_walk.png"),          # walking alone, Fig. 4a
        ("run6_extra0p50_notext", "fig_strobe_run.png"))            # running, Fig. 5a

for stem, out in JOBS:
    for f in (f"{stem}.png", f"{stem}.csv"):
        assert hashlib.sha256((D / f).read_bytes()).hexdigest() == SUMS[f], f
    im = Image.open(D / f"{stem}.png").convert("RGB")
    a = np.asarray(im).astype(float)
    ink = a.min(axis=2) < 200
    rws, cls = np.flatnonzero(ink.mean(axis=1) > 0.0005), np.flatnonzero(ink.mean(axis=0) > 0.0005)
    pad = 16
    box = (max(cls[0] - pad, 0), max(rws[0] - pad, 0), min(cls[-1] + pad, a.shape[1]), min(rws[-1] + pad, a.shape[0]))
    im.crop(box).save(HERE.parent / out)
    rows = list(csv.DictReader(open(D / f"{stem}.csv", encoding="utf8")))
    keys = rows[0].keys()
    t = [float(r["t"]) for r in rows]
    for lane in sorted({r.get("lane", r.get("group")) for r in rows}):
        L = [r for r in rows if r.get("lane", r.get("group")) == lane]
        x = [float(r["true_x_m"] if "true_x_m" in r else r["world_x"]) for r in L]
        ex = float(L[1]["extra_offset_m"]) - float(L[0]["extra_offset_m"])
        print(f"{out} {lane}: crop {box}; {len(L)} ghosts at t {', '.join(r['t'] for r in L)} s; true advance "
              f"{(x[-1] - x[0]) / (len(x) - 1):.3f} m per ghost, extra {ex:.2f} m")
