"""Paper stills of the muscle-body sim2sim: DiffNeuSim's body solid, MuJoCo's as the red translucent ghost laid over it, drawn
by DiffNeuSim's own renderer through the paper video's render engine (the video's look; its folder in PROMO_RENDER),
which is imported, not changed.

  cd <DiffNeuSim's renderer tree>   # the tree the engine drives; PROMO_RENDER, PROMO_RECORDS set
  uv run --no-project --with "moderngl,numpy,pillow,imageio[ffmpeg],scipy,fast-simplification" python make_stills.py OUT_DIR [JOB...]

Jobs: kick_strip, kick_big, hand_strip, hand_big, walk_strip, kick_pair, hand_pair. Each still is one record frame (exact
10 ms rows, no motion blur). A strip is 5 frames from one fixed camera, also joined into one image.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image

R = Path(os.environ["PROMO_RENDER"])
sys.path.insert(0, str(R))
import engine  # noqa: E402
from engine import Layer, Shot, Cam, load_record  # noqa: E402
import shots  # noqa: E402,F401  the shot registry first, as run.py does (shots_open imports it)
from shots_open import _wide_floor, dirvec  # noqa: E402

RECS = Path(os.environ["PROMO_RECORDS"]) / "records_v7"
S2S = RECS / "sim2sim_muscle"
RED = (0.86, 0.12, 0.10)                     # the video's MuJoCo ghost (shots_v7.G1MJ_RED), alpha 0.45, tint 0.75
FPS = 100

MOTIONS = {   # name: (DiffNeuSim record, MuJoCo states, yaw applied (deg; the video's), strip times, big time)
    "kick": (RECS / "B/kick360_ep7620_ema_rec_lce.npz", S2S / "kick360_mujoco.npz", -8.5,
             [0.5, 1.5, 2.55, 3.33, 5.0], 3.33),
    "hand": (RECS / "B/handstand_ep3528_ema_rec_lce.npz", S2S / "handstand_mujoco.npz", -173.8,
             [0.5, 1.75, 3.0, 4.21, 5.5], 4.21),
    "walk": (S2S / "KIT_291_walking03_poses_diffneusim.npz", S2S / "KIT_291_walking03_poses_mujoco.npz", None,
             [0.5, 2.0, 3.5, 5.0, 6.5], None),
}
CAM = dict(phi=-90.0, pitch=8.0, fov=30.0)   # camera on the -y side looking +y, slightly above, as the video's orbit


def exact(s):
    """shot time (sampled at frame centres) -> the record's own 10 ms row times"""
    return np.round(np.asarray(s, np.float64) * FPS - 0.5) / FPS


def placement(dn, yaw_deg):
    """rotate the motion about its first root position by yaw (walk: so it travels along +x) and put that point at x = y = 0"""
    if yaw_deg is None:
        d = dn.q[-1, :2] - dn.q[0, :2]
        yaw_deg = -np.degrees(np.arctan2(d[1], d[0]))
    yw = np.radians(yaw_deg)
    c, s = np.cos(yw), np.sin(yw)
    x0, y0 = dn.q[0, 0], dn.q[0, 1]
    return (-(c * x0 - s * y0), -(s * x0 + c * y0)), yw


def world_root(dn, off, yw, t):
    k = min(int(round(t * FPS)), len(dn.q) - 1)
    c, s = np.cos(yw), np.sin(yw)
    x, y = dn.q[k, 0], dn.q[k, 1]
    return np.array([c * x - s * y + off[0], s * x + c * y + off[1]])


def shot(name, motion, times, W, H, dist, tz, follow, pair=False):
    dn_p, mj_p, yaw, _, _ = MOTIONS[motion]
    dn = load_record(str(dn_p))
    off, yw = placement(dn, yaw)
    D = dn.duration
    tgt_fixed = np.mean([world_root(dn, off, yw, t) for t in times], axis=0)

    def cam(s, info):
        t = float(exact(s))
        xy = world_root(dn, off, yw, t) if follow else tgt_fixed
        tgt = np.array([xy[0], xy[1], tz])
        return Cam(tgt + dist * dirvec(CAM["phi"], CAM["pitch"]), tgt, CAM["fov"])

    if pair:   # side by side, not overlaid: DiffNeuSim left, MuJoCo right (red tint, opaque), 0.9 m apart
        layers = [Layer(str(dn_p), exact, offset_xy=(off[0] - 0.45, off[1]), yaw=yw),
                  Layer(str(mj_p), exact, offset_xy=(off[0] + 0.45, off[1]), yaw=yw, tint=(RED, 0.75))]
    else:
        layers = [Layer(str(dn_p), exact, offset_xy=off, yaw=yw),
                  Layer(str(mj_p), exact, offset_xy=off, yaw=yw, alpha=0.45, tint=(RED, 0.75), over=True)]
    return Shot(name, D, layers, cam, fps=FPS, K=1, width=W, height=H, fade_follow=True), dict(
        yaw_deg=float(np.degrees(yw)), offset_xy=[float(off[0]), float(off[1])], camera=dict(
            CAM, dist=dist, target=f"DiffNeuSim root xy at each frame, z {tz}" if follow else
            f"fixed at ({tgt_fixed[0]:.3f}, {tgt_fixed[1]:.3f}, {tz})"))


JOBS = {   # name: (motion, times, width, height, camera distance (m), target height (m), follow the body)
    "kick_strip": ("kick", None, 1500, 2000, 5.0, 0.95, False),
    "kick_big": ("kick", "big", 3200, 3200, 4.4, 0.95, False),
    "hand_strip": ("hand", None, 2000, 2000, 4.9, 1.0, False),
    "hand_big": ("hand", "big", 3200, 3200, 4.6, 1.0, False),
    "walk_strip": ("walk", None, 1500, 2000, 5.0, 0.9, True),
    "kick_pair": ("kick", "big", 3600, 2400, 4.8, 0.95, False),
    "hand_pair": ("hand", "big", 3600, 2400, 5.2, 1.0, False),
}


def run(out, job):
    motion, which, W, H, dist, tz, follow = JOBS[job]
    _, _, _, strip_t, big_t = MOTIONS[motion]
    times = strip_t if which is None else [big_t]
    sh, info = shot(job, motion, times, W, H, dist, tz, follow, pair=job.endswith("_pair"))
    tmp = out / "_tmp" / job
    res = engine.render_shot(sh, stills=[t + 0.5 / FPS for t in times], still_dir=tmp)
    files = sorted(res["stills"])
    assert len(files) == len(times), files
    names = []
    for t, f in zip(times, files):
        p = out / f"{job}_t{t:.2f}s.png"
        Path(f).rename(p)
        names.append(p.name)
    if len(files) > 1:                                         # the strip as one image, frames left to right
        ims = [Image.open(out / n) for n in names]
        strip = Image.new("RGB", (sum(i.width for i in ims), max(i.height for i in ims)), (255, 255, 255))
        x = 0
        for i in ims:
            strip.paste(i, (x, 0)); x += i.width
        strip.save(out / f"{job}.png")
        names.append(f"{job}.png")
    meta = dict(job=job, motion=motion, times_s=times, width=W, height=H, files=names, **info)
    (out / f"{job}.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta))


if __name__ == "__main__":
    _wide_floor()
    out = Path(sys.argv[1]).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    for j in (sys.argv[2:] or list(JOBS)):
        run(out, j)
