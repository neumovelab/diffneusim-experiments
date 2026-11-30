"""Supplementary Fig. G1 overlay: the Unitree G1 side kick simulated by DiffNeuSim and by MuJoCo 3.16.0, drawn on top of
each other, with MuJoCo as a red, semi-transparent ghost.

Data: data/g1_overlay/g1_closedloop_s42_start0.npz (closed loop, SAPO seed 1, mean action from the clip's reference
state at frame 0, 295 control steps of 20 ms; both simulators complete the clip). qpos_diffneusim and qpos_mujoco are
[T x 36] in MuJoCo's qpos layout, row k after k control steps. DiffNeuSim ran in float32 on an RTX 3080 Ti Laptop GPU,
MuJoCo on the CPU, on the current engine (2026-11-22). The reference clip is not included (third-party data).
Scene: the MJCF that MuJoCo simulated (exported from the compiled mjlab G1 flat-tracking scene, with its 35 meshes),
passed as --scene; it matches the simulated binary model to 2.4e-6 relative.

Rendering: each frame is rendered twice with MuJoCo's renderer from one camera that follows DiffNeuSim's pelvis, once
with DiffNeuSim's pose and once with MuJoCo's; the second is tinted red and blended at ALPHA over the first wherever it
shows the robot (segmentation mask). Compositing the two images avoids depth fighting between coincident surfaces.
Where the two poses coincide the robot reads as uniformly tinted; any offset shows as a red fringe. The background
is set to white and the floor to a light grey that keeps its shading.

Run: uv run --no-project --with "mujoco==3.16.0",numpy,pillow,matplotlib python -I make_fig_g1_overlay.py --scene XML
Output: paper/figures/fig_g1_overlay.pdf, and the per-frame root distance printed
"""
import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from paper_style import INK  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--scene", type=Path, required=True)
ap.add_argument("--run", default="g1_closedloop_s42_start0")
ARGS = ap.parse_args()

FRAMES = (85, 100, 110, 120, 135, 160)   # control steps: before, during and after the right-foot kick (apex near 120)
W, H = 600, 800
ALPHA = 0.4
RED = np.array([0.86, 0.12, 0.10])

Z = np.load(HERE / "data" / "g1_overlay" / f"{ARGS.run}.npz", allow_pickle=True)
QA, QB = Z["qpos_diffneusim"], Z["qpos_mujoco"]
assert QA.shape == QB.shape and QA.shape[1] == 36
assert int(Z["end_diffneusim"]) == -1 and int(Z["end_mujoco"]) == -1, "both runs must complete the clip"
dt = float(Z["dt"])

m = mujoco.MjModel.from_xml_path(str(ARGS.scene))
assert m.nq == 36
m.vis.global_.offwidth, m.vis.global_.offheight = W, H
d = mujoco.MjData(m)
pelvis = m.body("robot/pelvis").id
robot_geoms = np.array([m.body(int(m.geom_bodyid[g])).name.startswith("robot/") for g in range(m.ngeom)])

ren = mujoco.Renderer(m, height=H, width=W)
cam = mujoco.MjvCamera()
cam.type = mujoco.mjtCamera.mjCAMERA_FREE
cam.distance, cam.azimuth, cam.elevation = 2.6, 150.0, -8.0


def render(q, lookat):
    d.qpos[:] = q
    mujoco.mj_forward(m, d)
    cam.lookat[:] = lookat
    ren.update_scene(d, camera=cam)
    rgb = ren.render().astype(float) / 255.0
    ren.enable_segmentation_rendering()
    ren.update_scene(d, camera=cam)
    seg = ren.render()
    ren.disable_segmentation_rendering()
    gid, gtype = seg[..., 0], seg[..., 1]
    is_geom = (gtype == int(mujoco.mjtObj.mjOBJ_GEOM)) & (gid >= 0)
    mask = is_geom & robot_geoms[np.clip(gid, 0, m.ngeom - 1)]
    # paper look: white background, and the floor redrawn as a light grey that keeps its shading and shadows
    floor = is_geom & ~mask
    lum = rgb.mean(axis=2, keepdims=True)
    rgb = np.where(floor[..., None], 0.80 + 0.17 * lum / max(float(lum[floor].max()), 1e-6), rgb)
    rgb[~is_geom] = 1.0
    return rgb, mask


tiles = []
for k in FRAMES:
    d.qpos[:] = QA[k]
    mujoco.mj_kinematics(m, d)
    look = d.xpos[pelvis].copy()
    look[2] = 0.75
    a, ma = render(QA[k], look)
    b, mb = render(QB[k], look)
    lum = b.mean(axis=2, keepdims=True)
    tint = np.clip(0.35 + 0.9 * lum, 0, 1) * RED
    out = a.copy()
    out[mb] = (1 - ALPHA) * a[mb] + ALPHA * tint[mb]
    tiles.append(out)
    print(f"step {k} ({k * dt:.2f} s): root distance {1000 * np.linalg.norm(QA[k, :3] - QB[k, :3]):.4f} mm, "
          f"max joint difference {np.degrees(np.abs(QA[k, 7:] - QB[k, 7:]).max()):.5f} deg")

plt.rcParams.update({
    "font.size": 7, "font.family": "sans-serif", "pdf.fonttype": 42, "text.usetex": True,
    "text.latex.preamble": r"\usepackage[T1]{fontenc}\usepackage[tt=false, type1=true]{libertine}"
                           r"\usepackage[libertine]{newtxmath}",
})
crop = (slice(60, H - 40), slice(90, W - 90))
fig, axes = plt.subplots(1, len(FRAMES), figsize=(6.5, 1.95))
for ax, k, t in zip(axes, FRAMES, tiles):
    ax.imshow(t[crop])
    ax.set_axis_off()
    ax.set_title(rf"{k * dt:.2f}\,s", fontsize=6.5, pad=2, color=INK)
fig.subplots_adjust(left=0.0, right=1.0, top=0.9, bottom=0.0, wspace=0.02)
out = HERE.parent / "fig_g1_overlay.pdf"
fig.savefig(out, dpi=300)
print("wrote", out)
