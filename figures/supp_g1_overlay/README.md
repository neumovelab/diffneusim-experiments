# Supplementary Fig. S2: The same side-kick policy simulated by DiffNeuSim and by MuJoCo

Source: the paper's working repository at 58eeff3, where this PDF was made (a MuJoCo render, not rerun here).

| Panel | Script (in `src/`) | Paper file (in `paper/`) |
|---|---|---|
| whole figure | `make_fig_g1_overlay.py --scene XML (render)` | `fig_g1_overlay.pdf` |

## Render

The image is the paper's, shipped as it is; it is not rendered again here. How it was made is in the script below.

## Inputs (in `src/`)

| File | sha256 |
|---|---|
| `data/g1_overlay/g1_closedloop_s42_start0.npz` | `4304c551a971106ff829e1bb808b7e364926b6688d1d5b95ce06430b79048521` |

## The G1 scene

The MJCF MuJoCo simulated comes from mjlab 8bb2bc9e (installed with pip, see sim2sim/g1/README.md): its compiled G1 flat-tracking scene written out with its meshes (Unitree G1), passed as --scene. Place the 36 files under the folder named below; they are checked by sha256.

| File | sha256 | bytes |
|---|---|---|
| `scene/g1_scene_mj316.xml` | `9019cea2c2d27944581a75a5acb90e1f9cca996fc1c55599dc722ebea629e8d0` | 34399 |
| `scene/g1_scene_mj316_assets/head_link.STL` | `005fb67fbd3eff94aa8bf4a6e83238174e9f91b6721f7111594322f223724411` | 932784 |
| `scene/g1_scene_mj316_assets/left_ankle_pitch_link.STL` | `d49e3abc6f5b12e532062cd575b87b5ef40cd2a3fc18f54a1ca5bba4f773d51d` | 71184 |
| `scene/g1_scene_mj316_assets/left_ankle_roll_link.STL` | `c4092af943141d4d9f74232f3cfa345afc6565f46a077793b8ae0e68b39dc33f` | 653384 |
| `scene/g1_scene_mj316_assets/left_elbow_link.STL` | `fa752198accd104d5c4c3a01382e45165b944fbbc5acce085059223324e5bed3` | 88784 |
| `scene/g1_scene_mj316_assets/left_hip_pitch_link.STL` | `4725168105ee768ee31638ef22b53f6be2d7641bfd7cfefe803488d884776fa4` | 181684 |
| `scene/g1_scene_mj316_assets/left_hip_roll_link.STL` | `91f25922ee8a7c3152790051bebad17b4d9cd243569c38fe340285ff93a97acf` | 192184 |
| `scene/g1_scene_mj316_assets/left_hip_yaw_link.STL` | `a16d88aa6ddac8083aa7ad55ed317bea44b1fa003d314fba88965b7ed0f3b55b` | 296284 |
| `scene/g1_scene_mj316_assets/left_knee_link.STL` | `8d92b9e3d3a636761150bb8025e32514c4602b91c7028d523ee42b3e632de477` | 854884 |
| `scene/g1_scene_mj316_assets/left_rubber_hand.STL` | `cff2221a690fa69303f61fce68f2d155c1517b52efb6ca9262dd56e0bc6e70fe` | 2287484 |
| `scene/g1_scene_mj316_assets/left_shoulder_pitch_link.STL` | `f0d1cfd02fcf0d42f95e678eeca33da3afbcc366ffba5c052847773ec4f31d52` | 176784 |
| `scene/g1_scene_mj316_assets/left_shoulder_roll_link.STL` | `fb9df21687773522598dc384f1a2945c7519f11cbc8bd372a49170316d6eee88` | 400284 |
| `scene/g1_scene_mj316_assets/left_shoulder_yaw_link.STL` | `1aa97e9748e924336567992181f78c7cd0652fd52a4afcca3df6b2ef6f9e712e` | 249184 |
| `scene/g1_scene_mj316_assets/left_wrist_pitch_link.STL` | `b251d8e05047f695d0f536cd78c11973cfa4e78d08cfe82759336cc3471de3a9` | 85984 |
| `scene/g1_scene_mj316_assets/left_wrist_roll_link.STL` | `edc387c9a0ba8c2237e9b296d32531426fabeb6f53e58df45c76106bca74148c` | 356184 |
| `scene/g1_scene_mj316_assets/left_wrist_yaw_link.STL` | `83f8fb3a726bf9613d65dd14f0f447cb918c3c95b3938042a0c9c09749267d3b` | 318684 |
| `scene/g1_scene_mj316_assets/logo_link.STL` | `8571a0a19bc4916fa55f91449f51d5fdefd751000054865a842449429d5f155b` | 243384 |
| `scene/g1_scene_mj316_assets/pelvis.STL` | `5ba6bbc888e630550140d3c26763f10206da8c8bd30ed886b8ede41c61f57a31` | 1060884 |
| `scene/g1_scene_mj316_assets/pelvis_contour_link.STL` | `5cc5c2c7a312329e3feeb2b03d3fc09fc29705bd01864f6767e51be959662420` | 1805184 |
| `scene/g1_scene_mj316_assets/right_ankle_pitch_link.STL` | `15be426539ec1be70246d4d82a168806db64a41301af8b35c197a33348c787a9` | 71184 |
| `scene/g1_scene_mj316_assets/right_ankle_roll_link.STL` | `4b66222ea56653e627711b56d0a8949b4920da5df091da0ceb343f54e884e3a5` | 653784 |
| `scene/g1_scene_mj316_assets/right_elbow_link.STL` | `1be925d7aa268bb8fddf5362b9173066890c7d32092c05638608126e59d1e2ab` | 88784 |
| `scene/g1_scene_mj316_assets/right_hip_pitch_link.STL` | `e4f3c99d7f4a7d34eadbef9461fc66e3486cb5442db1ec50c86317d459f1a9c6` | 181284 |
| `scene/g1_scene_mj316_assets/right_hip_roll_link.STL` | `4c254ef66a356f492947f360dd931965477b631e3fcc841f91ccc46d945d54f6` | 192684 |
| `scene/g1_scene_mj316_assets/right_hip_yaw_link.STL` | `e479c2936ca2057e9eb2f7dff6c189b7419d7b8484dea0b298cbb36a2a6aa668` | 296284 |
| `scene/g1_scene_mj316_assets/right_knee_link.STL` | `63c4008449c9bbe701a6e2b557b7a252e90cf3a5abcf54cee46862b9a69f8ec8` | 852284 |
| `scene/g1_scene_mj316_assets/right_rubber_hand.STL` | `99533b778bca6246144fa511bb9d4e555e075c641f2a0251e04372869cd99d67` | 2192684 |
| `scene/g1_scene_mj316_assets/right_shoulder_pitch_link.STL` | `24cdb387e0128dfe602770a81c56cdce3a0181d34d039a11d1aaf8819b7b8c02` | 176784 |
| `scene/g1_scene_mj316_assets/right_shoulder_roll_link.STL` | `962b97c48f9ce9e8399f45dd9522e0865d19aa9fd299406b2d475a8fc4a53e81` | 401884 |
| `scene/g1_scene_mj316_assets/right_shoulder_yaw_link.STL` | `a0b76489271da0c72461a344c9ffb0f0c6e64f019ea5014c1624886c442a2fe5` | 249984 |
| `scene/g1_scene_mj316_assets/right_wrist_pitch_link.STL` | `d22f8f3b3127f15a63e5be1ee273cd5075786c3142f1c3d9f76cbf43d2a26477` | 79584 |
| `scene/g1_scene_mj316_assets/right_wrist_roll_link.STL` | `a7ee9212ff5b94d6cb7f52bb1bbf3f352194d5b598acff74f4c77d340c5b344f` | 356084 |
| `scene/g1_scene_mj316_assets/right_wrist_yaw_link.STL` | `bc9dece2d12509707e0057ba2e48df8f3d56db0c79410212963a25e8a50f61a6` | 341484 |
| `scene/g1_scene_mj316_assets/torso_link_rev_1_0.STL` | `11ddb46f2098efbbd8816b1d65893632d8e78be936376c7cdcd6771899ccc723` | 2570584 |
| `scene/g1_scene_mj316_assets/waist_roll_link_rev_1_0.STL` | `b67c347a05abc3e8ddae600d98a082bee273bb39f8e651647708b0a7140a8a97` | 85884 |
| `scene/g1_scene_mj316_assets/waist_yaw_link_rev_1_0.STL` | `ec6db442b11f25eed898b5add07940c85d804f300de24dcbd264ccd8be7d554c` | 619984 |

## What each script says about its data

The scripts' own docstrings, as they were when the figure was made:

### `make_fig_g1_overlay.py`

```text
Supplementary Fig. G1 overlay: the Unitree G1 side kick simulated by DiffNeuSim and by MuJoCo 3.16.0, drawn on top of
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
```
