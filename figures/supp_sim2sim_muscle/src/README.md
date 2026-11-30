# Muscle-body sim2sim paper stills: DiffNeuSim vs MuJoCo

**What is drawn.** Each image shows DiffNeuSim's rollout drawn solid and MuJoCo's rollout (mujoco-neumove
3.16.0+neumove1.0) of the same policy laid over it as a red translucent ghost. Where the two bodies coincide they read as one
uniformly tinted body; any gap shows as a red or grey fringe.

**How it is drawn.** The look is the paper video's: light background, paper look, the ghost at alpha 0.45 and red tint 0.75,
blended over everything. Rendering is DiffNeuSim's own renderer, driven through the video's render engine
(imported unchanged). Every frame is one exact 10 ms record row, with no motion blur
and no text.

**Made by:** `make_stills.py` (`python make_stills.py OUT_DIR [job...]`, cwd = the renderer tree).

**Not reproducible from this repository:** the re-render needs the paper video's render engine and its record folder (the
`PROMO_RENDER` and `PROMO_RECORDS` folders `make_stills.py` reads) and the `records_v7/...` records below, none of which is shipped.
The full renders ship as made in `data/renders_full/`; `reduce_strips.py` reduces them to the paper's 2,400 px files, which `figures/check.py` regenerates and compares, and `frame_gaps.json` keeps the per-frame numbers.
`frame_gaps.json` holds the per-frame numbers below; each `<job>.json` holds that image's placement and camera.

## Records (read only, not moved)

| Motion | Policy (checkpoint sha256) | DiffNeuSim record (sha256) | MuJoCo states (sha256) |
|---|---|---|---|
| 360 jumping kick, clip Transitions_mocap_mazen_c3d_airkick_jumpingtwist360 | specialist kick360_ep7620 (`7f9eaa4d415203663fdfc4972765db4a1bfb836038b13d0fe17453e2deafb0a3`) | `records_v7/B/kick360_ep7620_ema_rec_lce.npz` (`d187abe690c957f8f64046bf868f4207b99534205b60dd1940f1d2ec6ab1def1`) | `records_v7/sim2sim_muscle/kick360_mujoco.npz` (`5d249c7311d8...`, full hash in frame_gaps.json) |
| handstand, clip KIT_200_Handstand01 | specialist handstand_ep3528 (`0751f91650970c9c9bd76bb66f040a4bee9a7b774877a558c634a695ebb06e7d`) | `records_v7/B/handstand_ep3528_ema_rec_lce.npz` (`53f2bfd1dd5562d17f7caea32028fdb5d27858424ad1558145b8f04d97e71b68`) | `records_v7/sim2sim_muscle/handstand_mujoco.npz` (`936cbf7965a7...`) |
| straight walk, held-out clip KIT_291_walking03 | generalist R14 ep1320 EMA (`143fa9f81d11e4e63fb29947457b99c59b587be4e154949437e9bd5382ee2565`) | `records_v7/sim2sim_muscle/KIT_291_walking03_poses_diffneusim.npz` (`029f32f537f6...`) | `records_v7/sim2sim_muscle/KIT_291_walking03_poses_mujoco.npz` (`fcbc69be9c54...`) |

The `records_v7/...` paths are relative to the video's record folder (`PROMO_RECORDS` in `make_stills.py`).

## Camera

All cameras share one direction and lens:
- camera on the -y side, looking +y (azimuth -90 deg);
- 8 deg above the horizon;
- vertical field of view 30 deg.

The motions are turned as in the video. The kick turns by -8.5 deg so it faces the camera. The handstand turns by -173.8 deg,
so it is seen in profile travelling +x. The walk turns so it travels +x.

**Strips:** within each strip, every frame uses the same camera. The kick and handstand cameras are fixed in the world; the
walk's keeps its direction and distance but follows the walker's root.

| File | Size (px) | Camera distance | Target |
|---|---|---|---|
| `kick_strip.png` (and `kick_strip_t*.png`) | 5 x 1500 x 2000 = 7500 x 2000 | 5.0 m | fixed (-0.082, -0.253, 0.95) |
| `kick_big_t3.33s.png` | 3200 x 3200 | 4.4 m | fixed (-0.158, -0.624, 0.95) |
| `hand_strip.png` (and `hand_strip_t*.png`) | 5 x 2000 x 2000 = 10000 x 2000 | 4.9 m | fixed (0.549, 0.041, 1.0) |
| `hand_big_t4.21s.png` | 3200 x 3200 | 4.6 m | fixed (0.587, -0.003, 1.0) |
| `walk_strip.png` (and `walk_strip_t*.png`) | 5 x 1500 x 2000 = 7500 x 2000 | 5.0 m | DiffNeuSim's root xy at each frame, height 0.9 m |
| `kick_pair_t3.33s.png` | 3600 x 2400 | 4.8 m | fixed (-0.158, -0.624, 0.95) |
| `hand_pair_t4.21s.png` | 3600 x 2400 | 5.2 m | fixed (0.587, -0.003, 1.0) |

**Pairs:** the `_pair` images are side by side, not overlaid. DiffNeuSim is on the left in its own colours, MuJoCo on the
right, opaque and tinted red, 0.9 m apart; both poses come from the same moment.

## Times and the gap at each frame

Root distance is the 3D distance between the two pelvis positions. The joint gaps are over the 25 hinge joints.

| Image | Time (s) | What | Root apart (mm) | Max joint gap (deg) | Mean joint gap (deg) |
|---|---|---|---|---|---|
| kick strip 1 | 0.50 | standing | 0.2 | 0.01 | 0.004 |
| kick strip 2 | 1.50 | wind-up turn | 2.0 | 0.23 | 0.065 |
| kick strip 3 | 2.55 | airborne twist | 4.9 | 0.17 | 0.039 |
| kick strip 4, kick big, kick pair | 3.33 | largest root gap of the clip | 6.7 | 0.64 | 0.154 |
| kick strip 5 | 5.00 | landed | 3.5 | 0.12 | 0.027 |
| hand strip 1 | 0.50 | start | 0.05 | 0.007 | 0.001 |
| hand strip 2 | 1.75 | kick-up | 0.5 | 0.02 | 0.007 |
| hand strip 3 | 3.00 | inverted | 3.3 | 1.27 | 0.140 |
| hand strip 4, hand big, hand pair | 4.21 | descent, largest root gap of the clip | 54.2 | 5.39 | 1.223 |
| hand strip 5 | 5.50 | end | 42.2 | 0.84 | 0.190 |
| walk strip 1 to 5 | 0.50, 2.00, 3.50, 5.00, 6.50 | straight walk | 0.07, 0.7, 1.3, 1.9, 2.6 | 0.03, 0.02, 0.03, 0.02, 0.02 | at most 0.006 |

**Whole-clip extremes,** from `sim2sim/muscle/results/compare_*.json` in diffneusim-experiments. They need not fall on a frame
shown here:

| Motion | Root apart, max | Max joint gap |
|---|---|---|
| kick | 6.7 mm at 3.33 s | 2.9 deg at 3.29 s |
| handstand | 54.2 mm at 4.21 s | 10.4 deg at 3.90 s |
| walk | 2.6 mm | 0.07 deg |
