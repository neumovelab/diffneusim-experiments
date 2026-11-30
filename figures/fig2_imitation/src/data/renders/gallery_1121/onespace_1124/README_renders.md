
fig2b_*_dyn (2026-11-24): the dynamic perspective scene of the four specialists (pitch 17 deg, vertical FOV 55 deg; handstand front, 360 kick mid-ground, dance behind, pick-up far back), 2800 x 1220. The anchors file drops the renderer's policy column (internal run labels) and its two box checks (all boxes inside the image, no body pixels in any box); its checksum is of the stripped file.

fig2a_*_dyn (2026-11-24; replaced in the paper by ../onespace_1127, set B3, and not shipped): one-clip imitation from scratch, six policies (Millard elastic body, RTX 4090) in one perspective scene, 2800 x 880, same camera style as fig2b_*_dyn. The anchors file keeps the motion, the from-scratch time and epoch (equal to data/imitation_oneclip/oneclip_scratch_1123.csv) and drops the renderer's checkpoint, host, policy and folder columns and its two box checks (all passed).

fig2b_*_dyn2 (2026-11-24): fig2b_*_dyn with only the pick-up brought closer (camera distance 23.6 to 12.8 m, upper left, behind the front kick ghost); camera and the other 18 ghosts unchanged, zero overlap. The anchors file drops the renderer's policy column; its checksum is of the stripped file.
