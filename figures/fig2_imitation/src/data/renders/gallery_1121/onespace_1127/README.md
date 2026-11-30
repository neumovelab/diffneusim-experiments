# Fig. 2a's scene: set B3

`fig2a_imitation_dyn.png` (2800 x 880, no text) is one perspective render of six one-clip policies, each learned from scratch on one
RTX 4090 (the one-clip benchmark, `data/imitation_oneclip/oneclip_scratch_1123.csv`): walk sideways, run; crouch-walk with a
180-degree turn; turn right (KIT_348_turn_right09); walk straight (KIT_8_WalkingStraightForwards09); wave both arms; walk to run.
Turn right and walk straight replace the scene of 2026-11-24's two jump-in-place clips, whose policies pass the benchmark without
leaving the ground and so do not show their motions. Each motion is drawn as four or five ghosts from deterministic re-rolls of
its passing checkpoint (mean actions, from frame 0, with activations), faint (older) to opaque (newest), with the camera style of
Fig. 2d. Turn right's ghosts were moved 16% closer to their centroid and 0.95 m to the left along the camera's right vector (same
depth and size), so that no body overlaps another group; the largest overlap left in the scene is 0.35% of a body.

`fig2a_label_anchors_dyn.csv` gives each group's label box (every box inside the image, no body pixels in any box) and the motion's
from-scratch time and epoch, which `make_fig_imitation_scene_1127.py` checks against the benchmark's file. The renderer's
checkpoint, host, policy and folder columns and its two box checks are dropped; the checksum in `SHA256SUMS` is of this file.
