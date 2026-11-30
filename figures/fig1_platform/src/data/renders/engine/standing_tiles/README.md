# The standing tile of Fig. 1a

`m356csrc_stand_pickup_ep0488_t00.40s_front40.png` is the body of Fig. 1a: the M356C-SRC body (356 muscles, full body with arms,
the Millard law, source parameters) standing, seen from the front, 40 degrees toward its right. It is a recorded engine state, not a
keyframe: frame 40 (t = 0.40 s) of the pick-up specialist's scoring record (deterministic rollout from frame 0 of the pick-up clip,
checkpoint ep0488, EMA weights; record sha256 `baa7b5e79b07daa9b56249d07a4a4491cb1b6d07d8a2877cfde3e04aa35ddf77`, in
`*_front40_points.json`), with the record's own activations.

Why this frame: at 0.40 s the clip has not started to bend. All ten floor-contact spheres sit within -4.2 to +5.9 mm of the floor
(both feet flat), the pelvis is tilted 3.9 degrees from vertical and the torso 4.3 degrees, the root moves at 0.014 m/s and the mean
activation is 0.42. Frame 0, the reset state, was not used (activation 0.05, the left forefoot 14 to 23 mm above the floor).

## Render

DiffNeuSim's renderer in the paper look: 1920 x 1080, no overlay; muscles drawn as muscle-tendon units coloured by activation, fibres at
their optimal length; the floor contact spheres hidden; ground rgba (3, 3, 3, 1), background (0.985, 0.985, 0.985, 1). The follow
camera: pitch -0.12, distance 4.0 m, target lift 0.15 m, distance scale 0.75; yaw 0.8255 rad, which puts the eye 47.3 degrees in
azimuth from the follow target (the pelvis heads 87.3 degrees at this frame, and the view is 40 degrees toward the body's right).
The renderer and its driver are not part of this repository.

## Crop and callouts

`make_fig_overview_unrolled.py` crops the tile to x 815 to 1075, y 122 to 956 (the floor under the feet shows) and draws two circles.
`*_front40_points.json` holds the projections of anatomical points through the renderer's own view and projection matrices.

- Top circle, pixel (975, 479): a large muscle, the red one on the left hip, read from the image (no muscle projection is recorded).
- Bottom circle, pixel (957, 854): the left heel's contact with the floor, the centre of its contact sphere (`calcn_l`, contact
  geom 5 of the body's contact list).
