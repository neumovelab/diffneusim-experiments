# One-clip full-body imitation from scratch (2026-11-23)

The full-body muscle model (356 muscles, Millard muscles, source parameters) trained from scratch on one clip at a time,
one policy per clip, on one NVIDIA GeForce RTX 4090. `seconds` is the trainer clock at the first of three successive
checkpoints that complete the clip (`epoch` that checkpoint); cap_s the time limit. Logged values of the training
repository (2026-11-23), re-summed here by the paper's QA script. Dynamic clip names carry the
prefix Transitions_mocap_mazen_c3d_ in the source set.
