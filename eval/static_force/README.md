# Supplementary Note 11: the static force of elastic and rigid tendons at the movements' own poses

Status: **reproduced** (CPU engine built from the package; Linux / WSL; `check.py`).

`static_force.py` takes each movement's recorded poses (both tendon versions of a policy pooled, every frame once) and computes, per
muscle at full activation and zero fibre velocity, the static force of the compliant tendon (a bisection on the Millard law's
equilibrium at the pose's path length) and of the rigid-tendon twin (its closed form), as F_max fractions; then the F_max-weighted
rms and mean of the difference over the muscles, the triceps surae and the medial gastrocnemius alone, the worst muscle and the share of
muscles where the rigid tendon is weaker. Each root is checked against the engine's own fibre solve and each rigid length against the
rigid twin's engine. The path lengths come from the package's CPU engine (`diffneusim.engine.cpu_lib` builds it once).

| comparison | records (`INPUTS.toml`) |
|---|---|
| walking (x016.1 elastic, R8 rigid) | `[walk.x016_1]`, `[walk.r8]` |
| the sprint with Bolt's reward (R17, seeds 1 and 2, both tendon versions) | `[walk.r17*_mean]` |
| the tracked jump (R7) | `[jump]` |
| the jump for height (R18), run 1 and run 2 (Fig. 5c's policies) | `[static_force]` |
| the standing keyframe of each body | the bodies' `_qk.txt` |

The quoted numbers are run 2's (the jump for height): F_max-weighted mean 0.06, triceps surae 0.18.

```bash
python eval/static_force/check.py                       # every comparison (several minutes)
python eval/static_force/check.py jump_r18_run2         # one
```
