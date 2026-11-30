# The tracked jump (R7): rise and flight, elastic and rigid tendons

Status: **reproduced** (CPU; `check.py`).

`score_jump.py` reads one deterministic rollout per policy (epoch 1,050, EMA, from frame 0 of the jump-in-place clip;
`INPUTS.toml [jump]`) and computes, for the policy (q) and the reference clip (q_ref), the pelvis's peak rise above its standing
height and the flight time (every foot body more than 3 cm above its standing height, segments longer than 50 ms), as the jump
scorer does: the bodies' world poses from the package's forward kinematics on the run's own body (M356C-SRC elastic, M356R-SRC
rigid), then `../common/jump_metrics.py`.

The records are re-rolls of the two checkpoints made for the paper's renders; they give the scoring rollouts' values exactly (elastic
0.338 m at 1.44 s, flight 0.44 s; rigid 0.296 m at 1.43 s, flight 0.42 s; the reference 0.341 m and 0.46 s).

`tendon_energy.py` gives the tendon elastic energy per control step (whole body, triceps surae, knee extensors) and the triceps
surae activation, from a second rollout record of each checkpoint that keeps every substep's fibre length and activation (its
control-step q equals the scorer's rollout bitwise; `INPUTS.toml [jump]` `r7_*_energy`): at each substep the tendon force is the
fibre side of the Millard muscle (`diffneusim_experiments.rl.millard_curves_torch.mtu_forces`), the strain its inverse on the muscle's tendon
curve, and the energy the curve's integral (rigid tendons store none). It is a port of the read that made the paper's figure data
with the arithmetic unchanged; every per-step value equals the paper's figure data (`jump_*.csv` of the paper's figure sources, not shipped; its columns are `expected/r7_*_energy_per_step.csv`). Before take-off (the
policy's first flight, 1.25 s) the elastic body's tendons hold at most 170.70 J (1.13 s), the triceps surae 63.02 J (1.15 s): the
Results' 171 J and 63 J.

Supplementary Note 11's calf tendons "stored and returned about 63 J before take-off": the triceps surae's energy peaks at 63.02 J
and is down to 1.41 J at take-off; `check.py` asserts both.

`calf_velocity.py` gives the calf fibres' push-off: the F_max-weighted mean l_ce / l_opt of the six triceps surae muscles from the
lowest pelvis to the last state before flight (the measure and window of the paper's earlier push-off read, recovered exactly on
that jump's records) and its peak shortening rate per substep over v_max: 0.471 elastic (less than half), 0.780 rigid
(Supplementary Note 11's 0.78); at the 10 ms control rate 0.461 / 0.749.

```bash
python eval/jump_r7/check.py
```
