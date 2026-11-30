# Supplementary Fig. S11: Learning and simulation speed with the two muscle formulations

Source: the paper's working repository, where the author's manuscript takes these files from, byte-identical.

| Panel | Script (in `src/`) | Paper file (in `paper/`) |
|---|---|---|
| a | `make_fig_curves_1121.py --complete --letter a` | `fig_curves_complete.pdf` |
| b | `make_fig_success.py --complete` | `fig_success_complete.pdf` |
| c | `make_fig_perf_laws.py --both` | `fig_perf_laws_bothlaws.pdf` |

## Check

From `figures/`, in the environment the figure was made with:

```bash
uv run --no-project --python 3.12 --with matplotlib==3.11.2,numpy,pillow,scipy,pymupdf python -I check.py supp_geyer_herr
```

`check.py` verifies every input by sha256, runs the scripts in `src/` (they write next to this README) and compares each output with `paper/`: identical bytes, or for a PDF every pixel of the page at 200 dpi. The scripts typeset with LaTeX (usetex; libertine and newtxmath). Checked on 2026-11-29: every output equal to the paper's.

## Inputs (in `src/`)

| File | sha256 |
|---|---|
| `data/curves_1121/heldout_return_geyer.csv` | `fd56b9e50e5b4abe8237089c5b4bcf282328ab609c14547df80a1f8d6fa5e17d` |
| `data/curves_1121/heldout_return_vs_trainer_minutes.csv` | `0b157ced62795cbeec3308ba8858e00822bea5ed3097fde9a3058b6ed3a85e80` |
| `data/curves_1121/musclemimic_reported_success.csv` | `34ebde3ed1ebbe965581af20f40c8e5962ad3b7ca5617c4279749165b57888aa` |
| `data/curves_1121/success_rate_checkpoints.csv` | `3c8f181ffed1deb85ffa83fb1c2ea4e7dc1d458e40d725f8974879a982f46436` |
| `data/perf/mujoco_warp_world_sweep.csv` | `e4d2e9870dbcd9bf71db52ea8b49952dd6abf6a0ecf09e4394c6299d9e7c449d` |
| `data/perf_laws/step_time_both_laws.csv` | `f9d3518f71a729a28ae3b7dd3a5d11c51fc4a29ea62f1d399d7396d3e1d535ba` |

## What each script says about its data

The scripts' own docstrings, as they were when the figure was made:

### `make_fig_curves_1121.py`

```text
Fig. speed, panel b: held-out return of the generalist imitation policy against training time on one RTX 4090.

Data: data/curves_1121/heldout_return_vs_trainer_minutes.csv, one row per evaluation (every 60 epochs) of five runs of
MuscleMimic's tracking task with the fast recipe (4,096 worlds, 32-step windows), Millard muscles with the source
parameters and the paper floor, 2026-11-21:
  elastic_s2/s3/s4   elastic tendons, seeds 2-4, to epoch 1,080 (the recipe's stop)
  elastic_long_s2    elastic tendons, seed 2 trained on to epoch 1,500; it repeats elastic_s2 up to epoch 1,080
  rigid_s2           rigid tendons, seed 2, to epoch 1,080
and data/curves_1121/heldout_return_geyer.csv: three seeds (2-4) with Geyer and Herr's law, same body, floor, recipe,
GPU and clock (2026-11-22). Line style marks the muscle law as in panel a (Geyer and Herr solid, Millard et al. dashed).
Return is muscle-supermimic's normalized return of the averaged policy on the 108 held-out KIT clips. Time is the
trainer's clock, without compilation and warm-up. The run trained on first passes MuscleMimic's 92.62 % success
(MuscleMimic's own scoring, not drawn) at epoch 1,320; that point is marked. muscle-supermimic's time to 0.83 is our run
on the same GPU (17.8 min, numbers.tex).

Main version (Fig. 2c): only the elastic Millard body, named "DiffNeuSim" (three thin seeds and
their mean); no Geyer-Herr, rigid-tendon or extended-seed lines, no star and no 92.62 % marker; muscle-supermimic is its preprint's
reported time to the return of 0.83 (8.9-9.0 min, MS-Human-700 on an RTX 5090; numbers.tex tMsmFastA/B, Table S5), a
different body and GPU. --complete draws the earlier full version (both laws, rigid tendons, the extended seed, the star
and our muscle-supermimic run) for the supplement. Fonts 4, 6 and 8 pt only.

Run: uv run --no-project --with matplotlib,numpy python -I make_fig_curves_1121.py [--complete] [--png PATH]
Output: paper/figures/fig_curves_1121.pdf (main) or fig_curves_complete.pdf (--complete)
```

### `make_fig_success.py`

```text
Fig. 2d: MuscleMimic's success rate on the 108 held-out KIT clips against training time, for DiffNeuSim and as
MuscleMimic reports it.

Data:
  data/curves_1121/success_rate_checkpoints.csv: DiffNeuSim checkpoints scored with MuscleMimic's code (three evaluation
    seeds, averaged), at the 0.83 crossing and at the recipe's last epoch (1,080) for three seeds of each muscle law, and
    for the Millard seed-2 run continued to epoch 1,500; time is the trainer's clock on one RTX 4090.
  data/curves_1121/musclemimic_reported_success.csv: MuscleMimic's reported success rates (arXiv 2603.25544: Table 3,
    two retargetings at 2 billion steps; Table 6, the ablation baseline at 2 billion steps; Table 2, the final model at
    15.87 billion steps), converted to time with its reported 20 h per billion environment steps on one H100.

Main version (Fig. 2d): DiffNeuSim only (the elastic Millard body, three seeds, at the 0.83 crossing
and the last epoch); no Geyer-Herr law, no continued run and no star. --complete draws the full version (both laws,
Geyer and Herr solid, Millard et al. dashed, the continued seed and the first checkpoint above 92.62 %) for the
supplement. Fonts 4, 6 and 8 pt only.

Run: uv run --no-project --with matplotlib,numpy python -I make_fig_success.py [--complete] [--png PATH]
Output: paper/figures/fig_success.pdf (main) or fig_success_complete.pdf (--complete)
```

### `make_fig_perf_laws.py`

```text
Fig. perf (panel a of Fig. speed): environment steps per second against the number of parallel worlds on one RTX 4090,
for DiffNeuSim's forward step and its forward step with gradients with each muscle law (Millard et al. and Geyer and
Herr, the same source muscles, body, floor and states), against MuJoCo Warp's forward step of MuscleMimic's MyoFullBody.

Data:
  data/perf_laws/step_time_both_laws.csv   our time per environment step (10 ms, five 2 ms physics steps), medians of
                                           three processes, timed 2026-11-21 on one RTX 4090 at an SM clock of 2,820 MHz
  data/perf/mujoco_warp_world_sweep.csv    MuJoCo Warp's forward step, timed on a second RTX 4090 machine
The two machines differ slightly: the same control case (the earlier body) took 0.967 times as long forward and 0.968
times with gradients on ours, so our times are divided by these factors to put them on MuJoCo Warp's machine.
MuJoCo Warp has no timing at 8,192 worlds (CUDA graph creation fails with the 24 GB card full).

Main-text Fig. 1c: the law of every result only, named DiffNeuSim; --both writes the earlier
two-law version (Millard et al. and Geyer and Herr) for the supplement. Fonts 8 / 6 / 4 pt only.

Run: uv run --no-project --with matplotlib,numpy python -I make_fig_perf_laws.py [--both] [--png PATH]
Output: paper/figures/fig_perf_laws.pdf (or fig_perf_laws_bothlaws.pdf with --both), and the ratios to MuJoCo Warp at
4,096 worlds, printed.
```
