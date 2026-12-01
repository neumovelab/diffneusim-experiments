# DiffNeuSim experiments: runs, results and transfer checks

The experiments of the paper that introduces DiffNeuSim ([arXiv:2611.41579](https://arxiv.org/abs/2611.41579); Son and Song, 2026). The simulator (the engine) is the [diffneusim](https://github.com/neumovelab/diffneusim)
package; this repository holds the paper's tasks, rewards and trainers (`diffneusim_experiments/`), every paper run as a training config, the
results, and the checks that replay DiffNeuSim's policies in MuJoCo.

What runs from this repository alone: the walking, sprint and cost-of-transport trainings, and the Unitree G1 benchmark
(its clip comes from `sim2sim/g1/get_clip.sh`). The imitation, specialist and jump runs need reference clips, which each reader converts from MuscleMimic's retargeted motions
(Reference clips), and the fine-tunes their starting checkpoints. The trained policies and the raw evaluation records are not distributed with this release; the processed results the paper
reports are in the repository (`eval/*/expected/`, `figures/*/src/data/` and `sim2sim/*/results/`; see Data and checkpoints).

| folder | what it holds |
|---|---|
| `diffneusim_experiments/` | the tasks, rewards and trainers the runs use (`python -m diffneusim_experiments.run`), their reference data and vendored code; licence files in `diffneusim_experiments/LICENSE`, `NOTICE` and `LICENSES/` |
| `training_configs/` | one training config per paper run (a typed config, schema diffneusim-experiments/1): its settings, trainer and arguments (see `training_configs/README.md`) |
| `sim2sim/` | DiffNeuSim policies replayed in MuJoCo: the 356-muscle body (`muscle/`) and the Unitree G1 (`g1/`) |
| `figures/` | one folder per figure of the paper: its scripts, input data by sha256, and a check that regenerates it (see `figures/README.md`) |
| `eval/` | re-scoring the paper's numbers from its records and checkpoints, one check per family (see `eval/README.md`) |

## Install

```bash
git clone https://github.com/neumovelab/diffneusim-experiments && cd diffneusim-experiments
pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128   # first: the torch the CUDA extensions build against
pip install -e .                 # diffneusim_experiments, and diffneusim 1.1.1 (from PyPI, or the v1.1.1 tag of github.com/neumovelab/diffneusim)
pip install -e ".[sim2sim]"      # also mujoco-neumove 3.16.0+neumove1.0, for sim2sim/muscle (Python 3.11 or 3.12)
```

The runs need an NVIDIA GPU, the CUDA 12.8 toolkit and a C++ compiler, and torch 2.11.0+cu128 installed first: newer torch headers
need C++20 and the extensions build as C++17 (see the diffneusim README). Use a final Python release (tested: 3.11.18, 3.12.16): Ubuntu
22.04's `python3.11` package is 3.11.0rc1, on which torch's compiler crashes in training, so `diffneusim_experiments.run` refuses it.
When the 12.8 toolkit is not the first `nvcc` on `PATH`, set `CUDA_HOME` before the first run; on WSL2, keep the clone and the
environment on the Linux filesystem (both in diffneusim's README, Install).

The training configs, the checks and the figures (`training_configs/`, `eval/`, `figures/`, `sim2sim/`) are files of this repository,
not of the installed package, so the commands below run from a clone; `pip install` alone gives only `diffneusim_experiments`.

A first check (20 walking epochs, a minute or two; not a paper run). It needs a 24 GB GPU; on a smaller one, lower `n_env` first
(GPU memory):

```bash
python -m diffneusim_experiments.run training_configs/walk/walk_x016p1_s4.toml --out runs/check --set TW14_DRY_EPOCHS=20
```

## GPU memory

The paper's runs used one 24 GB RTX 4090; the specialist fine-tunes used an H200, whose larger memory allowed longer backpropagation
windows. Measured on the release (2026-12-01):

- **Walking** (the walking, sprint and cost-of-transport configs, 512 worlds): stops with CUDA out of memory at the CUDA-graph capture
  on a 16 GB laptop GPU (about 14.6 GB free); 256 worlds run there.
- **Imitation:** a one-clip config (1,024 worlds) peaks at 3.8 GB; a KIT generalist recipe at 4,096 worlds peaks at about 15 GB
  allocated (17 GB reserved) on an RTX 4090.

On a smaller GPU, lower `n_env` under `[run]` in a copy of the config. Fewer worlds make a different run from the paper's.

## Reproducing a run

```bash
python -m diffneusim_experiments.run training_configs/walk/walk_x016p1_s4.toml --out runs/walk_x016p1_s4
python -m diffneusim_experiments.run training_configs/imitation_kit/imitation_kit_v9b_s2.toml --out runs/kit_v9b --refs clips/kit_train.txt
python -m diffneusim_experiments.run training_configs/specialists/imitation_kick360_k356_s1.toml --out runs/kick360 --refs clips/Transitions_mocap_mazen_c3d_airkick_jumpingtwist360_poses.npz --init GENERALIST.pt
```

Each run uses its body's shipped muscle case unless `--case` names another; `--refs` is the reference clip list (imitation; Reference clips makes
`clips/`) and `--init` the starting checkpoint (fine-tunes).

| family | config | body | trainer | needs |
|---|---|---|---|---|
| walk | `training_configs/walk/walk_x016p1_s4.toml` | M290C-SRC | walking | |
| walk | `training_configs/walk/walk_r8_rigid_s4.toml` | M290R-SRC | walking | |
| sprint | `training_configs/sprint/sprint_r17_s1.toml` | M290C-SRC | walking | |
| sprint | `training_configs/sprint/sprint_r17rigid_s1.toml` | M290R-SRC | walking | |
| cot | `training_configs/cot/cot_r16_pcot_v0p70_s3.toml` | M290C-SRC | walking | |
| imitation_kit | `training_configs/imitation_kit/imitation_kit_v9b_s2.toml` | M356C-SRC | imitation | `--refs` |
| imitation_kit | `training_configs/imitation_kit/imitation_kit_r14_s2.toml` | M356C-SRC | imitation | `--refs` |
| imitation_kit | `training_configs/imitation_kit/imitation_kit_r6_rigid_s2.toml` | M356R-SRC | imitation | `--refs` |
| oneclip | `training_configs/oneclip/imitation_oneclip_04_kit205_s2.toml` | M356C-SRC | imitation | `--refs` |
| specialists | `training_configs/specialists/imitation_kick360_k356_s1.toml` | M356C-SRC | imitation | `--refs --init` |
| specialists | `training_configs/specialists/imitation_specialist_dance_s3.toml` | M356C-SRC | imitation | `--refs --init` |
| specialists | `training_configs/specialists/imitation_specialist_handstand_s3.toml` | M356C-SRC | imitation | `--refs --init` |
| specialists | `training_configs/specialists/imitation_specialist_pickup_s3.toml` | M356C-SRC | imitation | `--refs --init` |
| jump | `training_configs/jump/imitation_jump_r7_elastic_s3.toml` | M356C-SRC | imitation | `--refs --init` |
| jump | `training_configs/jump/imitation_jump_r7_rigid_s3.toml` | M356R-SRC | imitation | `--refs --init` |

The table names one run per result. `training_configs/` holds 198 configs in all: the other seeds and speeds of these families,
the cost-of-transport sweep and its warm-chain links (`cot/`, `cot_chain/`), the walking reward's ablations (`walk_ablation/`), the foot-floor contact study (`contact_study/`), the
Geyer KIT generalists (`imitation_kit/`) and the Unitree G1 benchmark (`g1/`).

## Paths, short runs and bitwise reproduction

- **The two paths.** `run.path` (the setting `DN_PATH`) picks the implementation: `paper` runs exactly the config's own settings, plus
  the paper's value of every engine option whose faster form is the engine's default (`diffneusim.options.FAST_DEFAULTS`); `fused`
  adds the trainer's speed settings wherever the config leaves them unset (`diffneusim_experiments/tasks/paths.py` lists them). Every shipped
  config sets `path = "paper"`, so the commands above replay the paper's runs. `--set DN_PATH=fused` runs the fused path instead: on
  walking it adds `--tw1-m1c` and `DN_FK_POINTWISE`, which the paper's walking runs did not use, so it is not bitwise with the paper
  path and its runs diverge from it; on the imitation configs it adds nothing (they set every speed setting). Every run prints its path
  (`[path] ...`) and records it in its `task.toml`.
- **One setting from the command line.** `--set KEY=VALUE` (repeatable) replaces or adds one setting, in the names of
  `diffneusim_experiments/config/CONFIG_REFERENCE.md`, and is recorded in the run's `task.toml`.
- **A short check run.** Imitation: `--set LEARN_STOP_AT=N` saves a checkpoint and exits after absolute epoch N (a fine-tune counts from
  its starting checkpoint's epoch). Do not lower `run.epochs` below `stop_at` instead: an imitation run ends through `stop_at`, and a
  run that reaches its last epoch first goes on to the suite's end-of-training evaluation, which needs the development tree's earlier
  engine (not part of DiffNeuSim) and stops with an error after the checkpoint is saved. Walking: `--set TW14_DRY_EPOCHS=N` stops after
  epoch N's callback, at the run's own epoch count; N must reach the first replayed window of the captured window, epoch 4 (N >= 4).
- **Messages that are not errors.** A walking run prints `[imitation] multi-clip: 3 clips, 3 frames total` (its three start
  poses, read through the clip loader); torch warns `Converting a tensor with requires_grad=True to a scalar` and, during the
  CUDA-graph capture, that an `AccumulateGrad` node's stream does not match; WSL2 prints `Dropped Escape call with ulEscapeCode`.
  None of these changes the run.
- **Bitwise reproduction.** A paper-path run is bit for bit with the paper's own only on the same GPU model, the same
  `OMP_NUM_THREADS` (CPU reductions chunk by thread count), the same compile-cache state and the same library versions; elsewhere it
  agrees to rounding at first and then diverges, as any rerun does. Each run prints and records its execution environment
  (`diffneusim.run_env`).

## Scoring an imitation policy

`diffneusim_experiments.score` scores a trained imitation policy the way the paper scored its own: each clip of a list played once
from its first frame, one world per clip, on the GPU. It is the paper's scorer, ported to the package with its arithmetic unchanged;
its settings are the policy's training config reduced to what the paper's scoring jobs set.

```bash
python -m diffneusim_experiments.score training_configs/imitation_kit/imitation_kit_v9b_s2.toml \
    --refs clips/kit_test.txt --out runs/kit_v9b/score --ema runs/kit_v9b/run/ckpt/fullbody_sapo_ep1080.pt
```

The first argument is the policy's training config (or its run's `task.toml`), then one or more checkpoints. `--refs` lists the
clips to score (absolute paths; the KIT generalists' held-out set is `clips/kit_test.txt`, their training set `clips/kit_train.txt`,
a one-clip policy its own clip). `--ema` scores the checkpoint's averaged policy, which is what the paper scored. Two modes:

- `--mode sto` (the default): MuscleMimic's Table 2 protocol. Actions are sampled from the policy's own distribution, with evaluation
  seeds 0, 1 and 2 (`--seeds`); the headline rule is `table2`: a clip fails at the first step where the mean pelvis-relative site
  deviation exceeds 0.5 m or the pelvis position error exceeds 0.5 m (no orientation check).
- `--mode det`: the mean action, one rollout; the headline rule is `ours`: 1 m site deviation, 1 m pelvis position, 1 rad pelvis
  orientation (the paper's "completes").

Both rules are scored in both modes. The output folder gets `<checkpoint>_score_<mode>.json` and, per evaluation seed,
`<checkpoint>_score_<mode>_s<seed>.npz` (each clip's per-step errors and its deviation triple). In the JSON, `runs[i].summary[rule]`
holds one seed's numbers and `across_seeds` their mean and s.d.:

| field | meaning | where the paper reports it |
|---|---|---|
| `success` | share of clips that reach their end without failing the rule (no fall or divergence either) | `sto`, `table2`: Table 1 and Fig. 2c (MuscleMimic's success); `det`, `ours`: whether a one-clip policy completes its clip |
| `n_failed`, `fail_on`, `n_phys_end` | failed clips, which deviation crossed first (site, root, angle), clips ended by a fall or divergence | |
| `frame_coverage` | (counted steps + 1) / frames, summed over clips | Table 1's coverage |
| `norm_return` | per clip, the reward summed until the end or the failure, over (frames - 1) x the largest step reward; the mean over clips | `det`, `ours`, averaged policy: the held-out return of Fig. 2b (0.83 is its target) |
| `err_rpos_cm` | MuscleMimic's relative site position error: per step, the RMS over the 16 non-pelvis sites and xyz of the pelvis-relative position error (world axes); the mean over every counted step of every clip | Table 1's site error |
| `err_joint_pos_deg` | per step, the RMS over the joint coordinates without the root (the two hip balls as rotation vectors) of q - q_ref; the same mean | Table 1's joint error |

Counted steps are MuscleMimic's: every step up to and including the one that ends the clip. `per_clip_by_seed` holds every clip's
row (the same fields per rule, its fail step and the deviations then); `row_overflow` lists any clip whose contact rows overflowed
(its score is invalid; none of the paper's did). The observation normalizer is the checkpoint's and stays frozen. The jumps are not
scored here: the paper scores them by height (`eval/jump_r7`, `eval/jump_r18`).

### Check against the paper's records

Four of the paper's policies were rescored with this command (RTX 4090; Python 3.10.12, torch 2.11.0+cu128, numpy 2.2.6, diffneusim
1.1.1) and compared with the records the paper's scorers wrote for them. The table gives the headline rule's numbers (`sto`: `table2`,
the mean over seeds 0 to 2; `det`: `ours`); "bitwise" means every field of the JSON, both rules, every seed and every clip's row, is
equal to the record's.

| policy (its averaged weights) | mode | success | coverage | norm_return | site error (cm) | joint error (deg) | rescored vs recorded |
|---|---|---|---|---|---|---|---|
| one-clip 04 (KIT 205 walking run 3), M356C-SRC, epoch 315 | `det` | completes (512 steps) | | 0.7023 | 4.797 | 21.392 | equal: completion, steps and return under both rules, and the 512 per-step deviations bitwise |
| KIT generalist, M356C-SRC, training seed 2, epoch 1,080 | `sto` | 0.9105 | 0.9401 | 0.8246 | 2.289 | 9.285 | bitwise |
| | `det` | 0.9815 | 0.9830 | 0.8518 | 2.425 | 9.360 | bitwise; each clip's held-out return, failure, steps and frames equal to the training run's held-out record |
| KIT generalist, G356-SRC (Geyer), training seed 2, epoch 1,080 | `sto` | 0.9228 | 0.9382 | 0.8286 | 2.251 | 8.640 | bitwise |
| | `det` | 0.9815 | 0.9850 | 0.8561 | 2.375 | 8.842 | bitwise; the held-out record equal per clip |
| KIT generalist, M356R-SRC (rigid tendons), training seed 2, epoch 1,080 | `det` | 0.9815 | | 0.8879 | | | the held-out record (its only record): 108 clips' returns (4 decimals), failures, steps and frames equal |

The rigid policy's record keeps each clip's return to 4 decimals and its mean before rounding (0.8878575); this JSON's mean is the
mean of the rounded rows, as the paper's Table 2 records are (0.8878546). The difference, 2.9e-6, is the rows' rounding; a difference of the same kind (2.0e-6)
difference separates the paper's two records of the M356C-SRC generalist (0.851811 and 0.851813).

## Reference clips

`--refs` takes a text file with one clip path per line (`#` starts a comment), or comma-separated paths. Give absolute paths in a
list file, as the converter writes them: a run reads a relative path from the package directory (`diffneusim_experiments/`, where it
runs), not from where it was launched or from the list's folder. After moving the clips, convert again or rewrite the lists. A clip is an `.npz` with `q`
(frames x nq) and `qd` (frames x nv) in the body's joint order (a clip of a richer parent body is adapted body by body), `dt` (the
frame step in seconds; 1/120 if absent) and `loop` (a boolean; a clip without the key is read as a closed loop). The imitation recipes
take whole clips only: every clip must carry `loop=False`.

The paper's clips are not shipped: they derive from AMASS motions through MuscleMimic's retargeted dataset, whose terms forbid
redistributing it or files derived from it. Each reader makes them in two steps.

1. Download MuscleMimic's GMR-Fit retargets onto MyoFullBody: Hugging Face `amathislab/musclemimic-retargeted` (gated; the paper cites it
   as the source of the retargeted motions). Access requires agreeing to its terms: the data derive from AMASS and follow the AMASS
   licence (accept it at amass.is.tue.mpg.de); non-commercial research, education or art only; no copying, sharing or redistribution of
   the dataset or of files derived from it; cite AMASS and MuscleMimic. Then, for example,
   `huggingface-cli download amathislab/musclemimic-retargeted --repo-type dataset --local-dir musclemimic-retargeted`.
2. Convert it (about 1 to 3 CPU-minutes per clip, 1,094 clips; with 16 workers on a 16-thread laptop CPU the 108 held-out clips
   took 24 minutes, so the 1,080 KIT clips take about 4 hours there):

```bash
pip install -e ".[clips]"   # scipy, and MyoFullBody from musclemimic-models 1.0.5, the model release that wrote the dataset
python -m diffneusim_experiments.clips.convert_musclemimic --source musclemimic-retargeted --out clips --workers 16
```

This writes one clip per motion, `clips/<key with / as _>.npz` (frames x 40 and 37 on the 356-muscle body, 100 Hz, `loop=False`),
and `clips/kit_train.txt` / `clips/kit_test.txt`: the KIT generalists' 972 training clips in the order they trained on them, and the
108 held-out clips they are scored on (MuscleMimic's KIT_KINESIS split). A single-clip run takes its clip's path as `--refs`;
`diffneusim_experiments/clips/lists/single.txt` names the clip of every one-clip, specialist and jump config. Keep `clips/` out of
version control. Four of those single clips are not in the dataset (marked `local` in `single.txt`: the box pick-up, the handstand and
the two waves). We made their MyoFullBody retargets with MuscleMimic's own pipeline from the AMASS SMPL+H files (MuscleMimic at
5d4c8af, `scripts/retarget_dataset.py`'s `retarget_single_motion` with its documented defaults: GMR (gmr_plus 1b4eb986), `smplh`,
30 fps, `daqp`, damping 0.5, no ground offset, no velocity limit; MyoFullBody's fitted shape from the dataset). It writes the same
`MyoFullBody/gmr/<key>.npz` layout; pass its output folder as a second `--source`.

The converter carries the numerics of the pipeline that made the paper's clips: the root through the pelvis frame, the hip, knee,
ankle, subtalar, MTP and wrist angles copied by joint name (clipped to our ranges), the lumbar masters fitted per frame to
MyoFullBody's thorax and each arm's girdle, shoulder and elbow to its humerus and forearm, then smoothing, grounding at MyoFullBody's
foot contacts, MTP floor clearance, the Ball hip and central velocities. It reads the body from the installed diffneusim (refusing
one whose joints differ) and writes the development pipeline's provenance fields into each clip (Development names in shipped files).

**The check.** We converted every clip the paper's runs read (the 972 training and 108 held-out KIT clips and the 20 single clips:
1,094 distinct files) from the dataset download and the four local retargets, and compared each with the file the paper's runs read:
all 1,094 are byte-identical (the `.npz` files, not only their arrays), including the 127 clips whose sha256 `sim2sim/muscle/INPUTS.toml`
pins. That run used Linux x86_64 with Python 3.10.12, numpy 2.2.6, scipy 1.15.3, mujoco 3.10.0 and musclemimic-models 1.0.5
(`pip install numpy==2.2.6 scipy==1.15.3 mujoco==3.10.0` reproduces it). On Windows (the same versions, or current ones) the files
differ only in the last bit of a few float32 values: up to 6e-8 in `q` and 1e-6 in `qd` on the two clips we compared, every other
field identical. The four local retargets are equal to ours only when they are our GMR outputs; a fresh GMR run of them was not
checked against ours.

## Results not reproducible from this repository

- **The LLM-assisted reward search** (42 reward settings, about 11 hours; Results, Methods and Discussion): an LLM agent tuned the walking
  reward's parameters from the gait measures of earlier trials, each policy trained from scratch and evaluated against human gait data,
  outside the training code. The reward it led to is the one in the walking configs.
- **The H = 32 walk** (about 10 minutes; Discussion): a development run with no config here; its clock is in
  `eval/walk/expected/window32_walk_clock.json`.
- **The reward's Millard force against the engine's** (`diffneusim_experiments/rl/millard_curves_torch.py`, the Wang 2012 metabolic rate's
  in-graph muscle force on Millard bodies): its equality with `core/soft/muscle.h` was checked on the development tree with a reference
  harness that is not shipped, and the shipped CPU engine exports no per-muscle force to repeat it with.
- **MuJoCo Warp's step time in Fig. 1c**: timed on a second RTX 4090 with the development tree; DiffNeuSim's own step times are
  re-timed on the released engine by `eval/benchmark/`.
- **The Unitree G1 step timing**: measured on the development tree against NablaEngine, which is not part of DiffNeuSim.
- **Our runs of MuscleMimic and InstantMimic** (their rows in Supplementary Tables S9 and S11): third-party code run by us; the drivers and
  records of those runs are not shipped (their published numbers are cited as published).

## Development names in shipped files

- The provenance fields of the shipped data (the mirror maps, the pose sets) keep the development names (`.jmodel`),
  run names and commits as recorded; the files stay byte-identical because they are identified by hash. The same holds for plain-text
  provenance (`sim2sim/muscle/RESULT.md`, INPUTS `what` strings, docstrings) that names a development commit (not public).
- Paths under `tools/` and `docs-dev/` in comments name files of the development tree; they are not shipped.

## Data and checkpoints

The trained policies and the raw evaluation records are not distributed with this release. The processed results the paper reports are in the
repository: `eval/*/expected/`, `figures/*/src/data/` and `sim2sim/*/results/`. `CHECKPOINTS.md` maps every result to its training config and to the sha256 of the checkpoint it came
from. The motion clips come from their own source under its licence; neither they nor any file derived from them is
redistributed here (Reference clips says how to make them).

## Licence

- Code, training configs, scripts and results: the Apache License 2.0 (`LICENSE`), except two trainer files that derive from DiffRL
  (`diffneusim_experiments/rl/shac_vec.py`, `sapo_vec.py`), which are under the NVIDIA Source Code License for DiffRL: non-commercial use
  only.
- The paper's figure images: CC BY 4.0 (`LICENSES/CC-BY-4.0.txt`). Images of the bodies are also under the body licences.
- The musculoskeletal bodies the runs use ship with diffneusim and are for non-commercial use only (diffneusim's NOTICE); publications
  that use them must cite the works its README lists.

`NOTICE` (the repository) and `diffneusim_experiments/NOTICE` (the package) list every third-party component and the files it covers.

## Citation

If you use this repository or its results, please cite the paper:

H. Son and S. Song. DiffNeuSim: A Differentiable Neuromechanical Simulator for Full-Body Musculoskeletal Motion.
arXiv:2611.41579, 2026. https://arxiv.org/abs/2611.41579

```bibtex
@article{son2026diffneusim,
  title         = {DiffNeuSim: A Differentiable Neuromechanical Simulator
                   for Full-Body Musculoskeletal Motion},
  author        = {Son, Hyoungseo and Song, Seungmoon},
  journal       = {arXiv preprint arXiv:2611.41579},
  eprint        = {2611.41579},
  archivePrefix = {arXiv},
  primaryClass  = {cs.RO},
  url           = {https://arxiv.org/abs/2611.41579},
  year          = {2026}
}
```
